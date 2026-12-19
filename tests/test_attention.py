import pytest
import torch

from model import PolicyNet, QNet
from topology import build_topology


def observation(padded=True):
    # Candidate nodes 7, 4 and 9 are respectively 5, 8 and 3 hops from target 12.
    n = 16 if padded else 14
    nodes = torch.rand(1, n, 4)
    nodes[..., 2] = 0
    nodes[0, [0, 12, 13], 2] = 1
    actions = torch.tensor([[[0, 7, 4, 9, 5, 0]]])
    current = torch.tensor([[[0]]])
    action_pad = torch.tensor([[[1, 0, 0, 0, 1, 1]]])
    mask = ~torch.eye(n, dtype=torch.bool).unsqueeze(0)
    mask[0, 0, [7, 4, 9, 5]] = False
    mask[0, range(1, 12), range(2, 13)] = False
    mask[0, 13, 12] = False
    node_pad = None
    if padded:
        nodes[0, 14:, 2] = 1
        node_pad = (torch.arange(n) >= 14).view(1, 1, -1)
        mask[0, :, 14:] = False  # node padding must override even a permissive graph
    return nodes, actions, current, node_pad, action_pad, mask


@pytest.mark.parametrize('bottleneck,long_range', [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize('network', [PolicyNet, QNet])
def test_masks_per_layer_and_per_candidate(network, bottleneck, long_range):
    torch.manual_seed(13)
    net = network(4, 128, bottleneck=bottleneck, long_range=long_range)
    obs = observation()
    original = [t.clone() for t in obs]
    masks = []
    for layer in net.encoder.layers:
        layer.multiHeadAttention.register_forward_hook(
            lambda module, args, output: masks.append(output[1].detach() > 0))
    out = net(*obs)
    local = (~obs[5] & ~obs[3]).expand(8, -1, -1, -1)
    assert len(masks) == 6
    assert all(torch.equal(m[:, :, :14], local[:, :, :14]) for m in masks[:5])
    expected = local.clone()
    for head, query, enabled in [(6, 7, bottleneck), (7, 4, long_range)]:
        if enabled:
            expected[head, 0, query] = False
            expected[head, 0, query, [query, 12]] = True
    assert torch.equal(masks[5][:, :, :14], expected[:, :, :14])
    assert all(torch.equal(t, before) for t, before in zip(obs, original))
    if network is PolicyNet:
        assert out.shape == (1, 6)
        assert torch.equal(out.exp() > 0, ~obs[4][:, 0].bool())
        loss = -out[0, 1]
    else:
        q, attention = out
        assert q.shape == (1, 6, 1) and attention.shape == (8, 1, 1, 16)
        assert (q[0, [0, 4, 5]] == 0).all()
        loss = q.sum()
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters())
    assert (net.encoder.layers[-1].multiHeadAttention.w_query.grad[-2:].abs().sum((1, 2)) > 0).all()


@pytest.mark.parametrize('network', [PolicyNet, QNet])
def test_batch_reuse_and_empty_fallback(network, monkeypatch):
    torch.manual_seed(9)
    net = network(4, 128, bottleneck=True, long_range=True)
    baseline = network(4, 128, bottleneck=False, long_range=False)
    baseline.load_state_dict(net.state_dict(), strict=True)
    obs = observation(padded=False)
    no_targets = tuple(t.clone() if t is not None else None for t in obs)
    no_targets[0][..., 2] = 0
    batch = tuple(torch.cat([a, b]) if a is not None else None for a, b in zip(obs, no_targets))
    codes = build_topology(*batch, bottleneck=True, long_range=True)
    assert codes.shape == (2, 6, 14) and codes.dtype == torch.uint8
    assert codes[0].any() and not codes[1].any()
    with torch.no_grad():
        direct = net(*batch)
        local = baseline(*batch)
        # Supplying precomputed topology must bypass graph search.
        monkeypatch.setattr('model.build_topology', lambda *args, **kwargs: pytest.fail('recomputed'))
        cached = net(*batch, codes)
    if network is QNet:
        direct, local, cached = direct[0], local[0], cached[0]
    assert torch.equal(direct, cached)
    assert torch.equal(cached[1], local[1])
    assert not torch.equal(cached[0], local[0])
    assert torch.isfinite(cached).all()


def test_eight_hop_feature_can_reach_candidate_before_decoding():
    # Probe the candidate embedding directly, independent of global decoder attention.
    torch.manual_seed(10)
    nodes, actions, current, pad, action_pad, graph = observation(padded=False)
    nodes.requires_grad_()
    net = PolicyNet(4, 128, bottleneck=False, long_range=False)
    for enabled in (False, True):
        net.long_range = enabled
        encoded = net.encode_graph(nodes, pad, graph, actions, current, action_pad)
        grad = torch.autograd.grad(encoded[0, 4, 0], nodes)[0]
        assert torch.isfinite(grad).all()
        assert bool(grad[0, 12].abs().sum() > 0) == enabled


def test_diagnostic_forward_matches_each_ablation_with_the_same_weights(monkeypatch):
    torch.manual_seed(42)
    obs = observation(padded=False)
    codes = build_topology(*obs, bottleneck=True, long_range=True)
    model = PolicyNet(4, 128, bottleneck=True, long_range=True).eval()
    monkeypatch.setattr('model.build_topology', lambda *a, **kw: pytest.fail('recomputed topology'))
    with torch.no_grad():
        full = model(*obs, codes)
        for heads in [(True, True), (False, True), (True, False), (False, False)]:
            ablated = PolicyNet(4, 128, bottleneck=heads[0], long_range=heads[1]).eval()
            ablated.load_state_dict(model.state_dict())
            actual = model(*obs, codes, attention_heads=heads)
            assert torch.equal(actual, ablated(*obs, codes))
        assert model.bottleneck and model.long_range
        assert torch.equal(model(*obs, codes), full)
