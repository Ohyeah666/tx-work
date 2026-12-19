import torch
import torch.nn as nn
import math

from parameter import USE_BOTTLENECK, USE_LONG_RANGE
from topology import BOTTLENECK, LONG_RANGE, build_topology


# a pointer network layer for policy output
class SingleHeadAttention(nn.Module):
    def __init__(self, embedding_dim):
        super(SingleHeadAttention, self).__init__()
        self.input_dim = embedding_dim
        self.embedding_dim = embedding_dim
        self.value_dim = embedding_dim
        self.key_dim = self.value_dim
        self.tanh_clipping = 10
        self.norm_factor = 1 / math.sqrt(self.key_dim)

        self.w_query = nn.Parameter(torch.Tensor(self.input_dim, self.key_dim))
        self.w_key = nn.Parameter(torch.Tensor(self.input_dim, self.key_dim))

        self.init_parameters()

    def init_parameters(self):
        for param in self.parameters():
            stdv = 1. / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, q, k, mask=None):

        n_batch, n_key, n_dim = k.size()
        n_query = q.size(1)

        k_flat = k.reshape(-1, n_dim)
        q_flat = q.reshape(-1, n_dim)

        shape_k = (n_batch, n_key, -1)
        shape_q = (n_batch, n_query, -1)

        Q = torch.matmul(q_flat, self.w_query).view(shape_q)
        K = torch.matmul(k_flat, self.w_key).view(shape_k)

        U = self.norm_factor * torch.matmul(Q, K.transpose(1, 2))
        U = self.tanh_clipping * torch.tanh(U)

        if mask is not None:
            U = U.masked_fill(mask == 1, -1e8)
        attention = torch.log_softmax(U, dim=-1)  # n_batch*n_query*n_key

        return attention


# standard multi head attention layer
class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, n_heads=8):
        super(MultiHeadAttention, self).__init__()
        self.n_heads = n_heads
        self.input_dim = embedding_dim
        self.embedding_dim = embedding_dim
        self.value_dim = self.embedding_dim // self.n_heads
        self.key_dim = self.value_dim
        self.norm_factor = 1 / math.sqrt(self.key_dim)

        self.w_query = nn.Parameter(torch.Tensor(self.n_heads, self.input_dim, self.key_dim))
        self.w_key = nn.Parameter(torch.Tensor(self.n_heads, self.input_dim, self.key_dim))
        self.w_value = nn.Parameter(torch.Tensor(self.n_heads, self.input_dim, self.value_dim))
        self.w_out = nn.Parameter(torch.Tensor(self.n_heads, self.value_dim, self.embedding_dim))

        self.init_parameters()

    def init_parameters(self):
        for param in self.parameters():
            stdv = 1. / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, q, k=None, v=None, key_padding_mask=None, attn_mask=None, special_masks=None):
        if k is None:
            k = q
        if v is None:
            v = q

        n_batch, n_key, n_dim = k.size()
        n_query = q.size(1)
        n_value = v.size(1)

        k_flat = k.contiguous().view(-1, n_dim)
        v_flat = v.contiguous().view(-1, n_dim)
        q_flat = q.contiguous().view(-1, n_dim)
        shape_v = (self.n_heads, n_batch, n_value, -1)
        shape_k = (self.n_heads, n_batch, n_key, -1)
        shape_q = (self.n_heads, n_batch, n_query, -1)

        Q = torch.matmul(q_flat, self.w_query).view(shape_q)  # n_heads*batch_size*n_query*key_dim
        K = torch.matmul(k_flat, self.w_key).view(shape_k)  # n_heads*batch_size*targets_size*key_dim
        V = torch.matmul(v_flat, self.w_value).view(shape_v)  # n_heads*batch_size*targets_size*value_dim

        U = self.norm_factor * torch.matmul(Q, K.transpose(2, 3))  # n_heads*batch_size*n_query*targets_size

        # Broadcast the shared mask instead of materializing it once per head.
        # Special masks replace the local constraint on heads 7 and 8.
        if special_masks is not None:
            U[:-2].masked_fill_(attn_mask, -1e8)
            U[-2].masked_fill_(special_masks[0], -1e8)
            U[-1].masked_fill_(special_masks[1], -1e8)
        elif attn_mask is not None:
            U.masked_fill_(attn_mask.bool(), -1e8)
        if key_padding_mask is not None:
            U.masked_fill_(key_padding_mask > 0, -1e8)

        attention = torch.softmax(U, dim=-1)  # n_heads*batch_size*n_query*targets_size

        heads = torch.matmul(attention, V)  # n_heads*batch_size*n_query*value_dim

        # out = heads.permute(1, 2, 0, 3).reshape(n_batch, n_query, n_dim)
        out = torch.mm(
            heads.permute(1, 2, 0, 3).reshape(-1, self.n_heads * self.value_dim),
            # batch_size*n_query*n_heads*value_dim
            self.w_out.view(-1, self.embedding_dim)
            # n_heads*value_dim*embedding_dim
        ).view(-1, n_query, self.embedding_dim)

        return out, attention  # batch_size*n_query*embedding_dim


class Normalization(nn.Module):
    def __init__(self, embedding_dim):
        super(Normalization, self).__init__()
        self.normalizer = nn.LayerNorm(embedding_dim)

    def forward(self, input):
        return self.normalizer(input.view(-1, input.size(-1))).view(*input.size())


class EncoderLayer(nn.Module):
    def __init__(self, embedding_dim, n_head):
        super(EncoderLayer, self).__init__()
        self.multiHeadAttention = MultiHeadAttention(embedding_dim, n_head)
        self.normalization1 = Normalization(embedding_dim)
        self.feedForward = nn.Sequential(nn.Linear(embedding_dim, 512), nn.ReLU(inplace=True),
                                         nn.Linear(512, embedding_dim))
        self.normalization2 = Normalization(embedding_dim)

    def forward(self, src, key_padding_mask=None, attn_mask=None, special_masks=None):
        h0 = src
        h = self.normalization1(src)
        h, _ = self.multiHeadAttention(q=h, key_padding_mask=key_padding_mask, attn_mask=attn_mask,
                                       special_masks=special_masks)
        h = h + h0
        h1 = h
        h = self.normalization2(h)
        h = self.feedForward(h)
        h2 = h + h1
        return h2


class DecoderLayer(nn.Module):
    def __init__(self, embedding_dim, n_head):
        super(DecoderLayer, self).__init__()
        self.multiHeadAttention = MultiHeadAttention(embedding_dim, n_head)
        self.normalization1 = Normalization(embedding_dim)
        self.feedForward = nn.Sequential(nn.Linear(embedding_dim, 512),
                                         nn.ReLU(inplace=True),
                                         nn.Linear(512, embedding_dim))
        self.normalization2 = Normalization(embedding_dim)

    def forward(self, tgt, memory, key_padding_mask=None, attn_mask=None):
        h0 = tgt
        tgt = self.normalization1(tgt)
        memory = self.normalization1(memory)
        h, w = self.multiHeadAttention(q=tgt, k=memory, v=memory, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
        h = h + h0
        h1 = h
        h = self.normalization2(h)
        h = self.feedForward(h)
        h2 = h + h1
        return h2, w


class Encoder(nn.Module):
    def __init__(self, embedding_dim=128, n_head=8, n_layer=1):
        super(Encoder, self).__init__()
        self.layers = nn.ModuleList(EncoderLayer(embedding_dim, n_head) for i in range(n_layer))

    def forward(self, src, key_padding_mask=None, attn_mask=None, special_masks=None):
        if attn_mask is not None:
            attn_mask = attn_mask.bool()
        for i, layer in enumerate(self.layers):
            src = layer(src, key_padding_mask=key_padding_mask, attn_mask=attn_mask,
                        special_masks=special_masks if i == len(self.layers) - 1 else None)
        return src


class Decoder(nn.Module):
    def __init__(self, embedding_dim=128, n_head=8, n_layer=1):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList([DecoderLayer(embedding_dim, n_head) for i in range(n_layer)])

    def forward(self, tgt, memory, key_padding_mask=None, attn_mask=None):
        for layer in self.layers:
            tgt, w = layer(tgt, memory, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
        return tgt, w


def _action_mask(edge_inputs, current_index, edge_padding_mask):
    # Do not mutate an observation shared by the policy and both critics.
    mask = edge_inputs == current_index
    if edge_padding_mask is not None:
        mask |= edge_padding_mask > 0
    mask[:, :, 0] = True
    return mask


def _head_mask(local, targets, edge_inputs, current_index):
    """Replace only nonempty candidate rows with {candidate} plus its selected targets."""
    active = targets.any(dim=-1, keepdim=True)
    # Redirect inactive slots to the unchanged current row. This avoids padded
    # slots overwriting a candidate and avoids a GPU sync to enumerate active rows.
    queries = torch.where(active, edge_inputs.transpose(1, 2), current_index)
    targets.scatter_(2, queries, True)
    current_row = local.gather(1, current_index.expand(-1, -1, local.size(2)))
    rows = torch.where(active, ~targets, current_row)
    return local.scatter(1, queries.expand_as(rows), rows)


class GraphNetwork(nn.Module):
    """Shared encoding rules. Each policy/critic still owns all of its weights."""
    def __init__(self, bottleneck, long_range):
        super().__init__()
        self.bottleneck = bottleneck
        self.long_range = long_range

    def encode_graph(self, node_inputs, node_padding_mask, edge_mask, edge_inputs=None,
                     current_index=None, edge_padding_mask=None, topology=None, *, attention_heads=None):
        # A diagnostic override applies to this call only, leaving the trained model intact.
        bottleneck, long_range = attention_heads if attention_heads is not None else (self.bottleneck, self.long_range)
        special_masks = None
        if (bottleneck or long_range) and edge_inputs is not None and edge_mask is not None:
            if topology is None:  # direct calls with the original six observation tensors
                topology = build_topology(node_inputs, edge_inputs, current_index, node_padding_mask,
                                          edge_padding_mask, edge_mask, bottleneck=bottleneck,
                                          long_range=long_range)
            local = edge_mask.bool()
            special_masks = (
                _head_mask(local, topology == BOTTLENECK, edge_inputs, current_index) if bottleneck else local,
                _head_mask(local, topology == LONG_RANGE, edge_inputs, current_index) if long_range else local,
            )
        return self.encoder(self.initial_embedding(node_inputs), key_padding_mask=node_padding_mask,
                            attn_mask=edge_mask, special_masks=special_masks)


class PolicyNet(GraphNetwork):
    def __init__(self, input_dim, embedding_dim, *, bottleneck=USE_BOTTLENECK, long_range=USE_LONG_RANGE):
        super().__init__(bottleneck, long_range)
        self.initial_embedding = nn.Linear(input_dim, embedding_dim) # layer for non-end position
        self.current_embedding = nn.Linear(embedding_dim * 2, embedding_dim)

        self.encoder = Encoder(embedding_dim=embedding_dim, n_head=8, n_layer=6)
        self.decoder = Decoder(embedding_dim=embedding_dim, n_head=8, n_layer=1)
        self.pointer = SingleHeadAttention(embedding_dim)

    def output_policy(self, enhanced_node_feature, edge_inputs, current_index, edge_padding_mask, node_padding_mask):
        current_edge = edge_inputs.permute(0, 2, 1)
        embedding_dim = enhanced_node_feature.size()[2]

        neigboring_feature = torch.gather(enhanced_node_feature, 1, current_edge.repeat(1, 1, embedding_dim))

        current_node_feature = torch.gather(enhanced_node_feature, 1, current_index.repeat(1, 1, embedding_dim))

        current_mask = _action_mask(edge_inputs, current_index, edge_padding_mask)

        enhanced_current_node_feature, _ = self.decoder(current_node_feature, enhanced_node_feature, node_padding_mask)
        enhanced_current_node_feature = self.current_embedding(torch.cat((enhanced_current_node_feature, current_node_feature), dim=-1))
        logp = self.pointer(enhanced_current_node_feature, neigboring_feature, current_mask)
        logp= logp.squeeze(1) # batch_size*k_size

        return logp

    def forward(self, node_inputs, edge_inputs, current_index, node_padding_mask=None, edge_padding_mask=None,
                edge_mask=None, topology=None, *, attention_heads=None):
        enhanced_node_feature = self.encode_graph(node_inputs, node_padding_mask, edge_mask, edge_inputs,
                                                  current_index, edge_padding_mask, topology, attention_heads=attention_heads)
        logp = self.output_policy(enhanced_node_feature, edge_inputs, current_index, edge_padding_mask, node_padding_mask)
        return logp


class QNet(GraphNetwork):
    def __init__(self, input_dim, embedding_dim, *, bottleneck=USE_BOTTLENECK, long_range=USE_LONG_RANGE):
        super().__init__(bottleneck, long_range)
        self.initial_embedding = nn.Linear(input_dim, embedding_dim) # layer for non-end position
        self.action_embedding = nn.Linear(embedding_dim*3, embedding_dim)

        self.encoder = Encoder(embedding_dim=embedding_dim, n_head=8, n_layer=6)
        self.decoder = Decoder(embedding_dim=embedding_dim, n_head=8, n_layer=1)

        self.q_values_layer = nn.Linear(embedding_dim, 1)

    def output_q_values(self, enhanced_node_feature, edge_inputs, current_index, edge_padding_mask, node_padding_mask):
        k_size = edge_inputs.size()[2]
        current_edge = edge_inputs
        current_edge = current_edge.permute(0, 2, 1)
        embedding_dim = enhanced_node_feature.size()[2]

        neigboring_feature = torch.gather(enhanced_node_feature, 1, current_edge.repeat(1, 1, embedding_dim))

        current_node_feature = torch.gather(enhanced_node_feature, 1, current_index.repeat(1, 1, embedding_dim))

        enhanced_current_node_feature, attention_weights = self.decoder(current_node_feature, enhanced_node_feature, node_padding_mask)
        action_features = torch.cat((enhanced_current_node_feature.repeat(1, k_size, 1), current_node_feature.repeat(1, k_size, 1), neigboring_feature), dim=-1)
        action_features = self.action_embedding(action_features)
        q_values = self.q_values_layer(action_features)

        current_mask = _action_mask(edge_inputs, current_index, edge_padding_mask)
        current_mask = current_mask.permute(0, 2, 1)
        zero = torch.zeros_like(q_values).to(q_values.device)
        q_values = torch.where(current_mask == 1, zero, q_values)

        return q_values, attention_weights

    def forward(self, node_inputs, edge_inputs, current_index, node_padding_mask=None, edge_padding_mask=None,
                edge_mask=None, topology=None):
        enhanced_node_feature = self.encode_graph(node_inputs, node_padding_mask, edge_mask, edge_inputs,
                                                  current_index, edge_padding_mask, topology)
        q_values, attention_weights = self.output_q_values(enhanced_node_feature, edge_inputs, current_index, edge_padding_mask, node_padding_mask)
        return q_values, attention_weights

