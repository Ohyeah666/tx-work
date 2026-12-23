import json
import math
import os
import random
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import ray
import torch
import torch.optim as optim
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from model import PolicyNet, QNet
from node_features import FRONTIER_PROGRESS_FEATURE, PATH_REPETITION_FEATURE, REDUNDANCY_FEATURE
from runner import RLRunner
from parameter import *

TENSORBOARD_METRIC_TAGS = [
    'Perf/Reward',
    'Losses/Value',
    'Losses/Policy Loss',
    'Losses/Q Value Loss',
    'Losses/Entropy',
    'Losses/Policy Grad Norm',
    'Losses/Q Value Grad Norm',
    'Losses/Log Alpha',
    'Losses/Alpha Loss',
    'Perf/Travel Distance',
    'Perf/Success Rate',
    'Perf/Explored Rate',
]

VISITATION_METRICS = {
    'Visitation/Selected_Path_Repetition': PATH_REPETITION_FEATURE,
    'Visitation/Selected_Frontier_Progress': FRONTIER_PROGRESS_FEATURE,
    'Visitation/Selected_Redundancy': REDUNDANCY_FEATURE,
}


def training_config():
    # 只收集训练参数，字符串使用白名单，避免将认证信息写入实验。
    public_strings = {'FOLDER_NAME', 'WANDB_PROJECT', 'WANDB_ENTITY',
                      'WANDB_MODE', 'SWANLAB_PROJECT', 'SWANLAB_MODE'}
    config = {
        name: value
        for name, value in globals().items()
        if name in public_strings or (
            name.isupper() and isinstance(value, (int, float, bool))
            and not any(key in name for key in ('KEY', 'SECRET', 'TOKEN', 'PASS', 'CREDENTIAL'))
        )
    }
    config.update({
        'model_path': model_path,
        'train_path': train_path,
        'gifs_path': gifs_path,
    })
    return config


def init_wandb(run_name):
    if not USE_WANDB:
        return None

    try:
        import wandb
    except ImportError:
        print("wandb is not installed. Install it with `pip install wandb` to enable wandb logging.")
        return None

    return wandb.init(
        project=WANDB_PROJECT,
        entity=WANDB_ENTITY,
        name=run_name,
        mode=WANDB_MODE,
        config=training_config(),
        dir=train_path,
        sync_tensorboard=False,
    )


class SwanLabLogger:
    def __init__(self, run_name):
        root = Path(train_path).absolute() / 'swanlab'
        self.directory = root / run_name
        try:
            self.directory.mkdir(parents=True)
        except FileExistsError:
            # 同一秒启动多个实验时也不能复用旧文件。
            self.directory = Path(tempfile.mkdtemp(prefix=run_name + '_', dir=root))
        self.metrics_path = self.directory / 'metrics.jsonl'
        self.metrics_path.touch(exist_ok=False)
        self.process = None
        self.status_shown = False
        try:
            config = dict(project=SWANLAB_PROJECT, experiment_name=run_name,
                          mode=SWANLAB_MODE, config=training_config())
            (self.directory / 'config.json').write_text(
                json.dumps(config, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')
            # venv 的 python 可能是指向训练解释器的软链接，不能用 resolve()。
            python = Path(SWANLAB_PYTHON).expanduser().absolute()
            script = Path(__file__).resolve().with_name('swanlab_logger.py')
            env = os.environ.copy()
            for key in ('PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV', 'CONDA_PREFIX', 'CONDA_DEFAULT_ENV'):
                env.pop(key, None)
            env['PATH'] = str(python.parent) + os.pathsep + env.get('PATH', '')
            with (self.directory / 'logger.log').open('a', encoding='utf-8') as output:
                self.process = subprocess.Popen(
                    [str(python), '-I', '-u', str(script), str(self.directory), '--parent', str(os.getpid())],
                    env=env, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            print(f"[SwanLab] 已启动日志进程 {self.process.pid}，目录 {self.directory}")
        except Exception as exc:
            print(f"[SwanLab] 启动失败，继续保存 {self.metrics_path}：{exc}")

    def check_status(self):
        if self.process is None:
            return
        status = self.directory / 'status.txt'
        if not self.status_shown and status.exists():
            print(f"[SwanLab] {status.read_text(encoding='utf-8')}")
            self.status_shown = True
        code = self.process.poll()
        if code is not None:
            if code or not (self.directory / 'done').exists():
                print(f"[SwanLab] 日志进程退出 ({code})，请检查 {self.directory / 'logger.log'}")
            self.process = None

    def log(self, metrics, step):
        # 即使子进程已退出，也保留完整的本地记录用于重放。
        try:
            line = json.dumps(dict(step=int(step), metrics=metrics), allow_nan=False)
            with self.metrics_path.open('a', encoding='utf-8') as output:
                output.write(line + '\n')
                output.flush()
            self.check_status()
        except Exception as exc:
            print(f"[SwanLab] 本地日志异常 (step={step})：{exc}")

    def finish(self, timeout=20):
        try:
            (self.directory / 'done').touch()
            if self.process is not None:
                try:
                    self.process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    print(f"[SwanLab] 退出超时，保留 {self.metrics_path}")
                    self.process.terminate()
                    try:
                        self.process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait(timeout=2)
                self.check_status()
        except Exception as exc:
            print(f"[SwanLab] 结束日志进程时出错：{exc}")


def init_swanlab(run_name):
    if USE_SWANLAB:
        try:
            return SwanLabLogger(run_name)
        except Exception as exc:
            print(f"[SwanLab] 无法建立本地记录，训练继续：{exc}")
    return None


def writeToTensorBoard(writer, tensorboardData, curr_episode, wandb_run=None, selected_mean=None, swanlab_run=None):
    # each row in tensorboardData represents an episode
    # each column is a specific metric

    tensorboardData = np.array(tensorboardData)
    tensorboardData = list(np.nanmean(tensorboardData, axis=0))
    metric_values = [float(value) for value in tensorboardData]
    metrics = dict(zip(TENSORBOARD_METRIC_TAGS, metric_values))
    if selected_mean is not None:
        for tag, index in VISITATION_METRICS.items():
            if index is not None:
                metrics[tag] = float(selected_mean[index])

    metrics = {tag: value for tag, value in metrics.items() if math.isfinite(value)}
    if not metrics:
        return

    for tag, value in metrics.items():
        writer.add_scalar(tag=tag, scalar_value=value, global_step=curr_episode)

    if swanlab_run is not None:
        swanlab_run.log(metrics, step=curr_episode)
    if wandb_run is not None:
        wandb_run.log(metrics, step=curr_episode)


def format_elapsed_for_name(start_time):
    total_seconds = int((datetime.now() - start_time).total_seconds())
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    return f"{hours:02d}h{minutes:02d}m{seconds:02d}s"


def finalize_model_run_dir(model_run_dir, training_start_time):
    elapsed_str = format_elapsed_for_name(training_start_time)
    base_dir = os.path.dirname(model_run_dir)
    run_prefix = os.path.basename(model_run_dir).split('__elapsed_')[0]
    target_dir = os.path.join(base_dir, f"{run_prefix}__elapsed_{elapsed_str}")

    if model_run_dir == target_dir:
        return model_run_dir

    if os.path.exists(target_dir):
        suffix = 1
        while os.path.exists(f"{target_dir}_{suffix}"):
            suffix += 1
        target_dir = f"{target_dir}_{suffix}"

    os.rename(model_run_dir, target_dir)
    return target_dir


def is_checkpoint_due(curr_episode, start_episode, gap):
    return (
        gap > 0 and
        curr_episode >= start_episode and
        (curr_episode - start_episode) % gap == 0
    )


def is_archive_checkpoint_due(curr_episode):
    return (
        is_checkpoint_due(curr_episode, ARCHIVE_CHECKPOINT_START_EPISODE, ARCHIVE_CHECKPOINT_GAP) or
        is_checkpoint_due(
            curr_episode,
            ARCHIVE_CHECKPOINT_FREQUENT_START_EPISODE,
            ARCHIVE_CHECKPOINT_FREQUENT_GAP,
        )
    )


def main():
    ray.init()
    print("Welcome to RL autonomous exploration!")
    writer = SummaryWriter(train_path)
    os.makedirs(model_path, exist_ok=True)
    os.makedirs(gifs_path, exist_ok=True)

    # use GPU/CPU for driver/worker
    device = torch.device('cuda') if USE_GPU_GLOBAL else torch.device('cpu')
    local_device = torch.device('cuda') if USE_GPU else torch.device('cpu')
    
    # initialize neural networks
    global_policy_net = PolicyNet(INPUT_DIM, EMBEDDING_DIM, ACTION_FEATURE_DIM).to(device)
    global_q_net1 = QNet(INPUT_DIM, EMBEDDING_DIM, ACTION_FEATURE_DIM).to(device)
    global_q_net2 = QNet(INPUT_DIM, EMBEDDING_DIM, ACTION_FEATURE_DIM).to(device)
    log_alpha = torch.FloatTensor([-2]).to(device)  # not trainable when loaded from checkpoint, manually tune it for now
    log_alpha.requires_grad = True

    global_target_q_net1 = QNet(INPUT_DIM, EMBEDDING_DIM, ACTION_FEATURE_DIM).to(device)
    global_target_q_net2 = QNet(INPUT_DIM, EMBEDDING_DIM, ACTION_FEATURE_DIM).to(device)
    
    # initialize optimizers
    global_policy_optimizer = optim.Adam(global_policy_net.parameters(), lr=LR)
    global_q_net1_optimizer = optim.Adam(global_q_net1.parameters(), lr=LR)
    global_q_net2_optimizer = optim.Adam(global_q_net2.parameters(), lr=LR)
    log_alpha_optimizer = optim.Adam([log_alpha], lr=1e-4)

    # initialize decay (not use)
    policy_lr_decay = optim.lr_scheduler.StepLR(global_policy_optimizer, step_size=DECAY_STEP, gamma=0.96)
    q_net1_lr_decay = optim.lr_scheduler.StepLR(global_q_net1_optimizer,step_size=DECAY_STEP, gamma=0.96)
    q_net2_lr_decay = optim.lr_scheduler.StepLR(global_q_net2_optimizer,step_size=DECAY_STEP, gamma=0.96)
    log_alpha_lr_decay = optim.lr_scheduler.StepLR(log_alpha_optimizer, step_size=DECAY_STEP, gamma=0.96)
    
    # target entropy for SAC
    entropy_target = 0.05 * (-np.log(1 / K_SIZE))

    training_start_time = datetime.now()
    print(f"Training started at {training_start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    run_start_str = training_start_time.strftime('%Y%m%d_%H%M%S')
    run_name = f"{FOLDER_NAME}_{run_start_str}"
    wandb_run = init_wandb(run_name)
    model_run_dir = os.path.join(model_path, f"run_{run_start_str}__elapsed_running")
    os.makedirs(model_run_dir, exist_ok=True)
    print(f"Model checkpoints directory: {model_run_dir}")

    def save_model_checkpoint(checkpoint_episode, save_latest=True, save_archive=False):
        print('Saving model', end='\n')
        checkpoint = {
            "policy_model": global_policy_net.state_dict(),
            "q_net1_model": global_q_net1.state_dict(),
            "q_net2_model": global_q_net2.state_dict(),
            "log_alpha": log_alpha,
            "policy_optimizer": global_policy_optimizer.state_dict(),
            "q_net1_optimizer": global_q_net1_optimizer.state_dict(),
            "q_net2_optimizer": global_q_net2_optimizer.state_dict(),
            "log_alpha_optimizer": log_alpha_optimizer.state_dict(),
            "episode": checkpoint_episode,
            "policy_lr_decay": policy_lr_decay.state_dict(),
            "q_net1_lr_decay": q_net1_lr_decay.state_dict(),
            "q_net2_lr_decay": q_net2_lr_decay.state_dict(),
            "log_alpha_lr_decay": log_alpha_lr_decay.state_dict(),
        }

        if save_latest:
            path_checkpoint = os.path.join(model_run_dir, 'checkpoint.pth')
            torch.save(checkpoint, path_checkpoint)
            print(f'Saved model to {path_checkpoint}', end='\n')

        if save_archive:
            archive_checkpoint = os.path.join(model_run_dir, f'checkpoint_episode_{checkpoint_episode}.pth')
            torch.save(checkpoint, archive_checkpoint)
            print(f'Saved archive checkpoint to {archive_checkpoint}', end='\n')

    curr_episode = 0
    target_q_update_counter = 1

    # load model and optimizer trained before
    if LOAD_MODEL:
        print('Loading Model...')
        checkpoint = torch.load(model_path + '/checkpoint.pth')
        global_policy_net.load_state_dict(checkpoint['policy_model'])
        global_q_net1.load_state_dict(checkpoint['q_net1_model'])
        global_q_net2.load_state_dict(checkpoint['q_net2_model'])
        # log_alpha = checkpoint['log_alpha']  # not trainable when loaded from checkpoint, manually tune it for now
        global_policy_optimizer.load_state_dict(checkpoint['policy_optimizer'])
        global_q_net1_optimizer.load_state_dict(checkpoint['q_net1_optimizer'])
        global_q_net2_optimizer.load_state_dict(checkpoint['q_net2_optimizer'])
        log_alpha_optimizer.load_state_dict(checkpoint['log_alpha_optimizer'])
        policy_lr_decay.load_state_dict(checkpoint['policy_lr_decay'])
        q_net1_lr_decay.load_state_dict(checkpoint['q_net1_lr_decay'])
        q_net2_lr_decay.load_state_dict(checkpoint['q_net2_lr_decay'])
        log_alpha_lr_decay.load_state_dict(checkpoint['log_alpha_lr_decay'])
        curr_episode = checkpoint['episode']

        print("curr_episode set to ", curr_episode)
        print(log_alpha)
        print(global_policy_optimizer.state_dict()['param_groups'][0]['lr'])

    global_target_q_net1.load_state_dict(global_q_net1.state_dict())
    global_target_q_net2.load_state_dict(global_q_net2.state_dict())
    global_target_q_net1.eval()
    global_target_q_net2.eval()

    # launch meta agents
    meta_agents = [RLRunner.remote(i) for i in range(NUM_META_AGENT)]

    # get global networks weights
    weights_set = []
    if device != local_device:
        policy_weights = global_policy_net.to(local_device).state_dict()
        q_net1_weights = global_q_net1.to(local_device).state_dict()
        global_policy_net.to(device)
        global_q_net1.to(device)
    else:
        policy_weights = global_policy_net.to(local_device).state_dict()
        q_net1_weights = global_q_net1.to(local_device).state_dict()
    weights_set.append(policy_weights)
    weights_set.append(q_net1_weights)

    # distributed training if multiple GPUs available
    dp_policy = nn.DataParallel(global_policy_net)
    dp_q_net1 = nn.DataParallel(global_q_net1)
    dp_q_net2 = nn.DataParallel(global_q_net2)
    dp_target_q_net1 = nn.DataParallel(global_target_q_net1)
    dp_target_q_net2 = nn.DataParallel(global_target_q_net2)

    # launch the first job on each runner
    job_list = []
    for i, meta_agent in enumerate(meta_agents):
        if curr_episode >= TOTAL_TRAIN_EPISODE:
            break
        curr_episode += 1
        job_list.append(meta_agent.job.remote(weights_set, curr_episode))

    reached_episode_limit = curr_episode >= TOTAL_TRAIN_EPISODE
    if reached_episode_limit:
        print(f"Reached TOTAL_TRAIN_EPISODE ({TOTAL_TRAIN_EPISODE}); no new episodes will be launched.")
    last_checkpoint_episode = None
    last_archive_checkpoint_episode = None
    
    # initialize metric collector
    metric_name = ['travel_dist', 'success_rate', 'explored_rate']
    training_data = []
    selected_sum = np.zeros(ACTION_FEATURE_DIM)
    selected_count = 0
    perf_metrics = {}
    for n in metric_name:
        perf_metrics[n] = []

    # initialize training replay buffer
    experience_buffer = []
    for i in range(17):
        experience_buffer.append([])
    
    # collect data from worker and do training
    swanlab_run = None
    try:
        swanlab_run = init_swanlab(run_name)
        while job_list:
            # wait for any job to be completed
            done_id, job_list = ray.wait(job_list)
            # get the results
            done_jobs = ray.get(done_id)

            # save experience and metric
            last_info = None
            for job in done_jobs:
                job_results, metrics, info = job
                last_info = info
                for i in range(len(experience_buffer)):
                    experience_buffer[i] += job_results[i]
                for n in metric_name:
                    perf_metrics[n].append(metrics[n])
                # Weight episodes by their executed steps, independent of replay sampling.
                selected_sum += metrics['selected_action_sum']
                selected_count += metrics['selected_action_count']

            # launch new task
            if curr_episode < TOTAL_TRAIN_EPISODE:
                curr_episode += 1
                job_list.append(meta_agents[last_info['id']].job.remote(weights_set, curr_episode))
            elif not reached_episode_limit:
                reached_episode_limit = True
                print(f"Reached TOTAL_TRAIN_EPISODE ({TOTAL_TRAIN_EPISODE}); no new episodes will be launched.")
            
            # start training
            if curr_episode % 1 == 0 and len(experience_buffer[0]) >= MINIMUM_BUFFER_SIZE:
                print("training")

                # keep the replay buffer size
                if len(experience_buffer[0]) >= REPLAY_SIZE:
                    for i in range(len(experience_buffer)):
                        experience_buffer[i] = experience_buffer[i][-REPLAY_SIZE:]

                indices = range(len(experience_buffer[0]))

                # training for n times each step
                for j in range(8):
                    # randomly sample a batch data
                    sample_indices = random.sample(indices, BATCH_SIZE)
                    rollouts = []
                    for i in range(len(experience_buffer)):
                        rollouts.append([experience_buffer[i][index] for index in sample_indices])

                    # stack batch data to tensors
                    node_inputs_batch = torch.stack(rollouts[0]).to(device)
                    edge_inputs_batch = torch.stack(rollouts[1]).to(device)
                    action_inputs_batch = torch.stack(rollouts[2]).to(device)
                    current_inputs_batch = torch.stack(rollouts[3]).to(device)
                    node_padding_mask_batch = torch.stack(rollouts[4]).to(device)
                    edge_padding_mask_batch = torch.stack(rollouts[5]).to(device)
                    edge_mask_batch = torch.stack(rollouts[6]).to(device)
                    action_batch = torch.stack(rollouts[7]).to(device)
                    reward_batch = torch.stack(rollouts[8]).to(device)
                    done_batch = torch.stack(rollouts[9]).to(device)
                    next_node_inputs_batch = torch.stack(rollouts[10]).to(device)
                    next_edge_inputs_batch = torch.stack(rollouts[11]).to(device)
                    next_action_inputs_batch = torch.stack(rollouts[12]).to(device)
                    next_current_inputs_batch = torch.stack(rollouts[13]).to(device)
                    next_node_padding_mask_batch = torch.stack(rollouts[14]).to(device)
                    next_edge_padding_mask_batch = torch.stack(rollouts[15]).to(device)
                    next_edge_mask_batch = torch.stack(rollouts[16]).to(device)

                    # SAC
                    with torch.no_grad():
                        q_values1, _ = dp_q_net1(node_inputs_batch, edge_inputs_batch, action_inputs_batch, current_inputs_batch, node_padding_mask_batch, edge_padding_mask_batch, edge_mask_batch)
                        q_values2, _ = dp_q_net2(node_inputs_batch, edge_inputs_batch, action_inputs_batch, current_inputs_batch, node_padding_mask_batch, edge_padding_mask_batch, edge_mask_batch)
                        q_values = torch.min(q_values1, q_values2)

                    logp = dp_policy(node_inputs_batch, edge_inputs_batch, action_inputs_batch, current_inputs_batch, node_padding_mask_batch, edge_padding_mask_batch, edge_mask_batch)
                    policy_loss = torch.sum((logp.exp().unsqueeze(2) * (log_alpha.exp().detach() * logp.unsqueeze(2) - q_values.detach())), dim=1).mean()

                    global_policy_optimizer.zero_grad()
                    policy_loss.backward()
                    policy_grad_norm = torch.nn.utils.clip_grad_norm_(global_policy_net.parameters(), max_norm=100, norm_type=2)
                    global_policy_optimizer.step()
                    
                    with torch.no_grad():
                        next_logp = dp_policy(next_node_inputs_batch, next_edge_inputs_batch, next_action_inputs_batch, next_current_inputs_batch, next_node_padding_mask_batch, next_edge_padding_mask_batch, next_edge_mask_batch)
                        next_q_values1, _ = dp_target_q_net1(next_node_inputs_batch, next_edge_inputs_batch, next_action_inputs_batch, next_current_inputs_batch, next_node_padding_mask_batch, next_edge_padding_mask_batch, next_edge_mask_batch)
                        next_q_values2, _ = dp_target_q_net2(next_node_inputs_batch, next_edge_inputs_batch, next_action_inputs_batch, next_current_inputs_batch, next_node_padding_mask_batch, next_edge_padding_mask_batch, next_edge_mask_batch)
                        next_q_values = torch.min(next_q_values1, next_q_values2)
                        value_prime_batch = torch.sum(next_logp.unsqueeze(2).exp() * (next_q_values - log_alpha.exp() * next_logp.unsqueeze(2)), dim=1).unsqueeze(1)
                        target_q_batch = reward_batch + GAMMA * (1 - done_batch) * value_prime_batch
                    
                    mse_loss = nn.MSELoss()
                    q_values1, _ = dp_q_net1(node_inputs_batch, edge_inputs_batch, action_inputs_batch, current_inputs_batch, node_padding_mask_batch, edge_padding_mask_batch, edge_mask_batch)
                    q1 = torch.gather(q_values1, 1, action_batch)
                    q1_loss = mse_loss(q1, target_q_batch.detach()).mean()

                    global_q_net1_optimizer.zero_grad()
                    q1_loss.backward()
                    q_grad_norm = torch.nn.utils.clip_grad_norm_(global_q_net1.parameters(), max_norm=20000, norm_type=2)
                    global_q_net1_optimizer.step()
                    
                    q_values2, _ = dp_q_net2(node_inputs_batch, edge_inputs_batch, action_inputs_batch, current_inputs_batch, node_padding_mask_batch, edge_padding_mask_batch, edge_mask_batch)
                    q2 = torch.gather(q_values2, 1, action_batch)
                    q2_loss = mse_loss(q2, target_q_batch.detach()).mean()

                    global_q_net2_optimizer.zero_grad()
                    q2_loss.backward()
                    q_grad_norm = torch.nn.utils.clip_grad_norm_(global_q_net2.parameters(), max_norm=20000, norm_type=2)
                    global_q_net2_optimizer.step()

                    entropy = (logp * logp.exp()).sum(dim=-1)
                    alpha_loss = -(log_alpha * (entropy.detach() + entropy_target)).mean()

                    log_alpha_optimizer.zero_grad()
                    alpha_loss.backward()
                    log_alpha_optimizer.step()

                    target_q_update_counter += 1
                    #print("target q update counter", target_q_update_counter % 1024)

                #policy_lr_decay.step()
                #q_net1_lr_decay.step()
                #q_net2_lr_decay.step()
                #log_alpha_lr_decay.step()

                # data record to be written in tensorboard
                perf_data = []
                for n in metric_name:
                    perf_data.append(np.nanmean(perf_metrics[n]))
                data = [reward_batch.mean().item(), value_prime_batch.mean().item(), policy_loss.item(), q1_loss.item(),
                        entropy.mean().item(), policy_grad_norm.item(), q_grad_norm.item(), log_alpha.item(), alpha_loss.item(), *perf_data]
                training_data.append(data)

            # write record to tensorboard
            if len(training_data) >= SUMMARY_WINDOW:
                elapsed_time = datetime.now() - training_start_time
                elapsed_str = str(elapsed_time).split('.')[0]
                print(f"[Episode {curr_episode}] Elapsed training time: {elapsed_str}")
                selected_mean = selected_sum / selected_count if selected_count else None
                writeToTensorBoard(writer, training_data, curr_episode, wandb_run=wandb_run,
                                   selected_mean=selected_mean, swanlab_run=swanlab_run)
                selected_sum.fill(0)
                selected_count = 0
                training_data = []
                perf_metrics = {}
                for n in metric_name:
                    perf_metrics[n] = []

            # get the updated global weights
            weights_set = []
            if device != local_device:
                policy_weights = global_policy_net.to(local_device).state_dict()
                q_net1_weights = global_q_net1.to(local_device).state_dict()
                global_policy_net.to(device)
                global_q_net1.to(device)
            else:
                policy_weights = global_policy_net.to(local_device).state_dict()
                q_net1_weights = global_q_net1.to(local_device).state_dict()
            weights_set.append(policy_weights)
            weights_set.append(q_net1_weights)
            
            # update the target q net
            if target_q_update_counter > 64:
                print("update target q net")
                target_q_update_counter = 1
                global_target_q_net1.load_state_dict(global_q_net1.state_dict())
                global_target_q_net2.load_state_dict(global_q_net2.state_dict())
                global_target_q_net1.eval()
                global_target_q_net2.eval()

            # save the model
            should_save_checkpoint = curr_episode % 32 == 0 and curr_episode != last_checkpoint_episode
            should_archive_checkpoint = (
                is_archive_checkpoint_due(curr_episode) and
                curr_episode != last_archive_checkpoint_episode
            )
            if should_save_checkpoint or should_archive_checkpoint:
                save_model_checkpoint(curr_episode, should_save_checkpoint, should_archive_checkpoint)
                if should_save_checkpoint:
                    last_checkpoint_episode = curr_episode
                if should_archive_checkpoint:
                    last_archive_checkpoint_episode = curr_episode

        if curr_episode >= TOTAL_TRAIN_EPISODE:
            save_model_checkpoint(curr_episode, save_latest=True, save_archive=is_archive_checkpoint_due(curr_episode))
            print(f"Stopped training because TOTAL_TRAIN_EPISODE ({TOTAL_TRAIN_EPISODE}) was reached.")

    
    except KeyboardInterrupt:
        print("CTRL_C pressed. Killing remote workers")
        for a in meta_agents:
            ray.kill(a)
    finally:
        try:
            if os.path.exists(model_run_dir):
                final_model_run_dir = finalize_model_run_dir(model_run_dir, training_start_time)
                print(f"Final checkpoint directory: {final_model_run_dir}")
        finally:
            if swanlab_run is not None:
                swanlab_run.finish()
            writer.close()
            if wandb_run is not None:
                wandb_run.finish()


if __name__ == "__main__":
    main()
