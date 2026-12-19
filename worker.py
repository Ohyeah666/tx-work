from collections import Counter
import os

import imageio
import torch
from env import Env
from observation import graph_observation, STATE_FIELDS, NEXT_STATE_FIELDS, REPLAY_FIELDS
from parameter import *


class Worker:
    def __init__(self, meta_agent_id, policy_net, q_net, global_step, device='cuda', greedy=False, save_image=False):
        self.device = device
        self.greedy = greedy
        self.metaAgentID = meta_agent_id
        self.global_step = global_step
        self.node_padding_size = NODE_PADDING_SIZE
        self.k_size = K_SIZE
        self.save_image = save_image

        self.env = Env(map_index=self.global_step, k_size=self.k_size, plot=save_image)
        self.local_policy_net = policy_net
        self.local_q_net = q_net

        self.current_node_index = 0
        self.travel_dist = 0
        self.robot_position = self.env.start_position

        self.episode_buffer = [[] for _ in range(REPLAY_FIELDS)]
        self.perf_metrics = dict()
        self.topology_stats = Counter()

    def get_observations(self, collect_stats=True):
        return graph_observation(self.env, self.robot_position, self.k_size, self.device,
                                 node_padding_size=self.node_padding_size,
                                 stats=self.topology_stats if collect_stats else None)

    def select_node(self, observations):
        edge_inputs = observations[1]
        with torch.no_grad():
            logp_list = self.local_policy_net(*observations)

        if self.greedy:
            action_index = torch.argmax(logp_list, dim=1).long()
        else:
            action_index = torch.multinomial(logp_list.exp(), 1).long().squeeze(1)

        next_node_index = edge_inputs[0, 0, action_index.item()]
        next_position = self.env.node_coords[next_node_index]

        return next_position, action_index

    def save_observations(self, observations, fields=STATE_FIELDS):
        # Each observation is a fresh snapshot. Consecutive transitions can
        # share its storage because neither the model nor the environment mutates it.
        for field, tensor in zip(fields, observations):
            self.episode_buffer[field].append(tensor[0] if tensor is not None else None)

    def save_action(self, action_index):
        self.episode_buffer[6].append(action_index.view(1, 1))

    def save_reward_done(self, reward, done):
        self.episode_buffer[7].append(torch.tensor([[reward]], dtype=torch.float32, device=self.device))
        self.episode_buffer[8].append(torch.tensor([[int(done)]], device=self.device))

    def save_next_observations(self, observations):
        self.save_observations(observations, NEXT_STATE_FIELDS)

    def run_episode(self, curr_episode):
        done = False

        observations = self.get_observations()
        steps = range(128)
        for i in steps:
            self.save_observations(observations)
            next_position, action_index = self.select_node(observations)

            self.save_action(action_index)
            reward, done, self.robot_position, self.travel_dist = self.env.step(self.robot_position, next_position, self.travel_dist)
            self.save_reward_done(reward, done)
 
            observations = self.get_observations(collect_stats=not done and i < steps.stop - 1)
            self.save_next_observations(observations)

            # save a frame
            if self.save_image:
                if not os.path.exists(gifs_path):
                    os.makedirs(gifs_path)
                self.env.plot_env(self.global_step, gifs_path, i, self.travel_dist)

            if done:
                break

        # save metrics
        self.perf_metrics['travel_dist'] = self.travel_dist
        self.perf_metrics['explored_rate'] = self.env.explored_rate
        self.perf_metrics['success_rate'] = done
        self.perf_metrics['topology'] = self.topology_stats

        # save gif
        if self.save_image:
            path = gifs_path
            self.make_gif(path, curr_episode)

    def work(self, currEpisode):
        self.run_episode(currEpisode)

    def make_gif(self, path, n):
        with imageio.get_writer('{}/{}_explored_rate_{:.4g}.gif'.format(path, n, self.env.explored_rate), mode='I', duration=0.5) as writer:
            for frame in self.env.frame_files:
                image = imageio.imread(frame)
                writer.append_data(image)
        print('gif complete\n')

        # Remove files
        for filename in self.env.frame_files[:-1]:
            os.remove(filename)


