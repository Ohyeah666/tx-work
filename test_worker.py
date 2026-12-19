import csv
import os
from collections import Counter

import imageio
import numpy as np
import torch
from env import Env
from evaluation import ABLATIONS
from observation import graph_observation
from test_parameter import *


class TestWorker:
    def __init__(self, meta_agent_id, policy_net, global_step, device='cuda', greedy=False, save_image=False,
                 gifs_dir=None, test_set_name=TEST_SET_NAME):
        self.device = device
        self.greedy = greedy
        self.metaAgentID = meta_agent_id
        self.global_step = global_step
        self.k_size = K_SIZE
        self.save_image = save_image
        self.gifs_path = gifs_dir or gifs_path

        self.env = Env(map_index=self.global_step, k_size=self.k_size, plot=save_image, test=True,
                       test_set_name=test_set_name)
        self.local_policy_net = policy_net
        self.travel_dist = 0
        self.robot_position = self.env.start_position
        self.perf_metrics = dict()
        self.topology_stats = Counter()
        self.action_changes = (torch.zeros(len(ABLATIONS), dtype=torch.long, device=device)
                               if ACTION_CHANGE_DIAGNOSTICS else None)
        self.attention_heads = ((True, True) if ACTION_CHANGE_DIAGNOSTICS else
                                (policy_net.bottleneck, policy_net.long_range))

    def run_episode(self, curr_episode):
        done = False
        # Env.begin() scans the start pose but only step() updates explored_rate.
        distance_at_95 = 0.0 if self.env.evaluate_exploration_rate() >= 0.95 else None

        for i in range(128):
            observations = self.get_observations()
            next_position, action_index = self.select_node(observations)

            reward, done, self.robot_position, self.travel_dist = self.env.step(self.robot_position, next_position,
                                                                                self.travel_dist)
            if distance_at_95 is None and self.env.explored_rate >= 0.95:
                distance_at_95 = self.travel_dist

            # save evaluation data
            if SAVE_TRAJECTORY:
                if not os.path.exists(trajectory_path):
                    os.makedirs(trajectory_path)
                csv_filename = os.path.join(trajectory_path, 'ours_trajectory_result.csv')
                new_file = False if os.path.exists(csv_filename) else True
                field_names = ['dist', 'area']
                with open(csv_filename, 'a') as csvfile:
                    writer = csv.writer(csvfile)
                    if new_file:
                        writer.writerow(field_names)
                    csv_data = np.array([self.travel_dist, np.sum(self.env.robot_belief == 255)]).reshape(1, -1)
                    writer.writerows(csv_data)

            # save a frame
            if self.save_image:
                os.makedirs(self.gifs_path, exist_ok=True)
                self.env.plot_env(self.global_step, self.gifs_path, i, self.travel_dist)

            if done:
                break

        self.perf_metrics['travel_dist'] = self.travel_dist
        self.perf_metrics['explored_rate'] = self.env.explored_rate
        self.perf_metrics['success_rate'] = done
        self.perf_metrics['map_name'] = self.env.map_list[self.env.map_index]
        self.perf_metrics['distance_at_95'] = distance_at_95
        self.perf_metrics['decisions'] = i + 1
        self.perf_metrics['topology'] = self.topology_stats
        self.perf_metrics['action_changes'] = (dict(zip(ABLATIONS, self.action_changes.tolist()))
                                              if self.action_changes is not None else None)

        # save final path length
        if SAVE_LENGTH:
            if not os.path.exists(length_path):
                os.makedirs(length_path)
            csv_filename = os.path.join(length_path, 'ours_length_result.csv')
            new_file = False if os.path.exists(csv_filename) else True
            field_names = ['dist']
            with open(csv_filename, 'a') as csvfile:
                writer = csv.writer(csvfile)
                if new_file:
                    writer.writerow(field_names)
                csv_data = np.array([self.travel_dist]).reshape(-1,1)
                writer.writerows(csv_data)

        # save gif
        if self.save_image:
            self.make_gif(self.gifs_path, curr_episode)

    def get_observations(self):
        return graph_observation(self.env, self.robot_position, self.k_size, self.device,
                                 stats=self.topology_stats, attention_heads=self.attention_heads)

    def select_node(self, observations):
        edge_inputs = observations[1]
        with torch.no_grad():
            logp_list = self.local_policy_net(*observations, attention_heads=self.attention_heads)
            greedy_action = logp_list.argmax(dim=1)
            if self.action_changes is not None:
                # Every mode sees the same state, cached targets, action order and weights.
                alternatives = torch.stack([
                    self.local_policy_net(*observations, attention_heads=heads).argmax(dim=1)
                    for heads in ABLATIONS.values()
                ])
                self.action_changes += (alternatives != greedy_action).squeeze(1)

        if self.greedy:
            action_index = greedy_action
        else:
            action_index = torch.multinomial(logp_list.exp(), 1).long().squeeze(1)

        next_node_index = edge_inputs[0, 0, action_index.item()]
        next_position = self.env.node_coords[next_node_index]

        return next_position, action_index

    def make_gif(self, path, n):
        with imageio.get_writer('{}/{}_explored_rate_{:.4g}.gif'.format(path, n, self.env.explored_rate), mode='I', duration=0.5) as writer:
            for frame in self.env.frame_files:
                image = imageio.imread(frame)
                writer.append_data(image)
        print('gif complete\n')

        # Remove files
        for filename in self.env.frame_files[:-1]:
            os.remove(filename)

    def work(self, curr_episode):
        self.run_episode(curr_episode)
