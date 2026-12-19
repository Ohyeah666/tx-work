# ARiADNE
 Public code and model of <a href="https://arxiv.org/pdf/2301.11575.pdf">ARiADNE: A Reinforcement learning approach using Attention-based Deep Networks for Exploration</a>, which is accepted for the oral presentation at ICRA 2023.

## Run

#### Dependencies
* `python == 3.10.8`
* `pytorch == 1.12.0`
* `ray == 2.1.0`
* `scikit-image == 0.19.3`
* `scikit-learn == 1.2.0`
* `scipy == 1.9.3`
* `matplotlib == 3.6.2`
* `tensorboard == 2.11.0`
* `wandb`


#### Training
1. Set training parameters in `parameter.py`.
2. Set `USE_WANDB`, `WANDB_PROJECT`, `WANDB_ENTITY`, and `WANDB_MODE` in `parameter.py` if you want to log training metrics to Weights & Biases.
3. Run `python driver.py`

#### Evaluation
1. Set parameters in `test_parameter.py`.
2. Run `python test_driver.py`.

### Candidate-centric multi-scale attention

Set both switches in `parameter.py` before starting training or evaluation. The default is the full model.

| Experiment | `USE_BOTTLENECK` | `USE_LONG_RANGE` | Output folder |
| --- | --- | --- | --- |
| Baseline | False | False | `hopformer_baseline` |
| Bottleneck only | True | False | `hopformer_bottleneck` |
| Long-range only | False | True | `hopformer_long_range` |
| Full | True | True | `hopformer_full` |

Each variant has separate subdirectories under `model/`, `train/` and `gifs/`. Training starts from scratch. To resume, set `LOAD_MODEL_PATH` to a checkpoint file and `LOAD_MODEL = True`. Evaluation defaults to the latest completed run of the selected variant with a final checkpoint for `TOTAL_TRAIN_EPISODE`. Set `TEST_CHECKPOINT` in `test_parameter.py` to evaluate a specific file. The switches still control the masks when using an explicit checkpoint, including an original ARiADNE checkpoint.

The first five encoder layers use the original directed local mask. In layer six, each valid candidate can attend to itself and a set of positive-utility targets, excluding the robot's current node. Head 7 selects targets at 4–6 hops with an intermediate vertex common to every path of at most six hops. Head 8 selects all reachable targets beyond six hops. Each head independently keeps the local mask when its set is empty. All other rows and heads stay local. The physical action list and order are unchanged.

`topology.py` computes directed unweighted distances from the candidates. For a target with a remaining hop budget, it intersects the mandatory vertices of all feasible predecessor paths, then includes the target itself. Memoization and integer bit sets let targets reuse work. The source is excluded, so a bit other than the target marks a bottleneck. This includes detours up to six hops.

`observation.py` computes these relations once on the observed graph before padding. Replay stores one byte per action slot and node (0 for neither head, 1 for head 7, 2 for head 8). Both current and next observations carry their own table. Policy and critic calls also accept the original six tensors and compute the table if omitted.

### Attention diagnostics and Distance@95%

Training always logs `Attention/h7_activation_ratio` and `Attention/h8_activation_ratio` to TensorBoard and to W&B when enabled. Each ratio counts valid candidates with at least one selected target for that head, divided by all valid candidates in the logging window. Only states used for rollout decisions contribute. A disabled head has zero activations. Set `TOPOLOGY_DEBUG = True` in `parameter.py` for additional target counts and CPU selection time.

Set `ACTION_CHANGE_DIAGNOSTICS = True` in `test_parameter.py` to compare four forwards per decision with identical weights, observations and cached topology. Full enables both heads and controls the robot even if the training switches select an ablation. The other three forwards restore local attention on H7, H8 or both. Each change ratio counts argmax disagreements with Full divided by all decisions, including steps where neither head activated. The default is `False`, which uses one forward with the configured heads and leaves the change fields blank.

Every `python test_driver.py` run writes `per_map.csv` and `summary.csv` under `results/metrics/<FOLDER_NAME>/<test_set>_<timestamp>/`. The driver sorts maps by episode and pools raw counts across maps. Ratios are in [0, 1]. Distance@95% is the cumulative path length at the first observed coverage of at least 95%, including the initial scan at distance zero. Maps that miss the threshold have `reached_95=False` and an empty distance field. The summary reports their count and computes distance mean and population standard deviation only for maps that reached 95%. Both fields stay empty if none did.

Run `python -m pytest -q tests` with pytest installed to check the deletion oracle, per-head visibility, action masking, replay snapshots and gradients.

## Files
* `parameter.py` Training parameters and shared attention switches.
* `driver.py` Driver of training program, maintain & update the global network.
* `runner.py` Wrapper of the local network.
* `worker.py` Interact with environment and collect episode experience.
* `model.py` Define attention-based network.
* `env.py` Autonomous exploration environment.
* `graph_generator.py` Generate and update the collision-free graph.
* `node.py` Initialize and update nodes in the coliision-free graph.
* `sensor.py` Simulate the sensor model of Lidar.
* `/model` Trained model.
* `/DungeonMaps` Maps of training environments provided by <a href="https://github.com/RobustFieldAutonomyLab/DRL_robot_exploration">Chen et al.</a>.

### Demo of ARiADNE



<div>
   <img src="gifs/demo_1.gif" width="360"/><img src="gifs/demo_2.gif" width="360"/>
   <img src="gifs/demo_3.gif" width="360"/><img src="gifs/demo_4.gif" width="360"/>
</div>

### Cite
If you find our work helpful or enlightening, feel free to cite our paper:
```
@INPROCEEDINGS{cao2023ariadne,
  author={Cao, Yuhong and Hou, Tianxiang and Wang, Yizhuo and Yi, Xian and Sartoretti, Guillaume},
  booktitle={2023 IEEE International Conference on Robotics and Automation (ICRA)}, 
  title={ARiADNE: A Reinforcement learning approach using Attention-based Deep Networks for Exploration}, 
  year={2023},
  volume={},
  number={},
  pages={10219-10225},
  doi={10.1109/ICRA48891.2023.10160565}}
```

### Authors
[Yuhong Cao](https://github.com/caoyuhong001)\
Tianxiang Hou\
[Yizhuo Wang](https://github.com/wyzh98)\
Xian Yi\
[Guillaume Sartoretti](https://github.com/gsartoretti)
