# 前沿感知的回合内轨迹访问计数

**Frontier-Aware Episodic Visitation Counting** · `tx-memo-1221` · 2026-12-21

## 一分钟掌握核心思路

机器人退出死胡同和在走廊里反复振荡，都可能沿原路返回。**区分这两种动作的关键，在于走过这段路之后，机器人能否更接近某个仍有探索价值的目标。**

本次改动保留节点输入 `[x, y, utility, guidepost, memory_i]`，为当前节点 $i$ 到每个有效邻居 $j$ 的候选动作增加三个连续特征。策略网络和价值网络都能看到这三列，取值均在 $[0,1]$ 内。

| 输入顺序 | 特征 | 回答的问题 |
| --- | --- | --- |
| 0 | $R_{ij}$ 路径重复程度 | 整段候选路径与本回合走过的路线重合多少，重复走过几次？ |
| 1 | $P_{ij}$ 前沿接近程度 | 朝某个剩余目标缩短的图距离，最多占这一步路程的多少？ |
| 2 | $B_{ij}$ 路径冗余评分 | 路径重复的同时，是否也缺少朝向前沿的进展？ |

假设一段路已经完整走过 3 次，每个采样点的软计数均为 3，因此 $R=1-1/\sqrt{4}=0.5$。下面用三种情境说明前沿信息如何改变对折返的判断。

| 情境 | $R$ | $P$ | $B$ | 如何理解 |
| --- | ---: | ---: | ---: | --- |
| 沿原路退出死胡同，边长 20，某个目标的图距离从 80 降至 60 | 0.50 | ≈ 1 | ≈ 0 | 折返也是通往前沿的有效一步 |
| 在走廊内往返，有可达目标，但没有靠近任何一个 | 0.50 | 0 | 0.50 | 这一步可能冗余 |
| 当前节点和候选邻居没有共同可达的目标 | 0.50 | 0 | 0 | 缺少判断依据，保留重复信息，冗余评分置零 |

**研究假设**是，结合路径重复程度和前沿接近程度，SAC 可以学会减少无效往返，同时保留穿过已探索区域的必要动作。三项特征只作为观测输入。奖励函数、SAC 损失、图构建和有效动作集合保持原样，没有额外探索奖励、人工 logits 惩罚或禁止回头的规则。

## 1. 从节点记忆扩展到整段路径

`guidepost` 标记节点是否访问过，`visit_count` 记录同一节点的访问次数。即使终点从未访问过，通往它的路也可能穿过已反复探索的走廊。为此，代码同时保留两种互补的历史信息。

| 维度 | 原有节点记忆 `memory_i` | 新增动作特征 $R_{ij}$ |
| --- | --- | --- |
| 描述对象 | 一个节点与近期轨迹的接近程度 | 整条候选边与历史运动线段的重合程度 |
| 历史范围 | 最近 64 个轨迹位置，时间衰减系数 0.95 | 本回合全部已执行线段，无时间衰减 |
| 距离与聚合 | 无向图距离，扩散尺度 80，取最大衰减响应 | 空间距离、方向与可见性筛选，核权重求和后饱和 |

每回合的 `route_node` 从起点开始。[Env.step()](../env.py) 执行动作后才追加实际到达的位置。决策时只使用截至当前位置的轨迹、当前 `robot_belief` 和当前观测图，不读取真实地图或未来前沿。

### R · 沿候选边累计软访问次数

设候选边长度为 $L_{ij}$。将它均分成 $M$ 段，每段取中点，避免把所有候选边共享的当前位置单独计入。

$$
M=\max(1,\lceil L_{ij}/4\rceil),\qquad
x_m=v_i+\frac{m+0.5}{M}(v_j-v_i),\quad m=0,\ldots,M-1
$$

对每个采样点 $x$，将其投影到历史线段 $h=(a,b)$ 所在直线，得到 $q=a+t(b-a)$。仅当下列条件同时满足时，该线段才贡献权重。

- $0\le t<1$，用半开区间减少相邻线段接头的重复计数。
- $d=\lVert x-q\rVert<24$ 像素，且 $|\cos\theta|\ge\cos 30^\circ$。同向和反向都计数，垂直交叉不计数。
- 从 $x$ 到 $q$ 的连线采样点均位于已知自由栅格（`255`）。障碍物、未知区域和越界都会使该匹配失效。

令 $\mathcal H_t(x)$ 为通过筛选的历史线段集合，重复经过的线段按实际次数计入。

$$
C_t(x)=\sum_{h\in\mathcal H_t(x)}\left[1-\left(\frac{d(x,h)}{24}\right)^2\right],
\qquad
R_{ij}=\frac{1}{M}\sum_{m=0}^{M-1}\left(1-\frac{1}{\sqrt{1+C_t(x_m)}}\right)
$$

先在每个采样点累加并做反平方根变换，再沿候选边取平均。第一步没有历史线段，所有 $R$ 均为 0。完整重走同一路段时，历史经过次数从 1 增至 3，$R$ 从约 0.293 增至 0.5。

### P · 对同一可达目标比较有向图距离

目标是当前 `utility > 0` 的图节点。对每条候选边，排除当前节点及无法从两端共同到达的目标。$D_t$ 是动作执行前同一张**有向观测图**上的加权最短路距离，边权为实际运动长度。

$$
F_{ij}=\{f\ne i\mid \mathrm{utility}(f)>0,\ D_t(i,f)<\infty,\ D_t(j,f)<\infty\}
$$

当 $F_{ij}$ 非空时，计算每个目标的距离缩短量占本步长度的比例，并取最大值。

$$
P_{ij}=\max_{f\in F_{ij}}\operatorname{clip}\left(
\frac{D_t(i,f)-D_t(j,f)}{L_{ij}+10^{-6}},\,0,\,1\right)
$$

这里始终对**同一个目标**做距离差，不能分别找离 $i$ 和 $j$ 最近的目标再相减。即便 `utility(j) = 0`，只要 $j$ 是通往某个目标的最短路上的中间节点，$P$ 也可接近 1。$P$ 表示对至少一个目标的接近程度，不保证下一步一定获得新信息。

### B · 用前沿进展解释重复运动

$$
B_{ij}=
\begin{cases}
R_{ij}(1-P_{ij}), & F_{ij}\ne\varnothing \\
0, & F_{ij}=\varnothing
\end{cases}
$$

没有共同可达目标时，$P$ 与 $B$ 同时置零。代码用 `comparable` 区分“有目标但没有进展”和“没有可比较目标”。保留 $R$、$P$ 两列，让网络可以区分首次经过与必要折返这两种低 $B$ 的动作。$B$ 是辅助判断的连续特征，高分也可能对应必要的绕行。

## 2. 从观测到 SAC 更新

| 环节 | 实现要点 | 代码入口 |
| --- | --- | --- |
| 观测构建 | 训练与测试共用 `build_node_and_action_features()`。节点 5 维，每步动作矩阵为 `[20, 3]`，保持原候选顺序 | [node_features.py](../node_features.py) |
| 批量计算 | 在 CPU 上筛除远处历史段，合并相同有向端点并保留次数，批量投影，仅对通过筛选的匹配检查可见性 | [trajectory_visitation.py](../trajectory_visitation.py) |
| 有向最短路 | 构造图注意力掩码时一并生成 CSR 邻接矩阵。以当前节点和有效邻居为源，单次调用 `dijkstra(directed=True)` | [node_features.py](../node_features.py) · [trajectory_visitation.py](../trajectory_visitation.py) |
| PolicyNet | `action_input_embedding` 将 3 维映射到 128 维，与邻居节点编码拼接后由 `neighbor_action_fusion` 融合，再送入 Pointer | [model.py](../model.py) |
| 双 Q 与目标双 Q | 各网络独立嵌入相同的三列特征，与当前节点、解码上下文及邻居编码一起估计动作价值 | [model.py](../model.py) |
| 回放与更新 | `episode_buffer[2]` 保存当前状态动作快照，`[12]` 保存下一状态快照。SAC 直接读取对应批次，训练时不重算轨迹 | [worker.py](../worker.py) · [driver.py](../driver.py) |

**注意区分动作槽位和节点编号。** 动作槽位 0 留给当前节点，padding 节点编号为 `-1`。节点编号 0 可以是合法邻居。自身和无效槽位的三列特征均为零。

几何计算提取自 `ariadne_path_batch.py` 的 `path_stats_batch()`，正式训练不依赖诊断脚本。原有 `memory_i` 继续由 [graph_generator.py](../graph_generator.py) 的 `get_decayed_route_memory()` 计算。

## 3. 配置与日志速查

[parameter.py](../parameter.py) 中的默认配置如下。

```python
USE_NODE_FEATURE_TRAJECTORY_MEMORY = True
USE_TRAJECTORY_MEMORY = True
USE_ACTION_FEATURES = True
USE_ACTION_FEATURE_PATH_REPETITION = True
USE_ACTION_FEATURE_FRONTIER_PROGRESS = True
USE_ACTION_FEATURE_REDUNDANCY = True

TRAJECTORY_SAMPLING_INTERVAL = 4
TRAJECTORY_MATCH_RADIUS = 24
TRAJECTORY_ANGLE_THRESHOLD = 30
FOLDER_NAME = 'frontier_aware_visitation'
LOAD_MODEL = False
```

旧的六个可选动作特征默认关闭。`INPUT_DIM` 和 `ACTION_FEATURE_DIM` 由开关自动计算，默认分别为 5 和 3。仅开启 $B$ 输入时，内部仍计算 $R$ 和 $P$。更改输入配置后，测试需使用相同配置训练出的权重。

训练沿用 32 个 Ray worker、每回合最多 128 步、总计 17,600 回合。`Worker` 在动作执行成功后读取执行前快照中被选中的有效槽位。`driver.py` 按原有 `SUMMARY_WINDOW = 32` 的周期汇总，用窗口内的特征总和除以实际执行动作数，排除 padding 和回放重采样。

| 指标 | 含义 |
| --- | --- |
| `Visitation/Selected_Path_Repetition` | 实际选择路径的平均重复程度 |
| `Visitation/Selected_Frontier_Progress` | 实际选择动作的平均前沿接近程度 |
| `Visitation/Selected_Redundancy` | 实际选择动作的平均冗余评分 |

当前分支默认启用 TensorBoard 和 SwanLab（`USE_SWANLAB = True`），关闭 W&B（`USE_WANDB = False`）。训练进程把同一批指标写到 TensorBoard 和本地 `metrics.jsonl`，由独立的 [SwanLab 日志进程](../swanlab_logger.py) 负责上传。日志位于 `train/frontier_aware_visitation/`，本地指标副本位于其下的 `swanlab/<run_name>/`。

12 月 21 日首轮训练在日志代码同步前已启动，因此由独立进程读取该轮 TensorBoard 事件文件，补录历史指标并跟踪新增窗口。查看 [本轮 SwanLab 曲线](https://swanlab.cn/@Ohyeah666/ARiADNE/runs/8dnaq6rr) 时建议用 Step 作为横轴，保留原始 episode 编号。补录数据的云端写入时间晚于实际训练时间。

权重位于 `model/frontier_aware_visitation/run_*__elapsed_*/`，其中 `checkpoint.pth` 为最新保存版本。

**解读结果时**，仅看 $R$ 或 $B$ 降低，无法确定探索效率是否提高。还需结合原有的行驶距离、探索率和成功率，检查策略是否在保持探索完整性的同时缩短了路径。实现与数据传递已通过正确性检查，实际收益仍待验证。相关边界用例见 [tests/test_node_features.py](../tests/test_node_features.py)。
