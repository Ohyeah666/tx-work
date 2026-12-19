# 复核说明

本目录只存放诊断脚本、读数和一份独立的冻结权重。所有命令从项目根目录执行。使用本项目已有的 Python 3.10.8 环境，PyTorch 2.0.1+cu118、NumPy 1.25.2、SciPy 1.9.3、scikit-learn 1.2.0、scikit-image 0.19.3、W&B 0.13.11、TensorBoard 2.15.2、Matplotlib 3.6.2。无需启动 Ray、访问在线服务或使用 GPU。分析时从本机已有的 ariadne-env.tar.gz 解出临时环境。图使用 Noto Sans CJK。

## 仅复算统计和图

先将输出放到新建的临时目录。脚本在 D 下读写数据。读表程序对空数值按 NaN 处理。保留原始结果，另存新的输出。

```bash
export SRC="$PWD/diagnostics/hop_20261219"
export T="$(mktemp -d)" D="$(mktemp -d)"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR="$T/mpl"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cp "$SRC"/*.csv "$D/"
python "$SRC/curves.py" > "$D/curve_stats.txt"
python "$SRC/summarize.py" > "$D/summary.txt"
python "$SRC/robust.py" > "$D/robust.txt"
python "$SRC/strata.py" > "$D/strata.txt"
python "$SRC/figures.py"
```

## 从头复跑离线验证

沿用上面的环境变量，另选新目录。current.pth 是 8864 集的原始快照，含 optimizer 和两套 Q，仓库的全局忽略规则会忽略 pth 文件，跨机器移交时需单独带上。repro.pth 从本地历史只读导出。短跑 64 集的权重只用于比较早期敏感性。脚本不会给原实验写入任何内容。训练事件的读取限定到快照之前的最后一个日志点。W&B 只解析本地副本，活动文件的尾部可能随时间增长。

```bash
export T="$(mktemp -d)" D="$(mktemp -d)" WORKERS=4
cp "$SRC/current.pth" "$T/"
git cat-file blob c7aefb09b4b1ec3dd781598b0563118541a6ab77 > "$T/repro.pth"
sha256sum "$T"/*.pth
python -m pytest -q -p no:cacheprovider tests
for file in training rollout probe gradients sensitivity first_choice failure validate curves summarize robust strata figures
do
    nice -n 18 python "$SRC/$file.py" > "$D/$file.txt" || break
done
```

- `training.csv`、`log_check.txt`、`curve_stats.txt` 记录分文件提取、同源校验、均值与分块重采样。Off 为 dzor5cde，CNN 为 mqfuj0ge，CNNonly 为 iy1vgxcn，Edge 为 jvveoo89。不能将它们全部混作原版种子。
- `maps.csv` 每行对应一张图和一种实际执行的策略。dataset 和 index 联合作为主键的一部分，index 是文件名逆序的零基序号。先共享相同动作前缀，首次分歧前深复制完整环境，之后各自闭环执行。结果按 mode 筛选，不依赖行内顺序。ret 为全局未折扣环境奖励和，zero_utility 指移动前候选的 utility 为零。
- `states.csv` 只在 Full 轨迹上记录，各决策编号从 0 起。change 是 argmax 是否变化，tv 为动作概率总变差。q_subsample=1 表示系统抽样，0 为另外纳入的分歧状态，空白未计算。early 为独立短跑，repro 为给成熟原版权重外加掩码，两者只作干预敏感度校验。
- `moments.csv` 为第六层分头 Adam 二阶矩的均方根。`signal.csv` 逐图从 index mod 8 起每八步取一次，统计当前 SAC 策略损失对注意力分数的绝对梯度、删点可达性和目标集合重合度。`sensitivity.csv` 在同一抽样上固定 Full 前两名和拓扑，求归一化效用的局部导数。own 只经过该候选的 key，direct 为两候选 key 路径的差，total 含全局 query 路径。每行先在该目标集合内取绝对值平均。h7_6 与 other6 的配对键还包括 step 和 rank。
- `first_choice.csv` 每张存在双关分歧的图只干预第一次，随后立即恢复 Full。`failures.txt` 单独研究循环已经形成时干预一次的后果。这两个时刻不同。
- `summary.txt`、`robust.txt` 分别记录总体和超时敏感性统计。均值差为 Full 减对照。W/T/L 为差小于 −1e−6、绝对值不超过 1e−6、大于 1e−6 的图数。95% 区间取 NumPy 随机种子 20261219 下 20,000 次重采样的分位数。相同图集内以地图为单位。训练按日志点顺序分块。地图全集的均值是确定值，重采样只表示换一批类似地图时的波动。
- `validate.txt` 是与项目原生 TestWorker 的交叉核对。`manifest.sha256` 记录当次代码和权重指纹。运行时读取自生成的临时 .pt 观测缓存，不应提供外部来源缓存。


输出文本以所运行脚本的名字命名。仓库内归档将 training、curves、summarize、failure 四个脚本的输出分别命名为 log_check、curve_stats、summary、failures。若要重新排版离线查看页，将 render.py、report.md、三张 PNG 和 maps.csv 一起复制到新的 D 目录，在安装 Python Markdown 的环境中运行 `python "$D/render.py"`。原始报告的代码与附件链接采用相对路径。
