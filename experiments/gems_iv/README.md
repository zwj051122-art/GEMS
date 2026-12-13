# GEMS-IV 通用结构感知优化

[研究索引](../../RESEARCH.md) · [Rulebook v0.2](../../rulebook/GEMS-IV.md) · [规则注册表](../../rulebook/gems-v0.2.json)

实验使用可复现的 LP 和保留原始坐标的解质量检查。正式 cuPDLPx 对照运行在 Tesla V100 PCIe 32 GiB，使用 [GEMS-R2 Scan 构建](../gems_r2/README.md)和 [B2 耦合布局构建](../gems_b2/README.md)。OpenCL 跨硬件对照使用独立的 FP64 实现。

## IV-A 数学规则和冲突验证

`rules.analyze` 读取 LP 系数、约束和变量边界，返回识别证据、候选、GPU 后端及规则冲突。`rules.materialize` 对已注册候选生成等价模型和原坐标恢复映射。谱证书在实际矩阵缩放后再次检查，Scan 路径要求经过确认的单位前缀。规则版本控制候选准入。鲁棒性测试覆盖行列置换、系数扰动、结构缺失、组合顺序和不兼容规则。

```bash
python experiments/gems_iv/robustness.py --output robustness
```

## IV-B 跨问题完整求解

[模型与证明](IV-B.md)包含多商品流的守恒冗余消除、多期库存的递推以及多场景 LP 的非预见性消元。训练和留出使用不同模型种子，每个族含三个规模。每个 LP 做原表达 CPU、原表达 GPU 及规则候选的冷调用比较。两个共同求解上限为 0.2 s 和 2 s，明确记录原问题验收、超时、实际初始化路径及显存。

在 [第二轮依赖](../gems_stage2/requirements.txt)上为采集添加 `nvidia-ml-py==13.620.70`，为训练添加 `scikit-learn==1.10.0`。OpenCL 对照添加 `pyopencl==2026.1.5`。`V100` 上显存采用 NVML 每 5 ms 查询候选子进程的样本最大值，含 CUDA 上下文。CPU 条目无 GPU 显存，瞬时未采到的 GPU 峰值默认为缺失。

```bash
export CUDA_PATH=/usr/local/cuda-12.9 CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python experiments/gems_iv/bench_audit.py --output ivb-cpu
python experiments/gems_iv/suite.py --probe /path/to/native-r2 \
  --coupled-probe /path/to/native-coupled --output ivb-trials
```

## IV-C 预测训练与留出

两个随机森林基线分别使用规模与候选标识，以及追加度数分布、耦合拓扑、图分量、符号和规则识别特征。模型输出限定预算内至验收解的耗时、GPU 显存样本峰值和达到原问题精度的概率。时间标签包含结构分析，再加截在求解上限加 1 秒处的候选冷路径耗时。超时和验收失败在该候选预算处记为无验收事件。峰值训练只使用有采样的 GPU 记录。评估按 LP 去重，并做新种子留出和逐问题族留出。完整求解数据的硬件特征在本轮固定为 V100。

```bash
python experiments/gems_iv/predict.py --trials ivb-trials/trials.csv --output ivc
```

## IV-D 带实际测量的选择

决策入口读取 LP，调用规则验证器，根据预测过滤显存预算并排名，对短名单作实际求解和原问题验证。按通过验证的实测耗时选取结果。无校准、预算过滤、求解或验收失败时可使用原 LP 的 HiGHS 回退。`gpu` 策略优先评估 GPU，`any` 策略也允许直接选 CPU。证据包括测试整条选择路径的 9 个留出 LP，以及故意压缩求解限时的回退对照。总耗时包括结构分析、预测和实际尝试的全部候选。

当前完整入口和原空间对偶检查的支持范围为具有有限变量边界的连续最小化 LP。`--blocks` 可指定等宽列划分。网络流和场景 LP 在实际列顺序支持时可自行识别该划分。

```bash
python experiments/gems_iv/decide.py --probe /path/to/native-r2 \
  --coupled-probe /path/to/native-coupled --model ivc/model.json \
  --benchmarks --oracle ivb-trials/trials.csv --output ivd
python experiments/gems_iv/decide.py --probe /path/to/native-r2 \
  --coupled-probe /path/to/native-coupled --model ivc/model.json \
  --input /path/to/input.mps --output selected
```

## 补充实验

- [B3 扩展留出与超时处理](B3.md)给出不同种子、块数、块宽下的匹配对照和删失后评分。
- [FP64 跨 GPU 对照](CROSS_GPU.md)对齐两种硬件的算子实现、输入和精度检查。
- [跨 GPU 完整 LP](cross-solve.md)用相同的便携 PDHG 对照显式前缀与递推表达，并以原 LP 的 HiGHS 参考独立验收。
