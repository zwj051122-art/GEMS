# GEMS-V1-B · 收敛感知的重构成本预测

[研究索引](../../RESEARCH.md) · [前一轮重构成本口径](../gems_v/README.md) · [适用规则](../../rulebook/GEMS-IV.md)

实验先复现 NA1 反例，再复用 V1-A 的 47 个 LP 和未插桩计时。扩展覆盖 20 个不同几何或拓扑的耦合实例及 6 个多块递推实例。模型输入只用运行前可以得到的规模、结构、谱特征。运行后的解、时间、迭代数和残差用作标签。

## 编译诊断构建

按 [R2](../gems_r2/README.md) 和 [B2](../gems_b2/README.md) 的说明各准备一份已加谱钩子的 cuPDLPx v0.4.1 源码。把源码另拷到实验目录，在两个拷贝上分别执行

```sh
python experiments/gems_vb/instrument.py /path/to/source-copy \
  experiments/gems_s1/native_s1.cpp /path/to/native_vb.cpp
```

按原两套配方编译动态库和探针，探针源码改为生成的 `native_vb.cpp`。V100 编译配置使用 CUDA 12.9、`CMAKE_CUDA_ARCHITECTURES=70`。这两个新探针用于诊断和限额试探。生产计时和完整候选执行使用 V1-A 的未插桩探针。固定权重和截断权重的对照在诊断源码的第三个拷贝运行 `weight_control.py` 后单独构建。该对照保持同一个步长、缩放配置和重启判据，实际重启时刻可随轨迹变化。

## 收敛数据库与反例诊断

依次将 `<campaign>` 换成 `mechanism`、`main`、`geometry` 和 `composition`。额外的 `weight` 使用权重对照探针作为 `--probe`。V1-A 原始模型归档提供 `v1a-full`，IV 的 B3 扩展归档提供 `b3`，压力组须提供前轮 S1 的两份归档显式 MPS。

```sh
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python experiments/gems_vb/observe.py --campaign <campaign> --output <campaign> \
  --probe /path/to/trace-scan --coupled-probe /path/to/trace-coupled \
  --v1 /path/to/v1a-full --large /path/to/s1-inputs --b3 /path/to/b3
python experiments/gems_vb/mechanism_report.py --mechanism mechanism --main main \
  --base-spectrum mechanism/scenario-d32-s5-seed7933/base-default-A/singular_values.npz \
  --na1-spectrum mechanism/scenario-d32-s5-seed7933/NA1-default-A/singular_values.npz --output diagnosis
```

`spectra.csv` 记录矩阵最大和次大奇异值、有效条件数、行列范数、阈值为 $10^{-6}\sigma_1$ 的数值近零计数，并另列矩形矩阵的结构空维数。不同阶段包含缩放前、PC 前和最终算子。反例另捕获 Ruiz 前阶段。全谱用直接 SVD、三对角或对称 Gram 特征值计算，方法在每行记录。最终 PC 算子还与实际 PC 公式重算值核对。

`trajectories.csv` 记录求解器每次实际终止判定的原生残差、步长、权重和内循环计数，默认间隔为 200 步。20 步的单独敏感性试验同时改变终止评估和重启判据的检查时机。映回原 LP 后，用原始界、行可行性、投影驻点、对偶价格合法性、原始–对偶间隙和 HiGHS 目标误差构成共同指标，记录首次到达 $10^{-4}$、$10^{-6}$、$10^{-8}$ 的实际检查点。曲线记录检查点之间的连线。插桩写盘和同步会影响诊断路径的端到端耗时。

NA1 反例另做逐步采集。在已添加常规追踪的 Scan 源码拷贝执行 `instrument_dense.py` 并重新编译，然后运行 `dense_collect.py --probe /path/to/dense-native --coupled-probe /path/to/trace-coupled --v1 /path/to/v1a-full --output dense`。CUDA Graph 内把每一步的近端投影写入专用缓冲区，保留默认的 200 步终止和重启检查。程序核对每个常规检查点的向量逐位一致，并在原 LP 上重新计算逐步指标。

## 预测器与预算概率

```sh
python experiments/gems_vb/dataset.py --main main --history /path/to/v1a-full/trials.csv \
  --geometry geometry --b3 /path/to/b3/solves.csv --output model_data.csv
python experiments/gems_vb/fit.py --data model_data.csv --output forecast
python experiments/gems_vb/portable.py --trained forecast/predictor.joblib --output forecast/portable.json
```

训练环境使用 NumPy、scikit-learn 1.10.0、XGBoost 3.4.1 和 joblib。划分按原 LP 做，正序显式与同种子递推输入归入同组。比较规则近邻、正则线性回归、随机森林和 XGBoost，以及传统、结构和谱输入。分阶段预测准备、初始化、迭代次数、单次迭代成本和恢复验收，最后相加。单次迭代成本用原生 API 扣除谱估计的余量除以主迭代数，含部分固定 API 开销。解读主循环时可与诊断的循环计时交叉核对。

迭代预算使用 400、2,000 和 8,000 步，冷时间预算使用 600 和 1,200 ms。已验收运行提供事件真值。删失运行只有在实际观察覆盖某个预算时才用于该预算的失败标签。点误差在有确认结果的条目上报告。收益区间以按原问题分组的独立校准集上最大归一化误差构造，名义覆盖为 80%。同时报告配对覆盖和整 LP 的联合覆盖。硬件为 V100，按族留出检验样本转移时的经验覆盖。

## 自适应选择与参数复用

```sh
python experiments/gems_vb/decision.py --probe /path/to/native-r2 \
  --coupled-probe /path/to/native-coupled --pilot /path/to/trace-scan \
  --coupled-pilot /path/to/trace-coupled --predictions forecast/decision_input.csv \
  --data model_data.csv --bundle forecast/portable.json --cpu /path/to/v1a-full/cpu.csv \
  --v1 /path/to/v1a-full --output adaptive
```

部署原型在已识别且指纹匹配的留出候选上实际执行便携随机森林、区间分流及原问题验收。输入仅取结构字段。CPU 可选策略比较原问题 HiGHS 的训练侧估计；GPU 侧优先执行下界为正的候选。区间跨零时，只有上行收益超过预计试探初始化成本才启动试探。每个 LP 最多一个试探，限 600 步和 0.35 秒求解器预算，实测另外含 CUDA 冷启动。试探完成并通过原问题验收时直接使用。需要重启完整求解时计入第二次启动。强制试探作为成本对照。可加 `--early-cpu-history` 在同一留出集实测基于训练冷启动时延的 CPU 前置门槛。

`prepare_reuse.py` 从 `native_s1.cpp` 生成数值更新探针，链接原 R2 库。`reuse.py --probe ... --v1 ... --output reuse` 运行三组八次更新，三个独立进程重复。对改变 RHS 或目标的 LP 保留同一已解析矩阵和 CUDA 上下文，检查候选算子和变量界完全相同，计入更新映射、重构导出、原问题恢复和验证。每次仍以当前数值数据重新建立设备侧求解状态。报告实际累计差值，以及假定未来热节省平稳时的回本估计。
