# GEMS Research Repository

GEMS 研究可识别的 LP 数学结构、等价重构和 GPU 执行方式。按稳定规则编号查找数学条件、实现入口和实验依据。实验脚本把逐次数据写入 `--output` 指定的目录，以下列出复现时应保留的数据文件。比较性能前核对输入模型、求解器配置、原问题验收条件、计时边界与 GPU 型号。

- [规则手册 v0.1](rulebook/README.md)
- [机器可读规则 v0.2](rulebook/gems-v0.2.json)
- [GEMS-IV 复现总入口](experiments/gems_iv/README.md)

## GEMS-SC1 · 谱范数证书

对实际进入 PC 缩放的矩阵 $M$，当每个非空行列的缩放分母至少为相应绝对系数和的平方根，缩放算子的谱范数至多为 1。无有效钳制且符号二分图平衡时可证明等号。运行时据此跳过初始幂迭代，证书条件失效时采用求解器原初始化。检测针对求解器实际处理的矩阵，包含 presolve 和缩放变化。

SC1 在库存递推、GAP、一般符号稀疏矩阵与负对照上通过 156 次原问题验收。证书给出的数学结论由缩放条件决定，性能收益随原幂迭代成本变化。复现保留 `certificates.csv`、`solves.csv` 以及缩放前和谱估计输入的 CSR 捕获。 [S1 构建与证明说明](experiments/gems_s1/README.md) · [单模型证书入口](experiments/gems_iii/certify.py) · [跨问题复现](experiments/gems_iii/README.md#sc1)

## GEMS-R1/R2 · 递推重构与隐式 Scan

R1 以 $z_t-z_{t-1}=x_t$ 及 $z_0=0$ 替代显式累计约束，把累计上下界放到 $z$ 上。变换保持原目标和可行解投影，可减少非零元并改变求解迭代。R2 保留显式单位前缀的模型语义，在主循环中使用正向和反向 Scan 实现 $Ax$ 与 $A^\top x$，并核对实际缩放后的两个方向。该实现仍在读取和预处理阶段保留显式 CSR，评估时须分别看 MPS 读入、算子和完整求解。

证据来自有界生产库存 LP，使用 HiGHS 参考和恢复后的原问题约束检查。R1 保留 `runs.csv` 与 `settings.json`，R2 保留 `operators.csv`、`solves.csv` 和输入模型哈希。 [R1 数学表达与基线](experiments/cumulative_lp/README.md) · [R2 算子与组合对照](experiments/gems_r2/README.md)

## GEMS-B1/B2/B3 · 块结构与耦合拓扑

给定块划分，跨两个或以上列块的约束行形成耦合项。把局部行和耦合行记作 $L$ 与 $C$，则 $Ax=[Lx;Cx]$，转置乘为 $L^\top y_L+C^\top y_C$。B1 比较分块和整体乘法，B2 控制线程映射与非零宽度，并通过置换及重连检查局部性，B3 按同一耦合非零元比例比较连接拓扑。算子正确性由正向和转置参考乘法复核，布局性能以目标硬件的完整求解为准。

V100 上约 5% 耦合时，集中式融合变慢，分散式融合加快。GEMS-III 中两类策略均在四个可排名留出实例命中三个最佳布局，两个分散式样本的 24 次时限运行全部保留。IV 扩展种子、块数量与块宽，按右删失分析时限。复现保留 `structures.csv`、`operators.csv`、`solves.csv` 和 `holdout.csv`，以及运行上限和终止状态。 [B1 诊断与布局基线](experiments/gems_stage2/README.md) · [B2 归因](experiments/gems_b2/README.md) · [B3 识别与留出](experiments/gems_iii/README.md#b3) · [B3 扩展与删失](experiments/gems_iv/B3.md)

## GEMS-R3 · 自动重构组合

识别精确的单位前缀或递推表达，验证目标、上下界与原解恢复后，选择数学表达、乘法后端和初始化。历史校准在 V100 上优先选择递推 CSR 与 SC1 符号证书。识别失败或原模型验收失败时，使用原始 CSR 和幂迭代。4096 期的复测中，自动冷端到端从 58.40 s 降至 6.77 s，约 6.32 s 用于显式模型的读入与识别。热测复用已读入的模型和 CUDA 上下文，单列报告。

适用证据来自按完整配置名称记录的库存模型和回退对照，包括置换负样本、GAP 与时限注入。复现保留 `portfolio.csv`、`decisions.csv`、`fallback_test.json` 和参考模型。 [R3 自动入口](experiments/gems_iii/r3.py) · [R3 复现命令](experiments/gems_iii/README.md#r3) · [IV 结构鲁棒性](experiments/gems_iv/robustness.py)

## GEMS-IV · 通用结构感知优化

- **IV-A 统一规则与冲突处理。** 检查实际矩阵支撑，记录规则前置条件，比较块分解和递推重构的两种顺序。单列顺序兼容性、原解恢复以及置换、扰动和结构缺项对识别的影响。 [规则实现](experiments/gems_iv/rules.py) · [Rulebook v0.2](rulebook/gems-v0.2.json)
- **IV-B 跨问题泛化。** 用多商品网络流检验符号关联和冗余守恒消除（`GEMS-NET1`），用随机场景 LP 检验复制决策合并（`GEMS-NA1`），并在新库存实例上复核累计重构。保留 `ivb_cpu_audit.csv`、`ivb_controls.csv`、每次候选求解的模型尺寸和原解验收。 [数学说明与证据](experiments/gems_iv/IV-B.md) · [基准生成](experiments/gems_iv/benchmarks.py)
- **IV-C 性能预测。** 从原问题结构、硬件和候选方案预测时间、显存与达到目标精度的可能性。按实例分组划分训练和留出，保留删失、显存可观测性和实际误差指标。
- **IV-D 受保护的自动决策。** 先生成可证明等价的候选，再以预测与实测比较执行路径。用原始 LP 验证选中解并记录回退。跨 GPU 复测分别记录设备、版本、实测与候选选择。 [运行与证据说明](experiments/gems_iv/README.md)

## GEMS-V1-A · 重构成本与收益

将规则分析、构造和导出与原生初始化、主迭代和原空间验收分开计量。通过匹配原表达和候选的冷调用、单独测量热复用，并用留出种子检查什么时候值得付出重构成本。 [实验与成本模型](experiments/gems_v/README.md)

## GEMS-V1-B · 收敛感知的重构成本预测

采集实际求解矩阵的谱结构、原空间收敛轨迹和重启权重。用按问题分组的实验比较收益区间、预算内达标概率和阶段成本模型，并实测 CPU/GPU 分流、限额试探与目标和 RHS 更新下的摊销。 [方法与复现](experiments/gems_vb/README.md)

## GEMS-V1-C1 · 算法动力学感知的结构重构

在 NA1 场景副本消元反例上，独立控制原始权重、重启策略与原生终止检查。逐步核对原问题质量、重启前后状态和反馈量，区分首次达标、观测期持续达标和原生停止。配套几何审计验证复制映射、原始–对偶恢复和预条件度量变化。 [实验报告](GEMS-V1-C1%20NA1%20权重与重启实验报告.md) · [方法与复现](experiments/gems_vc/README.md)
