# GEMS-IV 跨 GPU 验证

用同一套 OpenCL C FP64 源码、128 线程工作组和相同的矩阵与向量，在 Tesla V100 和 Intel Arc B390 上运行。B3 直接使用 GEMS-III 的 5% 耦合组五份 MPS。程序以读回矩阵的 SHA-256、核函数文本 SHA-256 和测试参数匹配两次测量。

| 实验 | 两设备共同的实现和参考 |
| --- | --- |
| B3 | 比较整 CSR、两段 CSR 加归并、融合 local/coupling 两方向，全部输出以 CPU CSR 乘法核验。 |
| R3 | 比较 512 和 4096 期的带行列缩放显式前缀 CSR，用逐行和每行一工作组两种基线。隐式前缀和后缀 Scan 以 workgroup tile、tile 总和扫描、加进位三个阶段并行执行。以 CPU 前缀/后缀和及同矩阵 CSR 乘法核验。 |
| SC1 | 在设备上计算两方向的 PC 缩放，读回实际矩阵后审计缩放、符号、钳制和范数，并执行两方向乘法。另在设备上完成同样的 32 步固定幂迭代，测量证书可以省去的初始化工作。CPU 的审计及完整奇异值验证单独记录。 |

跨架构结论限定于这组共享 OpenCL 算子、PC 证书和初始化工作量。完整 cuPDLPx 端到端数据来自 V100。OpenCL CSR 使用同源参考实现，设备驱动、设备内存系统和宿主系统共同影响计时结果。

```bash
python -u experiments/gems_iv/cross_gpu.py \
  --b3-dir /path/to/gems-iii/b3 --output cross-v100 --device V100
python -u experiments/gems_iv/cross_gpu.py \
  --b3-dir /path/to/gems-iii/b3 --output cross-intel --device B390
python experiments/gems_iv/cross_gpu_compare.py \
  --first cross-v100 --second cross-intel --output cross-comparison
```

两端使用 PyOpenCL 2026.1.5。每种配置先预热三次，再记录十一份样本。GPU 事件时间覆盖第一个核函数开始至最后一个核函数结束，也单独记录各核函数活跃时间之和。主机时间覆盖提交及等待。矩阵上传、参考解计算和逐次读回核验放在计时区间以外。`samples.csv` 和 `summary.csv` 保存时延及误差，`verification.json` 保存矩阵指纹和谱证书核验，`comparison.csv` 和 `comparison.json` 保存匹配对照和各卡的相对收益。

## 匹配结果

58 个设置的两端输入指纹和核函数源码一致，每台设备各记录 638 个计时样本。两端与 CPU 参考积的最大绝对误差均为 2.98×10⁻¹³。

| 设备 | 4096 期正乘，每行一工作组 CSR → Scan | 4096 期转置乘，每行一工作组 CSR → Scan |
| --- | ---: | ---: |
| Tesla V100 PCIe 32 GiB | 137.216 → 93.184 µs（1.47 倍） | 137.216 → 98.304 µs（1.40 倍） |
| Intel Arc B390 | 633.854 → 64.166 µs（9.88 倍） | 629.062 → 74.895 µs（8.40 倍） |

512 期时两台卡均由每行一工作组的 CSR 获得更短的事件时间。4096 期的 Scan 优势跨设备出现，收益幅度随实际 CSR 基线与核函数间开销变化。

在 B3 同耦合预算下，整体逐行 CSR 的集中式正乘在 V100/B390 上分别耗时 23.520/49.583 µs，分散式为 8.192/11.666 µs。两端都出现集中式长行开销。集中和分散实例的融合正乘均接近各自的整 CSR。同源参考内核的融合结果反映其线程映射，完整 CUDA 求解器里的布局收益应按相应求解记录判断。

四个 SC1 夹具的证书和范数在两台卡上吻合。递推、符号平衡、符号冲突、钳制样本的范数分别为 1、1、0.707106781、1。冲突和钳制样本授予上界证书。两端 32 步后递推范数估计都为 0.9955224，相应增量 GPU 事件时间为 3.063 ms 和 2.205 ms。由经过验证的缩放条件给出初始化上界后，可省去这一额外的幂迭代工作。
