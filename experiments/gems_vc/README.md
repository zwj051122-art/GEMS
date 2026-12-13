# GEMS-V1-C1 · NA1 权重与重启机制

[实验报告](../../GEMS-V1-C1%20NA1%20权重与重启实验报告.md) · [V1-B 反例与原生追踪构建](../gems_vb/README.md) · [精确复刻输入](results/original.mps)

V1-C1 对同一个随机场景 LP 的原表达与 NA1 表达施加独立的权重和重启策略。主实验保持原生 200 步终止检查。补充实验在相同 20 步设备窗口中独立改变两个主机检查间隔。原问题验收由恢复后的原始、对偶向量和独立 HiGHS 参考值完成。

## 编译

沿用 [R2 构建](../gems_r2/README.md) 的 cuPDLPx `v0.4.1`、`prepare_scan.py` 和 CUDA 12.9 工具链。从已加 R2 谱钩子的源码拷贝出 V1-B 追踪源码，使用 `instrument.py` 生成 `native_vb.cpp`。保留该构建为 `trace-scan` 作为原生对照。在另一个未加入 `weight_control.py` 的追踪源码拷贝上按顺序运行以下命令。`C1_SOURCE` 为该拷贝的路径，`C1_BUILD` 指向新构建目录，`VB_NATIVE` 为生成的探针源码，`C1_PROBE` 为目标探针路径。

```bash
export CUDA_PATH=/usr/local/cuda-12.9
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiments/gems_vb/instrument_dense.py "$C1_SOURCE"
python experiments/gems_vc/instrument_c1.py "$C1_SOURCE"
cmake -S "$C1_SOURCE" -B "$C1_BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$CUDA_PATH/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCUPDLPX_BUILD_STATIC_LIB=OFF
cmake --build "$C1_BUILD" --parallel 8
g++ -O2 -std=c++17 -I"$C1_SOURCE/include" -I"$CUDA_PATH/include" \
  "$VB_NATIVE" -L"$C1_BUILD" -L"$CUDA_PATH/lib64" \
  -Wl,-rpath,"$(realpath "$C1_BUILD")" -Wl,-rpath,"$CUDA_PATH/lib64" \
  -lcupdlpx -lcudart -o "$C1_PROBE"
```

复现实验使用 Python 3.12、NumPy 2.4.6、SciPy 1.17.1、HiGHS 1.16.1 及 `zstd`。图表另使用 Matplotlib。可选 `--smoke` 只运行两种表达的原生与共同指标重启，`--keep-raw` 保存未压缩设备轨迹。

```bash
python experiments/gems_vc/run_c1.py --probe "$C1_PROBE" --control "$VB_TRACE_PROBE" \
  --original experiments/gems_vc/results/original.mps --output c1-run
python experiments/gems_vc/run_cadence.py --probe "$C1_PROBE" --main c1-run --output c1-cadence
python experiments/gems_vc/analyze_c1.py c1-run
```

补充实验可传 `--reference` 指向 V1-B 的 `mechanism/scenario-d32-s5-seed7933` 目录，20/20 配置会与既有轨迹对齐。执行主实验时保留预设 200 步窗口。归档的主实验构建在新增独立检查间隔前编译，补充实验使用加入该开关的构建。

## 证据格式

- [`summary.csv`](results/summary.csv) 与 [`cadence_summary.csv`](results/cadence_summary.csv) 按配置记录首次达标、持续达标、原生退出、离开阈值次数和原始 LP 数值审计。空的 `first` 或 `stable` 表示运行期间没有观测到相应事件。表中 `terminal_status=6` 表示迭代上限。
- [`feedback.csv`](results/feedback.csv)、[`restarts.csv`](results/restarts.csv) 与 [`audits.csv`](results/audits.csv) 分别记录反馈量与重启后的原问题指标、重启事件和采集审计。[`geometry.json`](results/geometry.json) 给出消元前后投影、度量与解映射误差。
- 每个配置的 `iterates.csv.gz` 每步一行，包含候选相对残差、原问题质量指标、权重、两侧有效步长及检查点标记。`native_check` 标识设备生成的原生残差检查点。节奏实验中只有对应间隔整除的步会实际评估终止或重启。
- `dense.bin.zst` 解压后以设备窗口为单位顺序写入 FP64 缩放近端 $x$、$y$ 与原始盒约束对偶松弛量。各组内部按步优先，列数和行数从 `trace.bin` 头部读取。`trace.bin` 由 V1-B `load_checkpoints` 解码，含缩放因子、初始值和检查点。`restart_states.bin` 每条先写小端 int32 迭代号，再顺序写 FP64 旧锚点 $(x,y)$、重启前当前状态 $(x,y)$、重启后当前状态 $(x,y)$。
- `checks.csv` 包含每个可观测检查点的触发原因、固定点误差与阈值参考、反馈距离、候选和实际权重及有效性分支。`no-trace.stdout` 和 `no-trace.stderr` 保留主实验三次热 API 计时原件。`environment.txt` 记录工具链和输入指纹。

工作区的 `gems-v1c-c1-evidence.tar.gz` 包含全部原始文件。归档内对字节相同的文件使用硬链接，解包后保留各配置的逻辑文件名。SHA-256 在 [`evidence.sha256`](results/evidence.sha256)。
