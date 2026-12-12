# GEMS GPU structure experiments

These experiments use the same cuPDLPx v0.4.1 solver in the CLI and C API. They measure cold CLI execution and persistent C API execution, sweep three GPU block layouts, and test prefix scans and assignment-simplex projection. The full block-LP comparison swaps the solver's main matrix-vector operations while keeping the solver algorithm and its other operations fixed.

## Environment

Use Python 3.12 and install the pinned packages. The experimental build used CUDA 12.9 and targeted a Tesla V100 with compute capability 7.0. Set the CUDA path and architecture for the machine in use.

```bash
python -m pip install -r experiments/gems_stage2/requirements.txt
export CUDA_PATH=/usr/local/cuda-12.9
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
git clone --branch v0.4.1 https://github.com/MIT-Lu-Lab/cuPDLPx.git ../cuPDLPx
cmake -S ../cuPDLPx -B ../cuPDLPx/build -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$CUDA_PATH/bin/nvcc"
cmake --build ../cuPDLPx/build --parallel
g++ -O2 -std=c++17 -I../cuPDLPx/include -I"$CUDA_PATH/include" \
  experiments/gems_stage2/native_probe.cpp -L../cuPDLPx/build -L"$CUDA_PATH/lib64" \
  -Wl,-rpath,"$(realpath ../cuPDLPx/build)" -Wl,-rpath,"$CUDA_PATH/lib64" \
  -lcupdlpx -lcudart -o /tmp/gems-native-probe
```

## Diagnostic and block sweeps

```bash
python experiments/gems_stage2/diagnose.py --cupdlpx ../cuPDLPx/build/cupdlpx \
  --probe /tmp/gems-native-probe --output diagnosis
python experiments/gems_stage2/block_structure.py --output b1
nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  -o diagnosis-trace /tmp/gems-native-probe diagnosis/t512/explicit.mps 0 1 0
nsys profile --trace=cuda --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi \
  -o block-trace python experiments/gems_stage2/block_structure.py --profile batched_block
nsys export --type sqlite diagnosis-trace.nsys-rep
python experiments/gems_stage2/trace_metrics.py diagnosis-trace.sqlite --output trace_metrics.csv
```

The diagnostic uses five warmups and thirty measurements for each mode. Its warm C API mode caches the CUDA context and parsed host model. Each solver call still prepares its own device state. The cold CLI preserves its native overlap between GPU initialization and MPS reading. Nsight activity records device copy time and kernel time in separate profiled runs. GPU event timing for the block sweep includes any launch gaps observed by the CUDA stream.

For the synchronized phase probe, run `prepare_phase_probe.py` on a second clean copy of cuPDLPx v0.4.1, then build and link the native probe against that copy. Run `GEMS_PHASES=1 /tmp/gems-phase-probe diagnosis/t512/recurrence.mps 5 10 0`. The probe writes phase names and wall times to stderr. This build synchronizes at phase boundaries, so use the unmodified build for end-to-end and warm latency measurements.

## Full LP, prefix scan and GAP

Apply the operator instrumentation to a fresh checkout of the pinned source. Use the original binary for diagnostics and the instrumented binary only for the full block-layout comparison.

```bash
git clone --branch v0.4.1 https://github.com/MIT-Lu-Lab/cuPDLPx.git ../cuPDLPx-layout
python experiments/gems_stage2/prepare_layout_probe.py ../cuPDLPx-layout
cmake -S ../cuPDLPx-layout -B ../cuPDLPx-layout/build -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$CUDA_PATH/bin/nvcc"
cmake --build ../cuPDLPx-layout/build --parallel
curl -fL -o gapa.txt https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/gapa.txt
python experiments/gems_stage2/followup.py --cupdlpx ../cuPDLPx/build/cupdlpx \
  --layout-cli ../cuPDLPx-layout/build/cupdlpx --gap gapa.txt --output followup
python experiments/gems_stage2/check_gap_structure.py followup --output gap_structure.csv
```

The coupled sweep measures a full CSR product and a split product comprising a local GPU batch and a capacity-style coordination SpMV. The hybrid variant copies the decision vector to the CPU and the coordination result back to the GPU. The capped, signed full LP solve continues to use the coupled matrix with both halves of its constraints. GAP measures simplex projection as a GPU operation and solves the complete LP with the existing backends. Capacity feasibility is checked separately after a projection. [OR-Library GAP data description](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/gapinfo.html)
