# GEMS-R2 matrix-free products for the cumulative LP

The guarded Scan path replaces the products required by the primary cuPDLPx iterations. Recognition checks the actual unscaled CSR for a complete unit lower triangle. The solver's accumulated row and column scaling factors are applied to the input and output, with order reversed for the transpose. Device scratch is allocated once per solve and reused inside CUDA Graphs. The original CSR remains available for parser, scaler and checks outside the replaced product path.

| Candidate | Mathematical form | Product backend | Initial step |
| --- | --- | --- | --- |
| A | Explicit | CSR | Power iteration |
| B | Recurrence | CSR | Power iteration |
| C | Explicit | Scan | Power iteration |
| D | Recurrence | CSR | S1 PC sign certificate |
| E | Explicit | Scan | S1 PC sign certificate |

The native verification mode compares Scans with cuSPARSE on the actual scaled matrix, using both directions; those calls are kept separate from solve timings. Each full solve recovers and checks the original primal and dual quantities against the HiGHS reference.

## Build and run

Use the [second-round Python requirements](../gems_stage2/requirements.txt) and CUDA 12.9. The MPS inputs are the `main`, `medium`, and `large` folders produced by [GEMS-S1](../gems_s1/README.md).

```bash
export CUDA_PATH=/usr/local/cuda-12.9
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
git clone --branch v0.4.1 https://github.com/MIT-Lu-Lab/cuPDLPx.git ../cupdlpx-r2
python experiments/gems_r2/prepare_scan.py ../cupdlpx-r2
cmake -S ../cupdlpx-r2 -B ../cupdlpx-r2/build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$CUDA_PATH/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCUPDLPX_BUILD_STATIC_LIB=OFF
cmake --build ../cupdlpx-r2/build --parallel
g++ -O2 -std=c++17 -I../cupdlpx-r2/include -I"$CUDA_PATH/include" \
  experiments/gems_s1/native_s1.cpp -L../cupdlpx-r2/build -L"$CUDA_PATH/lib64" \
  -Wl,-rpath,"$(realpath ../cupdlpx-r2/build)" -Wl,-rpath,"$CUDA_PATH/lib64" \
  -lcupdlpx -lcudart -o /tmp/native-r2

python experiments/gems_r2/run_r2.py --probe /tmp/native-r2 --s1 /path/to/s1 --output r2-main
python experiments/gems_r2/run_r2.py --probe /tmp/native-r2 --s1 /path/to/s1 --output r2-extension \
  --periods 1024 2048 4096 --cold 1 --warm 1 --warmups 0 --limit 90
```

Cold samples initialize a new CUDA context and parse MPS. API samples reuse the loaded problem and initialized context. The upper sizes use a single API sample without another solve as a warmup. See the individual CSV and per-input SHA-256 manifest for run boundaries. [CUB DeviceScan](https://nvidia.github.io/cccl/unstable/cub/api/structcub_1_1DeviceScan.html)
