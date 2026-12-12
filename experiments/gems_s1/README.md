# GEMS-S1 spectral structure recognition

This experiment measures the initial PDHG step in cuPDLPx v0.4.1 on the two production-inventory LP formulations. It captures the CSR after loading, immediately before Pock–Chambolle (PC) scaling, and at the estimator input. Matrix captures and offline eigensolves run outside performance samples.

| Mode | Initialization |
| --- | --- |
| A | Upstream power iteration |
| B | CPU numerical reference from the captured estimator-input matrix |
| C | The PC spectral-norm upper bound of one, with a runtime guard |
| D | The PC exact-norm certificate from a signed bipartite graph, with the upstream estimator as fallback |

The PC guard requires enabled PC, alpha equal to one, and finite positive sums for rows and columns containing entries. Clamping a positive sum to a unit scaling denominator can only decrease the norm bound. Mode D also requires no active clamps and verifies that row and column signs can switch all nonzero coefficients to one sign. That last check is sufficient for equality. Earlier positive diagonal scaling preserves the signs. The density and number of nonzeros are independent of the top spectral gap.

The isolated profile disables presolve and active-set step boosts. The default profile restores both and retains the same solve tolerances. Cold measurements start a new native process, initialize CUDA and parse MPS. Warm measurements reuse the process, CUDA context and parsed host model. Larger cases with no solver warmup still include first-call library setup in the API time. Device state is established on each solve.

## Build and run

Use the dependency versions from [the second experiment](../gems_stage2/requirements.txt), Python 3.12 and CUDA 12.9. The cuPDLPx commit for this release is `6d8a27f8905775502e6d5f540d2ff86d1def6aa6`.

```bash
git clone --branch v0.4.1 https://github.com/MIT-Lu-Lab/cuPDLPx.git ../cupdlpx-s1
python experiments/gems_s1/prepare_solver.py ../cupdlpx-s1
export CUDA_PATH=/usr/local/cuda-12.9
cmake -S ../cupdlpx-s1 -B ../cupdlpx-s1/build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$CUDA_PATH/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DCUPDLPX_BUILD_STATIC_LIB=OFF
cmake --build ../cupdlpx-s1/build --parallel
g++ -O2 -std=c++17 -I../cupdlpx-s1/include -I"$CUDA_PATH/include" \
  experiments/gems_s1/native_s1.cpp -L../cupdlpx-s1/build -L"$CUDA_PATH/lib64" \
  -Wl,-rpath,"$(realpath ../cupdlpx-s1/build)" -Wl,-rpath,"$CUDA_PATH/lib64" \
  -lcupdlpx -lcudart -o /tmp/gems-native-s1

export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python experiments/gems_s1/run_s1.py --probe /tmp/gems-native-s1 --output main
python experiments/gems_s1/run_s1.py --probe /tmp/gems-native-s1 --output medium \
  --periods 128 1024 --profiles isolated --cold 2 --warm 3 --warmups 1
python experiments/gems_s1/run_s1.py --probe /tmp/gems-native-s1 --output large \
  --periods 2048 4096 --profiles isolated --cold 1 --warm 1 --warmups 0 --limit 25
python experiments/gems_s1/summarize.py main medium large --output summary
python experiments/gems_s1/retry_large.py --probe /tmp/gems-native-s1 \
  --existing large --output long-limit --limit 90
```

`check_spectrum.py` independently reconstructs PC scaling from the captured before-PC CSR and checks it against the estimator input. It computes the two leading singular values from the row Gram matrix by a symmetric tridiagonal solver or by a matrix-free Lanczos calculation. The CSV includes the eigensolver residual and offline CPU time. The native logs retain full-precision primal and dual solutions, reduced costs, and solver telemetry. Mode B is an attribution control and excludes the offline eigensolve from runtime comparisons. [cuPDLPx step size](https://mit-lu-lab.github.io/cuPDLPx/algorithm/step-size.html) · [cuPDLPx preconditioning](https://mit-lu-lab.github.io/cuPDLPx/algorithm/preconditioning.html)
