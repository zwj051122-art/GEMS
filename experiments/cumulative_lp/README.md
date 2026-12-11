# Cumulative-constraint LP benchmark

Run the same MPS on HiGHS and cuPDLPx, then compare two formulations of a bounded production LP. The explicit formulation uses a lower-triangular prefix-sum matrix. The recurrence introduces cumulative production variables with one sparse equality per period.

## Run

Use Python 3.12 and a CUDA build of cuPDLPx v0.4.1. The original experiment used CUDA 12.9 and a V100, which requires the `sm_70` target. On another GPU, set the CMake architecture to match the device. [cuPDLPx build guide](https://mit-lu-lab.github.io/cuPDLPx/guides/command-line.html)

```bash
git clone --branch v0.4.1 --depth 1 https://github.com/MIT-Lu-Lab/cuPDLPx.git ../cuPDLPx
cmake -S ../cuPDLPx -B ../cuPDLPx/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build ../cuPDLPx/build --parallel

python -m pip install -r experiments/cumulative_lp/requirements.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0 \
  python experiments/cumulative_lp/benchmark.py \
  --cupdlpx ../cuPDLPx/build/cupdlpx --output /path/to/new-results
```

The run checks the analytical optimum of a two-period LP before running three seeds at each of 64, 256, and 512 periods. Use `--baseline-only --repeats 0` for the smallest check. The output directory must be new. It contains the generated MPS files, GPU solver summaries and solution vectors, `settings.json`, and `runs.csv`.

## Read the results

- `pipeline_s` measures from opening an already materialized MPS through recovery and validation. This includes process launch and solution-file I/O for the GPU CLI. `materialize_s` records the separate cost of preparing each MPS, and `solver_s` is each backend's own reported runtime.
- The first invocation for each solver and formulation has `repeat=0`. Subsequent CLI runs still start a fresh process and CUDA context.
- Both solvers run with presolve disabled. HiGHS uses one simplex thread. The solver tolerances are `1e-8`. The benchmark additionally checks the recovered solution against the original production bounds and cumulative rows, the explicit HiGHS objective, and a dual lower bound in the original formulation.
