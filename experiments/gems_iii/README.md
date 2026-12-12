# GEMS-III structure generalization and rule validation

Run SC1, B3 and R3 in that order. The experiment uses Python 3.12, the pinned [stage-two packages](../gems_stage2/requirements.txt), CUDA 12.9, and a single Tesla V100 PCIe 32 GiB. The same HiGHS and cuPDLPx versions and the original-model primal/dual checks are retained. Run trials serially on the target GPU.

## SC1

Build cuPDLPx with the [S1 instrumentation](../gems_s1/README.md), then compile the current `native_s1.cpp` against that build. The probe accepts the experimental environment overrides `GEMS_SC1_GEO`, `GEMS_SC1_RUIZ`, `GEMS_SC1_ALPHA`, and `GEMS_SC1_ZERO_TOL`. Unset variables keep the upstream values.

```bash
export CUDA_PATH=/usr/local/cuda-12.9
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
python experiments/gems_iii/sc1.py --probe /path/to/native-sc1 \
  --stage2 /path/to/stage2 --s1 /path/to/s1 --output sc1
python experiments/gems_iii/certify.py --probe /path/to/native-sc1 \
  --model sc1/gap/original.mps --output sc1-one-model
```

SC1 records the actual solver normalization, spectral norm, runtime strategy, initializer work, original-model residuals and the dual certificate gap. `sc1.py` holds the conservative spectral certificate implementation and `certify.py` exposes the single-LP interface. The test suite includes a small-value clamp fixture that does not pass its entries through the HiGHS small-value parser.

## B3

Use the [coupled B2 build](../gems_b2/README.md). Five topologies have the same local matrix, column-block partition, total number of coupling entries, coefficient multiset and matrix dimensions at a fixed seed and ratio. The independent detector compares actual nonzero column block IDs in each row. A fresh seed and an unseen coupling ratio are held out from policy calibration. The block-size sweep uses a fixed total dimension.

```bash
python experiments/gems_iii/b3.py --probe /path/to/native-coupled --output b3
python experiments/gems_iii/b3_decision.py --data b3 --output b3-validation
python experiments/gems_iii/b3_decision.py --input /path/to/input.mps --blocks 64 \
  --output b3-one-model
```

The policy is calibrated for the specified V100 and 64×128 geometry. The holdout report compares the observed fastest layout, the topology policy and the ratio-only policy, keeping runs that fail verification out of the performance fit. The independent structure check audits the generated matrices, including the operator-only cases. To request a candidate from the single-model command, add `--calibration b3-validation/calibration.json --hardware 'Tesla V100 PCIe 32 GiB'` for that measured configuration.

## R3

Use the [R2 Scan build](../gems_r2/README.md). Rule defaults load from [the versioned registry](../../rulebook/gems-v0.1.json).

```bash
python experiments/gems_iii/r3.py --probe /path/to/native-r2 \
  --s1 /path/to/s1 --output r3
python experiments/gems_iii/r3.py --probe /path/to/native-r2 \
  --input /path/to/input.mps --output selected
```

The selector recognizes the exact ordered prefix or recurrence matrix and preserves the original objective, bounds and dual map. For an unrecognized bounded LP it solves the original MPS using CSR and the upstream spectral estimator. Every selected result is rechecked in the original representation. The suite includes a rejected structural form and a deliberately limited selected attempt to test fallback. The automatic cold timing includes reading and recognizing the source and materializing a transformed MPS. Portfolio timings separately measure the prepared model on each backend. The 4096-period baseline and alternatives each include one cold measurement and three warm measurements after a warmup in addition to the earlier R2 evidence.

The Scan kernels replace the main solver products for the ordered explicit prefix formulation. This experimental integration still reads and preprocesses the explicit matrix.
