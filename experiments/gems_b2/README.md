# GEMS-B2 structural attribution

The experiment measures library CSR, one-thread-per-row CSR, and fixed-width kernels. Flat and block fixed-width kernels keep the same thread mapping, 32-bit indices and floating-point products. The block kernel additionally reconstructs a local base pointer. The large sweep spans 71 feasible dimension, block count and row-width combinations. Smaller controls keep total nonzeros constant when varying row lengths, permute equivalent LPs, and use degree-preserving swaps to remove block locality without changing row and column degrees.

The matched spread test keeps the input vector and the entire multiset of column-index/value pairs fixed. Adjacent rows in the same block redistribute entries, which changes their lengths and retains the column degrees. For coupling, the two-direction operator test includes library CSR, a matched custom CSR, the original two-piece CuPy route, a split custom control, empty coordination, Graph replay, direct target writes, and fusion. Table entries record CUDA events and host wall time.

## Run

Use the [second-round environment](../gems_stage2/requirements.txt) with CUDA 12.9. Run benchmark processes in sequence on the same GPU.

```bash
export CUDA_PATH=/usr/local/cuda-12.9
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python experiments/gems_b2/attribution.py --output b2
python experiments/gems_b2/audit_pairs.py b2 --output pair_audit.csv
python experiments/gems_b2/matched_spread.py --output b2-matched
python experiments/gems_b2/coordination.py --output coordination
```

To compare whole coupled LP solves, substitute `prepare_coupled.py` for `prepare_scan.py` on a fresh copy of cuPDLPx in the [R2 build recipe](../gems_r2/README.md). Build the native probe against the resulting library. Supply the previous GEMS-B1 LP artifacts, produced by `followup.py --section b1`. This runs the existing solver with each layout for the primary Ax and transpose products. All four modes use the same S1 certified initialization to control power-iteration noise.

```bash
python experiments/gems_b2/coupled_solves.py --probe /tmp/native-coupled \
  --stage2 followup --output coupled-full
```

Each timed operator group has five warmups and thirty measured samples. Graph results show time per product, including one Graph launch shared across the captured products. The row-permutation archive includes the optimum certificate for the same LP in all layouts. The degree-preserving rewired inputs are distinct matrices with verified matching degrees.
