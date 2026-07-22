# bm4d-cuda

GPU-accelerated BM4D volumetric denoising for Python — a single `.py` file, pip-installable, no CUDA Toolkit or host compiler required.

Drop-in replacement for the [`bm4d`](https://pypi.org/project/bm4d/) reference package's own call signature, matching its output to **0.9997 correlation** while cutting denoising time on a 100³ volume from **36.7–41.1 s (CPU) to 1.00 s (GPU, float32)**.

## Why

The reference `bm4d` package wraps a closed, non-commercially-licensed CPU binary. No pip-installable, GPU-accelerated BM4D package existed for Python — the only public GPU implementation ([`bm4d-gpu`](https://github.com/Logrus/BM4D-GPU)) requires a CMake/CUDA-Toolkit build and implements only the hard-thresholding stage with a substituted transform, so it doesn't reproduce the reference package's output even in principle.

`bm4d_cuda.py` implements the complete, two-stage (hard-thresholding + Wiener) BM4D pipeline, compiled at runtime through CuPy's `RawKernel`/NVRTC interface — install with `pip`, no source build, runs natively on Windows and Linux.

## Install

```bash
pip install cupy-cuda12x numpy pywavelets scipy
```

Swap `cupy-cuda12x` for the CuPy wheel matching your installed CUDA driver (`cupy-cuda11x`, etc.). Then drop `bm4d_cuda.py` into your project — no build step, no `nvcc`, no CMake.

**Requirements:** an NVIDIA CUDA-compatible GPU and driver. Compute capability ≥ 7.0 (Volta or newer) gets full-width shared-memory cooperation on the Wiener stage; Pascal and older still run correctly, just slower on that stage (see [Limitations](#limitations)).

## Usage

```python
from bm4d_cuda import bm4d
import numpy as np

noisy = np.load("volume.npy").astype(np.float32)   # shape (nz, ny, nx)
denoised = bm4d(noisy, sigma=0.08)
```

Accepts and returns either `np.ndarray` or `cp.ndarray` (pass `keep_on_gpu=True` to keep the result on-device and skip the host copy). Pass `verbose=True` to print which Wiener kernel path and shared-memory width your GPU selected.

## Performance

100³ volume, σ = 0.08, NVIDIA GTX 1080 Ti (Pascal):

| Path | Time | Speedup vs. CPU | PSNR vs. clean |
|---|---|---|---|
| CPU — `bm4d` reference | 36.7–41.1 s | 1× | 36.87 dB |
| GPU float32 | 1.00 s | 36.6× | 36.74 dB |
| GPU float64 | 2.56 s | 14.3× | 36.74 dB |

Direct comparison against the CPU reference's own output: 0.9997 correlation, 0.0033 mean absolute difference.

## API

```python
bm4d(
    image, sigma,
    bs_ht=4, step_ht=3, max_stack_ht=16, search_ht=7, tau_ht=2.9527, lambda_thr=3.0,
    bs_wiener=5, step_wiener=3, max_stack_wiener=32, search_wiener=7, tau_wiener=0.7689,
    keep_on_gpu=False, verbose=False,
)
```

Defaults match the reference package's `'np'` 3-D profile. `bs_*` is patch size, `step_*` is reference-grid stride, `max_stack_*` is the maximum group size, `search_*` is the search-window radius, `tau_*` is the block-matching distance threshold, `lambda_thr` is the hard-thresholding coefficient multiplier.

## How it works

- **Parallel block-matching search.** Each thread searches a disjoint shard of the search window and keeps a local bounded top-K list; one thread merges the shards in shared memory. Provably exact — verified against brute-force search and the serial algorithm across 90,000+ randomized trials.
- **Block-cooperative Wiener stage.** All threads in a block cooperate on the separable spatial transform, syncing once per pass regardless of group size, instead of once per group member.
- **Shared-memory-budget adaptive.** Search-thread count is chosen at runtime from the GPU's actual opt-in shared-memory ceiling, trading search parallelism (never denoising quality) on constrained hardware.

Full derivation and verification methodology in the accompanying paper (see [Citation](#citation)).

## Limitations

- Float64 on pre-Volta GPUs (compute capability < 7.0) falls back to a fully serial per-thread Wiener kernel — still correct, no shared-memory cooperation. Resolves automatically on Volta or newer, no code change needed.
- Verified against the reference package at a 100³ volume, σ = 0.08 (plus broader multi-trial validation across noise levels/structures — see paper). Not separately benchmarked at other volume sizes.

## Citation

```bibtex
@article{mahzad2026bm4dcuda,
  author  = {Mahzad, Matin},
  title   = {GPU-Accelerated BM4D Volumetric Denoising for Python: A Toolchain-Free, Pip-Installable CuPy Implementation},
  journal = {Manuscript submitted for publication},
  year    = {2026}
}
```

## Acknowledgments

Built on [CuPy](https://cupy.dev/). Separable in-place transform pattern adapted from [`bm4d-gpu`](https://github.com/Logrus/BM4D-GPU) (Tananaev, MIT license). Validated against the [`bm4d`](https://pypi.org/project/bm4d/) reference package (Makinen, Azzari, Foi).

## License

MIT
