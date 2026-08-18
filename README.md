# Transformer Optimizations

CUDA and PyTorch implementations of common transformer efficiency techniques, each validated against a reference implementation.

## Contents

| File | What it does |
|---|---|
| `stdattn.cu` | Standard scaled dot-product attention forward pass, one CUDA block per query row. Validated against a CPU reference. |
| `flashattn.cu` | Flash Attention forward pass — tiles K/V, keeps a running (online) softmax so the full N×N score matrix is never materialized. Validated against a CPU reference. |
| `gradientcheckpoint.cu` | Forward + backward pass (with SGD update) for a 3-layer ReLU MLP that recomputes early-layer activations during backprop instead of storing them, trading compute for memory. Validated against a CPU reference. |
| `matmul-tiling.ipynb` | Builds up a GPU matmul kernel in stages — naive → coalesced → shared-memory tiled → tiled with thread coarsening — and benchmarks each at N=16384. |
| `nanogpt-kv-cache.ipynb` | Adds KV-caching to Karpathy's nanoGPT and compares GPT-2 (124M) generation speed and memory with vs. without it. |

## Results

**Matmul tiling** (N = 16384, GPU-to-GPU comparisons):

| Kernel | Time (s) | TFLOP/s | Speedup vs. naive |
|---|---|---|---|
| Naive GPU | 90.831 | 0.097 | 1.00x |
| Coalesced | 32.476 | 0.271 | 2.80x |
| Tiled (shared memory) | 4.043 | 2.176 | 22.47x |
| Tiled + thread coarsening | 2.612 | 3.367 | 34.77x |

**KV-cache** (GPT-2 124M, 500 generated tokens):

| | Time (s) | Peak memory (MB) |
|---|---|---|
| No cache | 12.9251 | 823.46 |
| With cache | 4.6853 | 820.43 |

~2.76x faster generation, no added memory at this sequence length.

The attention kernels and gradient checkpointing are correctness-tested (PASS/FAIL against CPU references, tolerance 1e-3–1e-4) rather than benchmarked for speed/memory.

## Requirements

- CUDA toolkit (nvcc) for the `.cu` files
- Python + PyTorch + `transformers` for `nanogpt-kv-cache.ipynb`

## Running

```bash
nvcc stdattn.cu -o stdattn && ./stdattn
nvcc flashattn.cu -o flashattn && ./flashattn
nvcc gradientcheckpoint.cu -o gradcheck && ./gradcheck
```

Open the two `.ipynb` files in Jupyter/Colab/Kaggle to run the tiling and KV-cache benchmarks (each writes and compiles its own kernels in-notebook).
