# ZenCompute

**Hardware × Model Co-Design** — *models shaped by the silicon, kernels shaped by the model.*

ZenCompute is an open research collective focused on low-bit tensor-core algorithms, native GPU kernels, and end-to-end inference systems for modern LLMs and interactive world models (with primary silicon focus on NVIDIA Blackwell — SM120 / SM121 / SM100).

<p align="center">
  <img src="https://raw.githubusercontent.com/ZenCompute/ZenQwen-4/main/assets/benchmark_rtx5090.png" alt="ZenQwen-4 RTX 5090 Benchmark Summary" width="100%" />
</p>

---

## Research & Systems Stack

### End-to-End Inference Accelerators

| Repository | Focus | Headline Result (Single RTX 5090, 32 GB) |
| --- | --- | --- |
| [**ZenQwen-4**](https://github.com/ZenCompute/ZenQwen-4) | One-command SGLang accelerator uniting ZenQSA + ZenMoE (zero edits to SGLang, zero extra VRAM) | **`1.34×–1.44×` TTFT** (`1,196.8 ms` at 32K, `-1.76 s` at 128K), **`194.6 tok/s` `bs=1` decode**, **13/13 NIAH**, **94.31% full GSM8K** |

### Production SM120 CUDA Kernels & Upstream Contributions

| Repository | Target | Headline Result | Upstream PR |
| --- | --- | --- | --- |
| [**ZenMoE**](https://github.com/ZenCompute/ZenMoE) | Unified SM120 NVFP4 SwiGLU MoE (exact-W4A16 decode + fused `m16n8k64` 1L/2L prefill, zero weight duplication) | **`4.60×` vs Marlin** & **`1.52×` vs CUTLASS** 32K MoE (`769 TFLOPS` end-to-end); **`+10–11%` decode vs CUTLASS** (`16.1 µs` DRAM-cold at `T=1`) | [sgl-project/sglang#56196](https://github.com/sgl-project/sglang/pull/56196) |
| [**ZenQSA**](https://github.com/ZenCompute/ZenQSA) | In-place NVFP4-pool QSA sparse prefill (`m16n8k64` 2-limb QK + Exact-V / FP8-f16acc PV + CUDA tile-union) | **`3.44×–3.90×` QSA prefill speedup** in SGLang, **−11% to −12.4% TTFT**, **100% NIAH (32K–128K)** | [sgl-project/sglang#55960](https://github.com/sgl-project/sglang/pull/55960) |

### Core Low-Bit Algorithms & Papers

| Repository | Method | Key Idea |
| --- | --- | --- |
| [**ZenMargin**](https://github.com/ZenCompute/ZenMargin) | Two-limb residual NVFP4 attention & quantization (`947 TFLOPS` on RTX 5090, 44% smaller KV cache) | Decomposes activations/queries into two block-scaled NVFP4 limbs for **10× lower quantization error** under heavy-tail outliers without FP16 fallback |
| [**ZenAttention**](https://github.com/ZenCompute/ZenAttention) | 4-bit (NVFP4) attention directly on quantized KV caches for streaming video diffusion (`1.45×` SageAttention2++, `3.4×` FA2) | Rounded-P softmax denominator normalization + full-rate SM120 FP8-f16acc PV co-design |

---

## Philosophy

1. **Zero redundant memory copies**: Compute directly on compressed canonical formats (`fp4_e4m3_block16` KV pools, canonical ModelOpt/CUTLASS NVFP4 expert weights) so 35B+ models and 140K context fit comfortably on single-GPU workstations.
2. **Real silicon, end-to-end verification**: Every kernel is measured both at the isolated hardware roofline and inside production serving engines (TTFT, `bs=1` decode, CUDA graphs, GPU profiler traces, long-context NIAH, and full GSM8K / RULER / LongBench parity).
3. **Open and upstream-first**: Standalone, self-contained CUDA repositories paired with clean upstream pull requests.
