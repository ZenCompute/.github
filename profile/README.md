<p align="center">
  <img src="https://raw.githubusercontent.com/ZenCompute/.github/main/profile/assets/banner.png" alt="ZenCompute — models shaped by the silicon, kernels shaped by the model." width="100%" />
</p>

<p align="center">
  Open research on <b>4-bit attention, MoE and serving kernels</b> for NVIDIA Blackwell.<br />
  Every idea ships as a paper, a CUDA kernel, and a pull request into <a href="https://github.com/sgl-project/sglang">SGLang</a>.
</p>

<p align="center">
  <a href="https://x.com/noahatwhere">𝕏 @noahatwhere</a> &nbsp;·&nbsp; <a href="https://x.com/staylucid9">𝕏 @staylucid9</a>
</p>

<br />

### Systems

One command, a real model, measured end to end.

<a href="https://github.com/ZenCompute/ZenQwen-4"><img src="https://raw.githubusercontent.com/ZenCompute/.github/main/profile/assets/zenqwen-4.png" alt="ZenQwen-4 — one-command acceleration for Qwen4-35B-A3B-NVFP4 on SGLang, RTX 5090: 1.34–1.44× faster TTFT, 194.6 tok/s bs=1 decode, 100% needle-in-a-haystack 32K–128K. Built from ZenQSA and ZenMoE." width="100%" /></a>

### Kernels in SGLang

Production SM120 kernels, each with an upstream pull request.

<p>
  <a href="https://github.com/ZenCompute/ZenQSA"><img src="https://raw.githubusercontent.com/ZenCompute/.github/main/profile/assets/zenqsa.png" alt="ZenQSA — sparse prefill that reads SGLang's FP4 KV pool in place: 3.44–3.90× QSA prefill, 100% NIAH 32K–128K. sglang#55960." width="49%" /></a>
  <a href="https://github.com/ZenCompute/ZenMoE"><img src="https://raw.githubusercontent.com/ZenCompute/.github/main/profile/assets/zenmoe.png" alt="ZenMoE — NVFP4 SwiGLU MoE kernels: 4.60× 32K MoE prefill vs Marlin, +10–11% bs=1 decode vs CUTLASS. sglang#56196." width="49%" /></a>
</p>

### Research

Low-bit algorithms where the ideas start.

<p>
  <a href="https://github.com/ZenCompute/ZenMargin"><img src="https://raw.githubusercontent.com/ZenCompute/.github/main/profile/assets/zenmargin.png" alt="ZenMargin — two-limb NVFP4 attention and KV cache: 947 TFLOPS on RTX 5090, 44% smaller KV cache, BF16 accuracy on RULER and LongBench. arXiv 2611.39144." width="49%" /></a>
  <a href="https://github.com/ZenCompute/ZenAttention"><img src="https://raw.githubusercontent.com/ZenCompute/.github/main/profile/assets/zenattention.png" alt="ZenAttention — 4-bit attention on a quantized KV cache for streaming video diffusion: 1.45× SageAttention2++, one-third the KV-cache memory." width="49%" /></a>
</p>

<br />

### How we work

**簡 &nbsp;Compute on what's stored.** Kernels read compressed formats in place — FP4 KV pools and canonical NVFP4 weights — with no BF16 copies and no duplicated weights.

**静 &nbsp;Measured on real silicon.** Every kernel is checked at the roofline and inside a serving engine: TTFT, `bs=1` decode, CUDA graphs, NIAH, GSM8K, RULER and LongBench.

**流 &nbsp;Upstream first.** Self-contained repositories, paired with clean pull requests so the speedups reach everyone running SGLang.

<br />

<p align="center"><sub>Do less. Compute more.</sub></p>
