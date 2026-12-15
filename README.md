# diffusion_cv
Understanding how diffusion models work

# Diffusion Internals Lab

**Mechanistic interpretability, DDIM ODE inversion, training-free cross-attention editing, and quantitative sampler dynamics for Latent Diffusion Models — built from first principles without black-box `pipeline()` wrappers.**

---

## Why This Project Exists
Most diffusion tutorials stop at `StableDiffusionPipeline.from_pretrained(...)(prompt)`. This repository unpacks the **VAE**, **CLIP Text Encoder**, **UNet2DConditionModel**, and **ODE/SDE Schedulers** individually to inspect and manipulate how text-to-image diffusion actually works under the hood:

1. **Manual Latent Diffusion & Explicit CFG:** Explicit reverse denoising and Classifier-Free Guidance without high-level pipeline abstractions.
2. **UNet Cross-Attention Interpretability:** Custom PyTorch attention processors hook directly into UNet `attn2` blocks (while keeping high-resolution layers on fused SDPA for T4 VRAM efficiency) to visualize per-token spatial heatmaps across denoising timesteps.
3. **DDIM ODE Inversion & Training-Free Editing (Prompt-to-Prompt):** Invert a real image $x_0 \to z_T$ via the forward probability-flow ODE, measure exact reconstruction fidelity (**PSNR / SSIM / LPIPS**), and perform localized object swaps, style edits, and continuous token attention re-weighting with zero fine-tuning.
4. **Quantitative Dynamics Benchmarks:** Controlled ablations over **Classifier-Free Guidance scales** ($s \in [1, 18]$) and **ODE/SDE Samplers** (**DDIM vs. DPM-Solver++ vs. Euler** across 10–50 steps), evaluating **CLIP-Score**, **LPIPS structural divergence**, and **CUDA-synchronized latency**.

---

## Core Mathematical Formulations Implemented

### 1. Classifier-Free Guidance (Ho & Salimans, 2022)
$$\hat{\epsilon}_\theta(z_t, t, c) = \epsilon_\theta(z_t, t, \emptyset) + s \cdot \bigl(\epsilon_\theta(z_t, t, c) - \epsilon_\theta(z_t, t, \emptyset)\bigr)$$

### 2. Deterministic DDIM Reverse & Forward Inversion ODE (Song et al., 2021)
Given predicted noise $\hat{\epsilon}_t = \hat{\epsilon}_\theta(z_t, t, c)$, the one-step clean latent estimate is:
$$\hat{z}_0 = \frac{z_t - \sqrt{1 - \bar{\alpha}_t}\,\hat{\epsilon}_t}{\sqrt{\bar{\alpha}_t}}$$

* **Reverse Step ($t \to t_{\text{prev}}$):**
  $$z_{t_{\text{prev}}} = \sqrt{\bar{\alpha}_{t_{\text{prev}}}}\,\hat{z}_0 + \sqrt{1 - \bar{\alpha}_{t_{\text{prev}}}}\,\hat{\epsilon}_t$$
* **Forward Inversion Step ($t \to t_{\text{next}}$):**
  $$z_{t_{\text{next}}} = \sqrt{\bar{\alpha}_{t_{\text{next}}}}\,\hat{z}_0 + \sqrt{1 - \bar{\alpha}_{t_{\text{next}}}}\,\hat{\epsilon}_t$$

### 3. Training-Free Cross-Attention Editing (Hertz et al., ICLR 2023)
Inside UNet attention layers ($\text{res} \le 32 \times 32$), target cross-attention maps $M_t^*$ are blended with aligned source maps $M_t$ for preserved tokens during early-to-mid denoising ($t > \tau_{\text{cross}}$), while self-attention maps are injected during early layout formation ($t > \tau_{\text{self}}$).

---

## Repository Structure

```text
diffusion-internals-lab/
├── src/
│   ├── diffusion_engine.py   # Explicit VAE/CLIP/UNet loop, CFG, DDIM reverse & forward ODE
│   ├── attention_hooks.py    # Custom UNet AttnProcessor, AttentionStore, Prompt-to-Prompt, Re-weighting
│   ├── metrics.py            # CLIP-Score (ViT-B/32), LPIPS (AlexNet), PSNR/SSIM, CUDA timer
│   ├── benchmark.py          # Automated CFG sweep & Sampler Pareto benchmark
│   └── visualize.py          # Publication-grade Matplotlib figure generators
├── scripts/
│   └── run_all.py            # Single-command CLI reproducing all 4 experiments
├── notebooks/
│   └── diffusion_internals_colab.ipynb  # Ready-to-run Google Colab T4 notebook
├── tests/
│   └── test_internals.py     # Unit tests for DDIM ODE invertibility & attention routing
└── results/                  # Generated figures + CSV/JSON benchmark tables
```

---

## Quickstart

### Option 1: Run on Google Colab (Free T4 GPU — Recommended)
1. Upload this folder (or push it to GitHub and clone inside Colab).
2. Open `notebooks/diffusion_internals_colab.ipynb` in Google Colab with **Runtime → Change runtime type → T4 GPU**.
3. Run all cells (~10–15 minutes total GPU time) to generate all figures and CSV tables into `results/`.

### Option 2: Run via CLI (Any CUDA GPU with >= 8 GB VRAM)
```bash
pip install -r requirements.txt
python scripts/run_all.py --output-dir results --seed 42
```

To invert and edit your own real photograph:
```bash
python scripts/run_all.py \
  --input-image path/to/photo.jpg \
  --source-prompt "a photo of a cat sitting on a wooden desk" \
  --edit-prompt "a photo of a tiger sitting on a wooden desk" \
  --style-prompt "an oil painting of a cat sitting on a wooden desk"
```

---

## Experimental Results *(NVIDIA T4 GPU, FP16, Peak VRAM: 3.27 GB)*

### 1. UNet Cross-Attention Interpretability & Temporal Evolution
![Cross-Attention Maps](results/fig1_cross_attention.png)
*Observation:* Coarse spatial localization of nouns (`retriever`, `bench`, `park`) forms rapidly at high noise ($t = 976 \to 651$), while fine object boundaries sharpen during mid-to-late denoising ($t = 326 \to 1$). Notably, the token `sunglasses` localizes accurately onto the dog's eyes even when the model under-renders the object—exposing a classic attention-to-generation failure mode in SD 1.5.

### 2. DDIM ODE Inversion & Training-Free Prompt-to-Prompt Editing
![DDIM Inversion and P2P](results/fig2_ddim_inversion_p2p.png)
*Observation:* Forward DDIM ODE inversion at $s = 1.0$ achieves near-lossless reconstruction (**PSNR = 30.47 dB**, **SSIM = 0.917**, **LPIPS = 0.020**). Injecting early self-attention (`self_replace_frac = 0.4`) and aligned cross-attention (`cross_replace_frac = 0.8`) enables training-free object swaps (`cat → tiger`: **CLIP-Score = 37.3**, **LPIPS = 0.338**) and style transfers (`photo → oil painting`: **CLIP-Score = 31.5**, **LPIPS = 0.420**) while locking in exact scene geometry and pose.

### 3. Classifier-Free Guidance (CFG) Dynamics
![CFG Dynamics](results/fig3_cfg_dynamics.png)
*Observation:* CLIP-Score rises sharply from **36.7** ($s = 1.0$) to **39.9** ($s = 7.5$), then plateaus at **40.2** ($s = 12.0\text{–}18.0$) while LPIPS structural divergence climbs to **0.352** alongside visible chromatic over-saturation.

### 4. Sampler Efficiency Pareto Frontier (DDIM vs. DPM-Solver++ vs. Euler)
![Sampler Pareto](results/fig4_sampler_pareto.png)
*Observation:* Second-order **DPM-Solver++** reaches near-converged perceptual fidelity in **20 steps** (**LPIPS = 0.033**, **3.88 s**) compared to 50-step DDIM (**9.21 s**) — a **2.4× speedup**. At **10 steps** (**2.07 s**), DPM-Solver++ (**LPIPS = 0.137**) reduces perceptual error by **2.6×** relative to 1st-order DDIM (**LPIPS = 0.353**) and **1.9×** relative to Euler (**LPIPS = 0.267**).

| Scheduler | Steps | Latency (s) | CLIP-Score | LPIPS vs. 50-Step DDIM |
| :--- | :---: | :---: | :---: | :---: |
| DDIM (Manual ODE) | 10 / 20 / 50 | 2.02 / 3.74 / 9.21 | 29.66 / 30.11 / 28.72 | 0.353 / 0.074 / 0.000 |
| **DPM-Solver++** | **10 / 20 / 50** | **2.07 / 3.88 / 9.41** | **29.27 / 28.18 / 28.40** | **0.137 / 0.033 / 0.028** |
| Euler Discrete | 10 / 20 / 50 | 2.07 / 3.89 / 9.33 | 30.40 / 29.75 / 28.45 | 0.267 / 0.095 / 0.019 |

---

## Key Takeaways & Next Steps
* **Why DDIM Inversion breaks at high CFG:** Under $s > 1$, the single-step linearity approximation $\hat{\epsilon}(z_t, t) \approx \hat{\epsilon}(z_{t+1}, t+1)$ accumulates error; future extensions can add **Null-Text Inversion** (optimizing per-step unconditional embeddings $\emptyset_t$) for exact high-CFG real-image editing.
* **Connection to NeuroAI:** This explicit latent-space + CLIP-conditioning engine forms the generative reconstruction backend for our companion **Brain-to-Vision (fMRI/EEG → Image)** decoding project.

