# CygnoFlow AI: Memory Optimisation for a Production Virtual Try On Model

**Md Forhadul Islam, AI Engineer, Cygnowear Ltd, London**
Website: [forhadsde.github.io](https://forhadsde.github.io)

This repository documents the work I did at Cygnowear to bring a large diffusion model into production for virtual try on on a denim fashion website. It explains the problem, what I built, the challenges I met, how I solved them, and what I learned. The full technical write up is in [RESEARCH_REPORT.md](RESEARCH_REPORT.md).

---

## At a glance

| | Result |
|---|---|
| Peak GPU memory | **16.28 GB to 9.30 GB (42.9% less)** |
| Weight memory | 10,592 MB to 3,612 MB (65.9% less) |
| Minimum GPU tier | 24 GB GPU to a 12 GB GPU with INT8, or a 10 GB GPU with INT4 |
| Hosting cost | About $1.00 per hour (A10G) to about $0.50 per hour (T4) |
| Quantisation | INT8 and INT4 written from scratch in PyTorch, no third party quantisation library |
| Layers quantised | 1,646 linear layers across two UNets |
| Validation | 5 configurations, 13 catalogue products, 52 product and configuration runs |
| Model reloads in batch testing | 52 down to 4 |
| Key finding | Colour drift came from float16 operation order and a CUDA kernel boundary, not from quantisation |

---

## 1. The business problem

Cygnowear sells a denim clothing line online. We wanted a "Try it on with AI" button on each product page. A customer uploads a photo and sees themselves wearing the garment before buying. This can reduce returns that come from fit and look uncertainty.

The feature had two hard requirements.

1. **Colour must be exact.** A dark blue jacket must not look navy or black in the try on image. If the colour is wrong, the customer loses trust in the product, not just the tool.
2. **It must be affordable to run.** The GPU we need sets the hosting cost of every request.

## 2. The technical problem

We chose IDM-VTON, a state of the art try on model built on Stable Diffusion XL. It uses two UNets: one encodes the garment and one does the denoising. It also needs three preprocessing models for the person photo (OpenPose, human parsing and DensePose).

At float16 the model needed **16.28 GB** of GPU memory. That forced a 24 GB GPU, which is the expensive tier in the cloud. My job was to find out how much memory I could recover without changing the garment colour.

## 3. What I built

### 3.1 Custom INT8 and INT4 weight quantisation, written from scratch

I replaced every large `nn.Linear` layer in both UNets (1,646 layers) with my own quantised layer.

* **INT8 (weights 8 bit, activations float16).** Per channel symmetric scales. Each output row gets `scale = max|W| / 127`. Weights are stored as int8 and turned back into float16 just before each matrix multiply.
* **INT4 (weights 4 bit, activations float16).** Range of minus 7 to plus 7, with two weights packed into one byte (nibble packing). Odd column counts are padded and sliced back. Weights are unpacked and rescaled at run time.

I did not use bitsandbytes. On our Windows CUDA 12.1 setup it replaced the GPU build of PyTorch with a CPU only build and broke the environment. Writing it myself also meant I understood and controlled exactly which layers were quantised and where every error came from.

### 3.2 A controlled experiment series

I changed one thing at a time and measured memory, speed and colour on the same inputs (seed 42, 30 steps, 768 by 1024).

| Configuration | Peak VRAM | Time | Colour | Verdict |
|---|---|---|---|---|
| Baseline float16 | 16.28 GB | 22.9 s | Reference | Needs a 24 GB GPU |
| INT8 | 11.70 GB | 25.4 s | Matches | **Production choice, 12 GB GPU** |
| INT4 | **9.30 GB** | 28.5 s | Matches | 10 GB GPU, slight texture softening |
| INT4 + attention slicing | 9.06 GB | 42.0 s | **Shifted darker** | Rejected |
| INT8 + xformers + upcast attention | 11.30 GB | 23.6 s | **Shifted darker** | Rejected |

<table>
<tr>
<td align="center"><b>Baseline</b></td>
<td align="center"><b>INT8</b></td>
<td align="center"><b>INT4</b></td>
<td align="center"><b>INT4 + slicing</b></td>
<td align="center"><b>INT8 + xformers</b></td>
</tr>
<tr>
<td><img src="research/quant_comparison/step0_baseline/results/tryon_output.png" width="160"></td>
<td><img src="research/quant_comparison/step1_int8/results/tryon_output.png" width="160"></td>
<td><img src="research/quant_comparison/step2_int4/results/tryon_output.png" width="160"></td>
<td><img src="research/quant_comparison/step3_int4_attnslice/results/tryon_output.png" width="160"></td>
<td><img src="research/quant_comparison/step4_upcast/results/tryon_output.png" width="160"></td>
</tr>
</table>

### 3.3 Batch testing engine

To check every product before launch, I tested 13 catalogue products under 4 configurations. A simple loop would load the models 52 times, at about 20 seconds per load. I reordered the loop so the configuration is outside and the products are inside. The models now load once per configuration, so **4 loads instead of 52**. The person photo is also preprocessed once and reused. Every run saves the try on image, the inputs, the mask and a `metrics.json` file, so any two configurations can be compared side by side.

### 3.4 Model testing runner

Given any new model photo, one command produces try ons for all 13 products using INT4. It takes about 7 minutes at 9.30 GB, with live progress in the terminal. We used this for quality checks before launch.

```
python research/model_testing/run.py model2.png
```

### 3.5 Production service design

The validated configuration feeds a simple service design.

* A **FastAPI** server takes the upload and returns a job ID.
* **Redis** and **Celery** hold a job queue, so busy periods do not crash the GPU.
* A Dockerised **GPU worker** keeps the model loaded and runs one job at a time (concurrency of one), because two diffusion jobs cannot share the GPU safely.
* The browser polls for the result and can show its place in the queue.
* The target cloud setup is INT8 on a T4 GPU at about $0.50 per hour, instead of an A10G at about $1.00 per hour.

This repository holds the research and testing code. It does not include the company's production service code.

## 4. Challenges and how I solved them

**1. The model did not fit on an affordable GPU.**
Weights were about 10.6 GB of the 16.28 GB peak. Weight only quantisation was the biggest lever. INT8 alone saved 4.58 GB and halved the GPU tier.

**2. The standard library broke our environment.**
bitsandbytes removed CUDA support from PyTorch on Windows. I wrote INT8 and INT4 quantisation myself using plain PyTorch, which also gave me full control.

**3. Some memory tricks changed the garment colour.**
Attention slicing and xformers both made garments darker. I tested one change at a time to find the cause. Float16 addition is not associative, so `(a + b) + c` can differ from `a + (b + c)`. Slicing and xformers change the order of the softmax sums inside attention. The small differences then add up across 30 denoising steps and move the colour.

**4. The obvious fix did nothing.**
I expected `upcast_attention=True` to fix the xformers drift by computing attention scores in float32. It did not. That setting lives in the Python attention code, but xformers runs the whole attention step inside one CUDA kernel, so the Python code never runs. I call this a CUDA kernel boundary problem. A real fix would need a FlashAttention style kernel that accumulates in float32, which I could not find in any public library.

**5. Testing was slow.**
Reloading the model for every product and setting wasted time. Reordering the loops cut reloads from 52 to 4.

**6. Product photos came in every shape and size.**
IDM-VTON needs exactly 768 by 1024 input. I wrote a `fit_and_pad` step that scales any image, keeps its shape and centres it on white. Transparent product images are placed on white first, so the model never sees black padding.

## 5. Key findings

1. **INT8 is safe for colour critical diffusion inference.** It saves 28.1% of memory, adds about 11% time and keeps colour the same.
2. **INT4 is usable.** It saves 42.9% of memory with accurate colour and only slight softening of fabric texture.
3. **Weight quantisation does not change colour, but changing operation order does.** Quantised weights are turned back into float16 before each multiply, so the attention arithmetic runs in the same order as the baseline.
4. **Python level safety settings do not reach inside fused CUDA kernels.** Numerical protections must be built into the kernel itself.

## 6. Limitations and next steps

* Colour accuracy was judged visually. A proper metric such as SSIM or LPIPS inside the garment mask would make it measurable.
* All layers use the same precision. Choosing INT4 or INT8 per layer, based on measured sensitivity, should give a better balance.
* Activation memory (about 5.7 GB) is now the main cost. Recomputing selected activations, or running at a lower resolution with upscaling, could reach 8 GB GPUs.
* A FlashAttention style kernel with float32 accumulation could give the memory savings of xformers without colour drift.

## 7. Repository layout

```
IDM-VTON/                     upstream IDM-VTON source
research/quant_comparison/    the five controlled experiments, one folder each
research/Products/            13 product images, batch runner and 52 result sets
research/model_testing/       runner for any new model photo across all 13 products
RESEARCH_REPORT.md            full technical report
```

**Setup used:** NVIDIA RTX 3090 (24 GB), Windows 11, CUDA 12.1, PyTorch 2, diffusers 0.28, Python 3.10.

## Acknowledgement

The base model is [IDM-VTON](https://github.com/yisol/IDM-VTON) by Choi et al. All quantisation code, experiments, testing tools and analysis in this repository are my own work at Cygnowear.
