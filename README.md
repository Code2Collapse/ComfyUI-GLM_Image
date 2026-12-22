# ComfyUI-GLM_Image

> **Recent changes (2026-11-29).** Example workflow rebuilt to wire the GLM VAE/CLIP/MODEL loaders into the GLM sampler (it had fed core nodes it doesn't connect to); 50 steps per the model card. Every node has input + output tooltips.

ComfyUI custom nodes for **GLM-Image** (Zhipu AI / `zai-org/GLM-Image` and SDNQ-quantized variants such as `Disty0/GLM-Image-SDNQ-4bit-dynamic`) via Hugging Face `diffusers`.

## What this pack does

GLM-Image is a multilingual flow-matching DiT image generator that ships as a multi-component diffusers checkpoint (`vae/`, `text_encoder/`, `vision_language_encoder/`, `transformer/`, `scheduler/`, `tokenizer/`, `processor/`). Loading the whole pipeline as a single blob makes it impossible to swap components, hard to free VRAM, and slow to start.

This pack solves that by exposing **four nodes**: three independent loaders (VAE, CLIP, MODEL) and one sampler that consumes them. Each loader peaks VRAM only for its own component, then releases. The sampler:

- Prints a per-step counter, ETA, and `it/s` to the console.
- Honors the ComfyUI Stop button via `comfy.model_management.throw_exception_if_processing_interrupted()`.
- Frees VRAM and RAM in a `try/finally` on stop or error.
- Supports both text-to-image and image-to-image (via optional `image` + `denoise_strength`).

Models are read from `ComfyUI/models/diffusers/<repo-name>/` (any folder containing `model_index.json` is auto-detected). HF Hub IDs are listed as fallbacks. Since 2026-11-07 a `[HF Hub]` choice downloads (tens of GB) only when the loader's `allow_download` switch is on (last input, off by default; saved workflows keep their values). With it off, a copy already in your Hugging Face cache is used, or the run stops naming the model and the folder it belongs in.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone <this-repo> ComfyUI-GLM_Image
pip install -r ComfyUI-GLM_Image/requirements.txt
```

Embedded-Python users (ComfyUI portable):

```bash
..\..\python_embeded\python.exe -m pip install -r ComfyUI-GLM_Image\requirements.txt
```

`requirements.txt` asks for diffusers 0.37.0 or newer and transformers 5.0.0 or newer, the first releases that ship the GLM-Image pipeline (it used to pull both from their git main branches, and listed torch, which ComfyUI already provides). transformers 5 is a major version: if another pack in your ComfyUI pins transformers 4, the two cannot share one Python. SDNQ-quantized checkpoints additionally require `pip install sdnq`.

Place the diffusers folder at:

```
ComfyUI/models/diffusers/GLM-Image/
ComfyUI/models/diffusers/GLM-Image-SDNQ-4bit-dynamic/
```

Restart ComfyUI. Nodes appear under `GLMImage/loaders` and `GLMImage/sampling`.

## Nodes

GLM_Image registers **4 nodes**. Every node's parameters, defaults and tooltips are in [NODE_REFERENCE.md](NODE_REFERENCE.md), generated from the code, so it cannot drift. This list is generated from the same registration (`tools/c2c_readme_nodes.py` in the C2C workspace).

### 🐺 C2C/🖼️ GLM Image/Loaders

| Node | id | What it does |
|---|---|---|
| GLM-Image · Load CLIP (T5+VLM) | [`GLMImageCLIPLoader`](NODE_REFERENCE.md#glmimagecliploader) | Load ONLY the GLM-Image text and vision-language encoders: T5 text encoder + ByT5 tokenizer + GLM vision-language model + image processor. |
| GLM-Image · Load MODEL (DiT) | [`GLMImageModelLoader`](NODE_REFERENCE.md#glmimagemodelloader) | Load ONLY the GLM-Image transformer (DiT) + scheduler. |
| GLM-Image · Load VAE | [`GLMImageVAELoader`](NODE_REFERENCE.md#glmimagevaeloader) | Load ONLY the GLM-Image VAE (16-channel AutoencoderKL) from a diffusers folder. |

### 🐺 C2C/🖼️ GLM Image/Sampling

| Node | id | What it does |
|---|---|---|
| GLM-Image · Sampler (T2I/I2I) | [`GLMImageSeparateSampler`](NODE_REFERENCE.md#glmimageseparatesampler) | GLM-Image sampler. |

## Node details

### GLM-Image · Load VAE (`GLMImageVAELoader`)

Loads only the 16-channel `AutoencoderKL` from the chosen diffusers folder.

| Input | Type | Default | Notes |
|---|---|---|---|
| `model_id` | combo | first scanned folder | Local diffusers folders + `[HF Hub]` fallbacks |
| `dtype` | combo | `bf16` | `bf16` / `fp16` / `fp32` |
| `device` | combo | `cuda` | `cuda` / `cpu` |
| `enable_slicing` | bool | `True` | Slice decode to cut VRAM |
| `enable_tiling` | bool | `True` | Tile decode for >1024² output |

**Output:** `vae` (`GLMIMAGE_VAE`).

**Use case:** Stage 1 of any GLM-Image graph. Load → freeze → connect to the sampler. Disable slicing/tiling only if you need maximum decode speed and have spare VRAM.

### GLM-Image · Load CLIP (T5+VLM) (`GLMImageCLIPLoader`)

Loads the T5 text encoder, ByT5 tokenizer, GLM vision-language model, and its image processor.

| Input | Type | Default | Notes |
|---|---|---|---|
| `model_id` | combo | first scanned folder | Same source as VAE loader |
| `dtype` | combo | `bf16` | — |
| `device` | combo | `cuda` | — |

**Output:** `clip` (`GLMIMAGE_CLIP`).

**Use case:** Stage 2. Holds all text/vision conditioning components in one bundle so the sampler doesn't need four separate inputs.

### GLM-Image · Load MODEL (DiT) (`GLMImageModelLoader`)

Loads the `GlmImageTransformer2DModel` (DiT denoiser) and the `FlowMatchEulerDiscreteScheduler`.

| Input | Type | Default | Notes |
|---|---|---|---|
| `model_id` | combo | first scanned folder | — |
| `dtype` | combo | `bf16` | — |
| `device` | combo | `cuda` | — |
| `attention_backend` | combo | `sdpa` | `sdpa` (always works) or `xformers` |
| `attention_slicing` | bool | `False` | Enable on 6 GB GPUs |

**Output:** `model` (`GLMIMAGE_MODEL`).

**Use case:** Stage 3. The denoising backbone — typically the largest VRAM consumer, which is exactly why it lives in its own node.

### GLM-Image · Sampler (`GLMImageSeparateSampler`)

Consumes the three bundles and runs sampling.

| Input | Type | Default | Notes |
|---|---|---|---|
| `vae` / `clip` / `model` | bundles | — | From the three loaders |
| `prompt` | STRING (multiline) | demo prompt | Multilingual, plain English fine |
| `negative_prompt` | STRING (multiline) | `""` | Ignored by SDNQ-4bit checkpoints |
| `seed` | INT | `42` | — |
| `steps` | INT | `4` | The model card uses 50; 4 is a fast preview (not measured against 50) |
| `guidance_scale` | FLOAT | `1.5` | `1.0` = no CFG; the model card uses 1.5 |
| `width` / `height` | INT | `512` | Rounded to nearest multiple of 32 |
| `batch_size` | INT | `1` | Linear VRAM cost |
| `denoise_strength` | FLOAT | `1.0` | I2I only; truncates schedule (0.0 = return input) |
| `free_after` | bool | `False` | Unload models + clear caches after run |
| `image` *(optional)* | IMAGE | — | Connect to enable image-to-image |

**Output:** `images` (IMAGE, BHWC float `[0, 1]`).

**Use case:** T2I by leaving `image` unconnected; I2I by feeding any IMAGE source and tuning `denoise_strength`. The console prints `[GLM] step X/Y — elapsed Zs — ETA Ws — it/s R` every step.

## Use in image/video generation pipelines (Flux / Qwen-Image / Wan / Z-Image / ERNIE-VL)

This pack is purpose-built for **GLM-Image only**. The four custom types (`GLMIMAGE_VAE`, `GLMIMAGE_CLIP`, `GLMIMAGE_MODEL`, plus the sampler's IMAGE output) are not interchangeable with native ComfyUI `MODEL`/`CLIP`/`VAE` types.

| Model family | Applicability | Notes |
|---|---|---|
| **GLM-Image** | Native | Use these nodes directly for T2I and I2I. |
| **Flux** | Indirect | The IMAGE output of the GLM sampler can be fed into a Flux Img2Img graph (encode with a Flux VAE, sample with a Flux KSampler). The GLM bundles do not connect to Flux's `MODEL`/`CLIP`/`VAE`. |
| **Qwen-Image** | Indirect | Same as Flux: use GLM-Image as a generator stage, then re-encode the IMAGE for a Qwen-Image refinement pass. |
| **Wan 2.x (video)** | Indirect | Use GLM-Image to generate a stylized first frame or reference image, then drive Wan animation from that IMAGE. |
| **Z-Image** | Indirect | Same pattern: generate with GLM, refine/restyle with a Z-Image graph. |
| **ERNIE-VL** | Not applicable | ERNIE-VL is a multimodal LLM, not a diffusion image generator. No integration here. |

For cross-pack chaining, the load order in the graph follows the user-mandated convention: **CLIP → VAE → MODEL → Sampler**, sequentially.

## Example wiring

```
[GLM-Image · Load CLIP (T5+VLM)] ─┐
[GLM-Image · Load VAE]           ─┼──> [GLM-Image · Sampler] ──> [Save Image]
[GLM-Image · Load MODEL (DiT)]   ─┘                ^
                                                   │ (optional)
                                            [Load Image]
```

## Notes

- A legacy monolithic loader was removed in favor of the four-node split.
- SDNQ-4bit variants ignore `negative_prompt`; the sampler logs a one-time note.
- On stop or error, the sampler unloads all models, calls `mm.soft_empty_cache()`, runs `gc.collect()`, and clears the CUDA cache.

## Fix 2026-12-10: settings read fresh

- The "Never download models" setting: two quick saves of the settings file that carry the same file time are both picked up, instead of the first one sticking.

## Shared editor window and text size (2026-12-11)

- The shared C2C interface files match ComfyUI-CustomNodePacks again: the smallest labels are 11 px instead of 10 px (chart ticks, help badge, chips).
- The shared editor window can now belong to a node: Cancel puts the old values back, Save is one undo step, and a node deleted while the window is open is reported instead of written. No node of this pack uses that yet. Saved workflows are unchanged.

## License

Apache-2.0 (see `LICENSE` if present, otherwise see repository for license).

## Accessibility update (2026-11-18)

The sliders, number boxes, drop-downs, colour pickers and switches in this pack's node panels now carry their row
label, so screen readers announce them by name. Typing 0 into a number box whose range starts below zero keeps 0
(it used to jump to the minimum).

## Model downloads switch (2026-11-18)

This pack now also follows the C2C setting **Settings > C2C > Models & Downloads > Never download models** (from
ComfyUI-CustomNodePacks): when it is on, no node downloads model weights, even with its own Allow Download ticked.
The `C2C_NO_DOWNLOADS` environment variable still works and takes priority.

## Drop-downs fit the panel (2026-11-23)

A drop-down in this pack's node panels with a long option (an OCIO view name, a long file name) no longer runs
past the node edge: it shrinks to the panel and ends the text with "...". The full name is still in the list.

## Readable in light and dark themes (2026-11-23)

Node panels from this pack were checked in both renderers, light and dark themes, two display scales and three zoom
levels. Dim text, badges and chips now reach the WCAG contrast of 4.5:1, and the C2C colours apply wherever a panel is
shown. Saved workflows are unchanged.

## Shared C2C interface files synced (2026-12-12)

- Nodes 2.0: C2C panels fill their row, a new node keeps the height it is shown with, and the ? help button sits in the node header instead of over the first control (shared files match ComfyUI-CustomNodePacks, L9.516). Saved workflows are unchanged.
