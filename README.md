# Segment and Track Anything

> A modernized, lightweight refactor of Segment and Track Anything (SAM-Track) — the framework adopted as core vision infrastructure by MIT CSAIL & Harvard SEAS in [*Follow Anything*](https://github.com/alaamaalouf/FollowAnything) (IEEE RA-L). 
> Re-engineered for high-accuracy mask propagation with unified PyTorch and Hugging Face backends, zero legacy baggage, and rock-solid maintainability.

## Overview

**Segment-and-Track-Anything** unifies image-level segmentation with temporal mask propagation to track arbitrary visual targets across video streams. It couples **Segment Anything (SAM)** for zero-shot promptable mask generation, **Grounding-DINO** for open-vocabulary text detection, and **DeAOT** for multi-object temporal propagation.

While the original architecture validated the mathematical feasibility of this pipeline, its reference implementation suffered from severe prototype debt: unconstrained per-frame memory allocation, redundant multi-pass video decodes, and brittle submodule coupling.

This project delivers a high-throughput, deployment-grade **pipeline** designed around streaming execution, bounded memory lifecycles, and a minimal, modern inference stack.

<p align="center">
  <img src="assets/demo.gif" width="100%">
  <br>
  <em>Multi-object tracking with mid-stream dynamic insertion of new targets.</em>
</p>

## What Changed

The original reference implementation coupled novel research models with significant prototype debt—redundant I/O passes, per-frame allocator thrashing, and fragile submodule dependencies.

The refactored **FastAPI backend** re-architects the orchestration layer around streaming SSE generators, deterministic memory lifecycles, model-level FP16 autocast, and modern Hugging Face backends—delivering substantial latency reductions while preserving full tracking fidelity.


### Benchmarks

Measured on **NVIDIA GPU (FP16, 155 frames @ 30 FPS)** using `torch.cuda.synchronize()` around `time.perf_counter()` across the full tracking stream (`decode → track → mp4_write`, excluding model loading/initialization time, with dummy GPU warmup before frame 0).

| Comparison | Refactored `Pipeline` (FP16) | Legacy `SegTracker` | Speedup | Latency Reduction |
| :--- | :--- | :--- | :--- | :--- |
| **vs. Legacy default (`sam_gap=100`, 18 obj)** | **`11.16s`** (`13.89 FPS`) | `139.90s` | **12.53× faster** | **-92.0%** |
| **vs. Legacy no re-SAM (1 obj)** | **`11.16s`** (`13.89 FPS`) | `131.44s` | **11.77× faster** | **-91.5%** |

> **Pipeline gain:** Moving from the single-threaded tracking loop (`12.64s`) to a decoupled 3-thread pipeline (`decode` → `track` → `write`) with bounded queues and drop-oldest SSE previews cut an extra **1.48s (-11.7%)** by overlapping CPU video decode and MP4 encoding with GPU inference. Even with legacy periodic re-segmentation disabled and object count reduced to a single target, the refactored pipeline eliminates **91.5%** of total tracking latency.

### Legacy `SegTracker` vs. Refactored FastAPI Backend

| Dimension | `SegTracker` (legacy) | Refactored FastAPI Backend |
|---|---|---|
| **Python dependencies** | 25+ pinned packages (Python 3.10, PyTorch 2.0.1, `torchvision`, `torchaudio`, `gradio==3.39.0`, `timm`, `supervision`, `pycocotools`, `scikit-image`, `matplotlib`, `yapf`, `addict`, `wget`, `gdown`) plus 3 separate repo/editable installs (`sam`, `GroundingDINO` with custom C++ build workarounds, `ast_master`) | **7 pinned packages** (`torch`, `transformers`, `pillow`, `opencv-python-headless`, `fastapi`, `uvicorn`, `python-multipart`) — zero editable clones, zero C++ build hacks, managed via `uv` |
| **SAM / Grounding-DINO** | Vendored in-repo (`sys.path.append("./sam")`, `from sam.segment_anything import ...`, `from tool.detector import Detector`) — two full external repos cloned into the project | Delegated to Hugging Face inference via thin `inference.sam_segmentor` / `inference.dino_detector` wrappers — no vendored clones |
| **"Segment everything"** | `seg()` calls `SAM.everything_generator.generate(frame)` — segments the *entire* frame every `sam_gap` frames (default gap = 100 frames, max_obj = 255), then discards most of it via filtering | Removed entirely. Only bounded, user-driven mask creation remains: point prompts (`/segment/sam/points`) and Grounding-DINO/direct boxes (`/segment/sam/boxes`) |
| **GC / CUDA cache calls** | `gc.collect()` + `torch.cuda.empty_cache()` called in pairs *inside the per-frame loop* | Zero occurrences in the codebase |
| **Model loading** | All models initialized eagerly during `SegTracker` setup regardless of usage | SAM and Grounding-DINO load at FastAPI lifespan startup; DeAOT tracker is **strictly lazy-loaded** only when tracking starts |
| **Device & precision** | Binary CUDA/CPU only; `autocast` scattered in UI click handlers | Device selection and FP16 autocast (`_autocast_context`) live directly inside `inference` folder (CUDA / MPS / CPU `nullcontext`) |
| **Video decode passes** | **Two** full decodes of the same input: pass 1 runs inference; pass 2 reopens `cv2.VideoCapture` purely to render masks | **One** decode pass via SSE generator (`StreamingResponse`), rendering GPU masks and streaming JPEG frames inline |
| **DeAOT codebase** | Full AOT benchmark repository with generic training infrastructure — 30+ files carried into the project | Stripped down to the single supported DeAOT inference path (`deaot_tracker.py`, `deaot_engine.py`, `deaot_model.py`) |
| **Output artifacts** | Mask PNGs per frame, masked-frame PNGs per frame, output `.mp4`, output `.gif`, and a `.zip` of all mask PNGs written unconditionally to disk | Single OS temp `.mp4` managed per session, flushed on `/track/download` and cleaned up on restart |
| **Cancellation** | None — a run goes to completion or crashes | `threading.Event`-backed `/track/stop` checked inside the streaming generator |
| **Codebase structure** | Monolithic `SegTracker` class mixed with visualization and I/O | Modular `src/` layout: `main.py`, `state.py`, `render.py`, and `routes/{detect,segment,track}.py` |

---

### Legacy Dockerfile vs. Modern Refactored Dockerfile

| Dimension | `Dockerfile` (legacy) | `Dockerfile` (refactored) |
|---|---|---|
| **Container base & CUDA stack** | `pytorch/pytorch:2.0.1-cuda11.8-cudnn8-devel` — heavyweight development image | `pytorch/pytorch:2.16.0-cuda13.5-cudnn9-runtime` — lightweight runtime image |
| **System dependencies & build toolchain** | Explicitly installs `build-essential`, `cmake`, `git`, `ffmpeg`, `wget`, `curl`, `python3-dev`, and manually sets `CUDA_HOME` | No explicit apt toolchain; relies on runtime base image and Python dependencies declared in `requirements.txt` |
| **Python dependency management** | Large inline `pip install` block with ~25 tightly pinned packages plus editable installs for `sam` and `GroundingDINO` | **7 packages** centralized in `requirements.txt` (`torch`, `transformers`, `pillow`, `opencv-python-headless`, `fastapi`, `uvicorn`, `python-multipart`) |
| **Build efficiency & image footprint** | `COPY . .` occurs before dependency installation; installs dev tooling | Copies `requirements.txt` first, installs without cache, then copies application source |

---

### Legacy Gradio Frontend vs. Refactored Web Frontend

| Dimension | Legacy `app.py` (Gradio 3.39) | Refactored `frontend/` (HTML/CSS/JS) |
|---|---|---|
| **UI Stack** | Heavy Gradio 3.39 Python server with deprecated pre-4.0 idioms (`.style()`, `tool="sketch"`, `gr.outputs`) | Zero-framework vanilla HTML/CSS/JS served directly by FastAPI (`/`, `/style.css`, `/app.js`) |
| **Click → SAM invocation** | Every single click fires 1 SAM call + full tracker reset (`restart_tracker()`) | Batches positive/negative point groups locally; sends all groups in one `/segment/sam/points` call |
| **Tracking stream** | Blocking two-pass job with zero live progress | Live Server-Sent Events (SSE) preview with Start, Stop, mid-video object insertion, Restart, and `/track/download` |
| **Mask lifecycle** | Manual attribute zeroing on the tracker object | 1-indexed mask chips with uncommitted deletion (frees slot) vs. committed muting (`deleted_ids`) |
| **Removed bloat** | Segment-everything tab, sketch stroke tab, AST audio grounding (`ffmpeg`), historical rollback slider | Removed entirely — strictly forward-only, prompt-driven segmentation and tracking |

## Architecture

<p align="center">
  <img src="assets/architecture.png" width="800">
</p>

```text
frontend/                  # Vanilla HTML/CSS/JS UI (no build step)
├── index.html
├── style.css
└── app.js

src/
├── main.py                # FastAPI app, lifespan, CORS, static mounts, router registration
├── state.py               # SessionState, models dict, temp-file cleanup, lazy get_tracker()
├── render.py              # GPU-native draw_mask(), palette caching, base64 overlay encoding
├── config.py              # Model/device configuration (sam_args, dino_args, deaot_args)
├── schemas.py             # Pydantic request models
└── routes/
    ├── detect.py          # POST /video, POST /detect/gdino, DELETE /detect/gdino/{tid}
    ├── segment.py         # POST /segment/sam/points, POST /segment/sam/boxes, DELETE /masks/{mask_id}
    └── track.py           # POST /track/stream, POST /track/stop, POST /track/restart, GET /track/download

inference/
├── sam_segmentor.py       # Hugging Face SAM wrapper
├── dino_detector.py       # Hugging Face Grounding-DINO wrapper
├── deaot_tracker.py       # DeAOT Tracker with model-level FP16 _autocast_context()
├── deaot_engine.py        # Memory management, propagation, and logit decoding
└── deaot_model.py         # Stateless R50-DeAOT-L network
```

**Frontend.** Collects point clicks and text prompts, batching them locally before sending a single request to the backend. Displays live SSE frames during tracking and provides one-click Stop, Resume/Add Objects, Restart, and MP4 download controls.

**Backend.** FastAPI serves both the static UI and the REST/SSE API. `src/state.py` manages session state and OS temp files, `src/render.py` handles GPU-native mask blending and overlays, and `src/routes/` splits endpoints cleanly by stage (`detect`, `segment`, `track`).

**Inference.** SAM and Grounding-DINO are wrapped via Hugging Face `transformers`. DeAOT (`inference/deaot_tracker.py`) is strictly lazy-loaded on first tracking run and encapsulates device-aware FP16 autocast (`_autocast_context`) for CUDA, MPS, and CPU fallback.

## Supported Models

| Component | Model | Purpose |
|---|---|---|
| **Segmentation** | SAM | Interactive point-based image segmentation |
| **Detection** | Grounding-DINO | Text-guided object detection |
| **Tracking** | R50-DeAOT-L | Video mask propagation and temporal tracking |

The refactored implementation intentionally supports a single DeAOT configuration rather than carrying the full AOT benchmark and training infrastructure. Only the inference components required by the selected tracker are retained.

## Getting Started

Segment-and-Track-Anything supports two deployment paths:

| Hardware | Recommended Deployment |
| :--- | :--- |
| **CPU** | Native Python installation |
| **NVIDIA GPU** | Docker with the prebuilt GHCR image |

> **Note:** The prebuilt Docker image is canonical GPU deployment. GPU users need not install any python dependencies manually

> **Zero-Friction Weight Management:** All model checkpoints (SAM, Grounding-DINO, and R50-DeAOT-L) are automatically fetched from Hugging Face Hub on first run. No manual `.pth` downloads or local path wrangling required.

---

### 1. CPU Installation

#### Step 1: Create and activate a virtual environment

```bash
uv venv
source .venv/bin/activate
```

#### Step 2: Install the dependencies

```bash
uv pip install -r requirements.txt
```

#### Step 3: Run the FastAPI server

```bash
python -m uvicorn src.main:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000 in your browser.

---

### 2. GPU Installation — Docker

Docker is the canonical GPU deployment method for this project, GPU users need not install any Python dependencies manually.

We provide a prebuilt GPU image through GitHub Container Registry (GHCR). The image includes the complete runtime.

#### Pull and Run the Prebuilt Image

GPU users can pull and start the prebuilt image directly:

```bash
docker compose -f docker-compose.ghcr.yml up
```

Docker Compose will pull the image from GHCR automatically if it is not already available locally.

#### Build from Docker Source

For development or when modifying the Docker image, you can build it locally:

```bash
docker compose up --build
```

The Docker Compose configuration starts the containerized application stack.

To stop the containers:

```bash
docker compose down
```

---

## Credits

This project builds upon the work of the authors of **Segment and Track Anything (SAM-Track)**, developed under the **ReLER Lab at Zhejiang University’s College of Computer Science and Technology**.

We gratefully acknowledge the contributions of:

**Yangming Cheng, Liulei Li, Yuanyou Xu, Xiaodi Li, Zongxin Yang, Wenguan Wang, and Yi Yang.**

For the original research and implementation, please refer to:

- **Paper:** *Segment and Track Anything*, Cheng et al., 2023
- **arXiv:** [arXiv:2305.06558](https://arxiv.org/abs/2305.06558)
- **Original repository:** [Segment and Track Anything](https://github.com/z-x-yang/Segment-and-Track-Anything)

The original work was supervised by **Yi Yang**, Qiu Shi Distinguished Professor at Zhejiang University, through the ReLER Lab.

---

## License

This project is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**.

See the [`LICENSE`](LICENSE) file for the full license text.

This project is a modified and refactored version of **Segment and Track Anything (SAM-Track)** and retains the original project's AGPL-3.0 licensing terms.

---

## Citation

If you use this project, please cite the original **Segment and Track Anything**
work on which this project is based:

```bibtex
@article{cheng2023segment,
  title={Segment and Track Anything},
  author={Cheng, Yangming and Li, Liulei and Xu, Yuanyou and Li, Xiaodi and Yang, Zongxin and Wang, Wenguan and Yang, Yi},
  journal={arXiv preprint arXiv:2305.06558},
  year={2023}
}
```
