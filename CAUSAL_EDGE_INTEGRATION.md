# Causal Edge Live integration

Source: [cat1454/causal-edge-live-caption](https://github.com/cat1454/causal-edge-live-caption), Live v2.0.0 commit `61d804533488dcd99f5d538f0cb1f6bd6c68d836` (Apache-2.0). The vendored runtime source is under `vendor/causal_edge_live_caption/` with its LICENSE. The AI Service calls `LivePerPersonPipeline.step_frame()` with separate state per session. On MPS, preprocessing and small heads/text decoders use CPU while D-FINE-M and CLIP run on MPS. Live v2 still needs an MPS runtime benchmark.

## Setup

From `product/ai`, use Python 3.11 and install `python -m pip install -e '.[real,edge,dev]'`. On Windows PowerShell use `python -m pip install -e ".[real,edge,dev]"`. Download the six Live v2 checkpoints (203.60 MB), with SHA-256 verification:

```bash
cd vendor/causal_edge_live_caption
python -m scripts.download_weights --preset live
python -m scripts.download_weights --preset live --verify-only
cd ../..
```

The downloaded `.pt` files stay on the AI host and are ignored by Git. First use also downloads pinned D-FINE-M, CLIP ViT-L/14, and ViTPose+ files from Hugging Face into the local cache; allow several GB plus runtime memory. Set `CAUSAL_EDGE_DEVICE=auto` and `CAUSAL_EDGE_MAX_TRACKS=4` in `.env`, or leave their defaults. `auto` chooses MPS on Apple Silicon, CUDA if available, otherwise CPU. Start **one** AI worker: `python -m uvicorn app.main:app --host 127.0.0.1 --port 8001 --workers 1`. Choose **Causal Edge Live v2** before starting Video or Live analysis.

`CAUSAL_EDGE_USE_SAHI=false` keeps one detector view per incoming frame. Set it to `true` to enable the upstream 2×2 small-person detection path; this costs additional inference time. The repository's SAHI benchmark does not describe the default configuration here.

After the Hugging Face files have been cached, the AI service can run without a Hugging Face connection by setting `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` in its environment.

Its own D-FINE-M and CausalByteTracker provide bounding boxes; `PERSON_DETECTOR_PATH` is not used for this model. Other models can still use the existing detector. Only one selectable pipeline can be loaded at a time, and each session has its own tracker and causal history. Switching models waits until all LIVE sessions of the current model end.

## Data flow

Frontend sends JPEG frames at 250 ms intervals to Backend over WebSocket. Backend forwards each frame to AI. AI returns an `observation` with normalized bounding boxes for all detected people and attributes for up to `CAUSAL_EDGE_MAX_TRACKS` active tracks, zero or more `analysis_event` messages (`person_caption`, `scene_caption`), then `no_event` to acknowledge the frame. A 1 Hz recognition tick runs inside AI. Every completed 15-second window with recognized actions emits a `scene_caption` containing the v2 scene summary and structured people/actions. On session completion, R4/C2 generates `action_event` records and the final partial-window summary. Backend stores the summary on each analysis window; Frontend displays it under “Cụm 15 giây”. Apply Backend migration `0015_edge_scene_summaries` before running this version. Empty windows remain without summary.

## Historical Mac M4 Pro measurement (pre-v2 adapter)

Measured with the old commit `27ce81a` on 5 Dec 2026 with the first 6–8 seconds of `product/input/Metric/video1.mp4`, resized to 640×360 at 4 fps. These figures do not measure Live v2 and are not accuracy scores or guaranteed throughput:

| Trial | Video analyzed | Wall time | Notes |
| --- | ---: | ---: | --- |
| Core R1–R4/C2, CPU | 8 s | 15.47 s | Excludes C1 scene and C1-Person caption decoders |
| Core R1–R4/C2, MPS | 8 s | 22.97 s | Small heads were slower on MPS |
| Full demo, CPU | ~8 s | ~26.73 s | Full source pipeline |
| Full demo, MPS | 6 s | 39.13 s | C1 decoding was slow on MPS |
| Full demo, hybrid MPS/CPU, 2 detailed tracks | 6 s | 9.34 s | Includes first-pass warmup |
| Full demo, hybrid MPS/CPU, 4 detailed tracks | 6 s | 10.57 s | Includes first-pass warmup; current default |

The adapter was exercised on this Mac through the AI session HTTP and WebSocket endpoints using five JPEG frames from the same video. It returned person boxes, person and scene captions, frame acknowledgements, and five final action events. A full browser-to-Backend-to-AI trial on camera has not been measured yet. In this video, the generated scene caption appeared inconsistent with the visible scene; captions need human review before being treated as reliable descriptions. The video player may pause while waiting for AI because processing can be slower than 4 fps.

In the five-frame 4-track MPS trial, process peak resident memory was about 1.73 GB. PyTorch reported about 1.29 GB allocated to tensors on MPS and 2.39 GB allocated by the MPS driver. These are process/GPU measurements for this sample, not a system-wide memory ceiling.

For the corresponding five-frame CPU trial, process peak resident memory was about 3.06 GB (10.95 seconds wall time including model loading). The MPS and CPU memory figures represent different allocators and should not be added together or treated as comparable total-system usage.

A separate adapter check processed 24 consecutive frames at the intended 250 ms cadence (6 seconds of video) without errors. It detected 11.7 people per frame on average, emitted 12 person captions, 2 scene captions, and 6 final action events. Total wall time was 12.67 seconds **including model loading**; the slowest individual frame took 1.67 seconds.
