# CausalStream AI Service

Hướng dẫn cài mới trên **macOS / Windows**: [PORTABLE_SETUP.md](PORTABLE_SETUP.md).

FastAPI inference service with a deterministic Demo provider, three selectable local model pipelines, and an optional OpenAI provider. This directory is an independent repository. The Backend connects to it; browsers should connect only to the Backend.

## Chọn model theo phiên

`GET /v1/models` and `GET /internal/v1/models` list three local model IDs: `full075`, `scratch110k`, and `causal_edge_live`. Each item reports installed status, sample count, capture interval, inference window, and output types. `POST /internal/v1/sessions` accepts `model_id` for a LIVE session. The first session loads its checkpoint; sessions using the same model share it. A different model returns `MODEL_BUSY` (409) until all LIVE sessions using the current model have ended. Inference calls are serialized within this single AI worker. Run Uvicorn with **one worker** to preserve the one-model guarantee.

The optional YOLOX person detector is not a separate selectable model. Demo does not need checkpoints and remains available even while a real model is selected.

Full075 and Scratch110k checkpoint files are local assets, excluded from Git. Obtain them from the project owner and place them at the paths in [MODEL_ASSETS.json](MODEL_ASSETS.json). Causal Edge has a verified public weight download described in [CAUSAL_EDGE_INTEGRATION.md](CAUSAL_EDGE_INTEGRATION.md). Verify copied files with `python scripts/verify_model_assets.py all` (or one of `full075`, `scratch110k`). The Full075 export contains many tokenizer/config files; its `full-manifest.json` validates all of them when the model loads. Missing assets appear as `available: false`; the service still starts in Mock/Demo mode.

The model catalog does not synthesize Accuracy/F1 for models without verified measurements. The AI service periodically expires inactive in-memory sessions and exposes their IDs to the Backend through `/internal/v1/sessions/active` for reconciliation.

### Windows PowerShell

From this AI repository, install Python 3.11 and run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[real,dev,edge]"
Copy-Item .env.example .env
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001 --workers 1
```

`full075` chooses CUDA when available or CPU on Windows; CPU needs substantial memory. `scratch110k` chooses CUDA or CPU by default and can be overridden with `SCRATCH110K_DEVICE`. On the measured MacBook M4 Pro, Scratch110k CPU was faster than MPS, so `auto` chooses CPU on macOS; `SCRATCH110K_DEVICE=mps` is available for your own benchmark.

## Causal Edge Live

The `causal_edge_live` option integrates [causal-edge-live-caption Live v2.0.0](https://github.com/cat1454/causal-edge-live-caption/releases/tag/live-v2.0.0) into the existing frame WebSocket. It detects people on incoming frames, produces per-person captions and 15-second scene summaries, and generates final action events when the session ends. Bounding boxes cover all detected people; `CAUSAL_EDGE_MAX_TRACKS` limits only deeper per-person analysis. Setup and the earlier adapter's Mac M4 measurements are in [CAUSAL_EDGE_INTEGRATION.md](CAUSAL_EDGE_INTEGRATION.md).

### Parallel review lane (live)

For non-exclusive live `causal_edge_live` sessions, a background review lane re-analyses completed windows on a single shared worker thread while keeping live frame processing strictly causal and non-blocking. Configure window length with `CAUSAL_EDGE_REVIEW_WINDOW_SECONDS` (default `60`; allowed: `0` to disable, or `15`..`120` in 15-second steps) and lookahead with `CAUSAL_EDGE_REVIEW_LOOKAHEAD_SECONDS` (default `10`; range `0`..`30`). Reviewed `action_event` and 15-second `scene_caption` (`source: "window_review_v1"`) events are drained onto subsequent live frames or flushed on session finalize; exclusive video-file sessions keep the original `flush_stream` flow.

## Mock mode

Requirements: Python 3.11+. From this directory:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
cp .env.example .env
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

Health endpoints: `/healthz` and `/readyz`. API documentation: `http://127.0.0.1:8001/docs`.

## OpenAI vision mode

The optional OpenAI provider serves legacy LIVE requests that omit `model_id` when `INFERENCE_PROVIDER=openai`. The model picker uses local checkpoints. OpenAI mode checks motion on small grayscale snapshots sampled at most twice per second. When motion starts, it collects a 12-second event window and sends up to 12 snapshots in timestamp order to the OpenAI Responses API for one scene summary in Vietnamese. If `PERSON_DETECTOR_PATH` is enabled, person boxes are still streamed as observations. The summary describes the whole scene.

From this directory, install the service dependencies and set these values in `.env`:

```dotenv
INFERENCE_PROVIDER=openai
OPENAI_API_KEY=your-api-key
OPENAI_MODEL=gpt-6.1-sol
MODEL_VERSION=openai:gpt-6.1-sol
```

Keep `OPENAI_API_KEY` only in the AI service's `.env`; the frontend and Backend do not need the key. Start the service with the same Uvicorn command shown above, then start the Backend and frontend. LIVE video frames are sent from the AI service to OpenAI for captioning.

To use the local Full075 model instead, keep `INFERENCE_PROVIDER=real` and configure `MODEL_CHECKPOINT_PATH` as described below.

## Scratch110k mode

The `scratch110k` provider runs the from-scratch Conv3D Transformer architecture from
[`TuanNguyenDUT/AI`](https://github.com/TuanNguyenDUT/AI). It keeps a causal four-second
window and selects 16 distinct frames for each caption. The frontend automatically captures
at 250 ms while a Scratch110k session is active; Full075 keeps its existing four-frame flow.

Place the checkpoint and vocabulary outside source control. The model picker uses the default paths automatically; the following `.env` values allow legacy requests and custom paths:

```dotenv
INFERENCE_PROVIDER=scratch110k
SCRATCH110K_CHECKPOINT_PATH=models/scratch110k/cap_110k_best.pt
SCRATCH110K_VOCAB_PATH=models/scratch110k/vocab_40k.json
SCRATCH110K_DEVICE=auto
SCRATCH110K_WINDOW_MS=4000
SCRATCH110K_INTERVAL_MS=4000
```

`SCRATCH110K_DEVICE` accepts `auto`, `cpu`, `cuda`, or `mps`. With
`PERSON_DETECTOR_PATH` enabled, CausalStream uses its existing YOLOX/ByteTrack observations
and supplies a tracked crop from each of the 16 frames. Without it, the model captions the
whole scene. The checkpoint is local data and is ignored by Git.

## Real model on macOS

The checkpoint is **not part of this repository**. Obtain it separately under the applicable model notice, then place the complete export (including `full-manifest.json` and `model.safetensors`) in `PBL6_Full075_Test_077/model075/`. See [MACOS_RUNTIME.md](MACOS_RUNTIME.md) for the MPS setup and startup command. The runtime checks the export manifest before loading it. Do not add the checkpoint, tar bundle, demo videos or inference results to Git.

The real provider generates scene captions when person detection is disabled. With `PERSON_DETECTOR_PATH` set, the PersonStream075 YOLOX detector and pinned ByteTrack/appearance guard track people. The service uses PersonStream075's four-frame `target_detail_grid`, geometry screen and `TargetDetailProcessor` instruction with the existing verified Full075 weights. One observed track is captioned at a time; eligible tracks rotate. Captions carry `subject_track_id`/`subject_generation`. Backend relays observations before the caption result and stores captions as `EMIT`. See [MACOS_RUNTIME.md](MACOS_RUNTIME.md). This integrates selected package components into the existing streaming protocol, not its complete `PersonSession` queue or `person-stream/0.1` wire contract. A box does not establish caption accuracy or physical identity across lost tracks. The model does not infer `REVISE`, `WITHDRAW` or a decision confidence score.

## Verify

```bash
INFERENCE_PROVIDER=mock PERSON_DETECTOR_PATH= python -m pytest -q
python -m ruff check app tests
```

The included Dockerfile installs mock service dependencies only. Real inference requires the separately supplied checkpoints and `.[real]` dependencies.
