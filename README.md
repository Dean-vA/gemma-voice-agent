# Gemma 4 E4B Voice Agent (audio-in → text-out)

A containerized, latency-instrumented conversational agent built on **Gemma 4 E4B**'s
native audio input. Speak → get a text reply. Built to **measure performance** on a
local **RTX 5090** as a stepping stone toward **humanoid-robot conversation**.

- **Two backends, env-switchable**: `vllm` (low TTFT, OpenAI-compatible server) and
  `transformers` (in-process reference/fallback).
- **Audio-native**: Gemma encodes the raw speech directly (perceives tone/intent),
  rather than a cascaded VAD→ASR→LLM pipeline. TTFT is the headline metric and is
  reported per turn.
- **Browser control panel** at `http://localhost:8000` that stands in for the robot:
  push-to-talk or continuous turn-taking (server-side VAD, barge-in), streamed
  reply, live latency.
- **Multi-turn** conversation memory (prior user audio + assistant text kept,
  trimmed to `MAX_HISTORY_TURNS`).

> The control panel calls the *same* gateway API the real robot will use, so it
> doubles as the robot's integration test.

## Prerequisites

- **Docker Desktop** with the **WSL2 backend + GPU support** enabled.
- Recent **NVIDIA driver** supporting **CUDA 12.8** (required for Blackwell/sm_120).
- A **Hugging Face token** with the **Gemma 4 license accepted** (the repos are gated):
  visit the model page, accept terms, then put the token in `.env`.

Verify GPU passthrough:

```bash
docker run --rm --gpus all pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime \
  python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.is_available())"
# -> NVIDIA GeForce RTX 5090 True
```

## Setup

```bash
cp .env.example .env
# edit .env: set HF_TOKEN, choose BACKEND (vllm | transformers), QUANT_MODE, etc.
```

## Run

**Low-latency path (vLLM + gateway):**

```bash
docker compose --profile vllm up --build
```

**Reference path (Transformers only, in-process):**

```bash
# set BACKEND=transformers in .env first
docker compose --profile transformers up --build
```

First start downloads the model into the `hf-cache` volume (multi-GB, one-time).
Then open the console:

```
http://localhost:8000
```

> Browser mic **and webcam** capture need a secure context — `localhost` qualifies,
> so no HTTPS setup is needed for local testing.

**Show the robot something (image input).** Gemma 4 E4B is multimodal, so the console
can attach a still image to a spoken turn. Click **📷** in the control bar, **📸 Snap**
a webcam frame, then hold-to-talk and ask about it (e.g. "what am I holding?"). The frame
is sent with that turn only. No extra setup — the vLLM server already accepts an image
alongside audio.

## Run on the BUas cluster (D2K stack)

`d2k-stack.yml` is the cluster version of `portainer-stack.yml`: the same three
services (vLLM, Kokoro, gateway), deployed as a stack in the Portainer environment
**Student apps (cluster)**. That environment turns a compose stack into workloads on
the Kubernetes cluster.

1. In Portainer, choose the environment *Student apps (cluster)* and add a stack named
   `gemma-george` from `d2k-stack.yml`.
2. Set `HF_TOKEN` in the stack's environment variables (never in Git).
3. Deploy, then open `http://<any node>:30730`. The first vLLM start takes about
   7 minutes (model download, then loading from the shared cache).

Things that differ from the Docker stack:

- **GPU slices, not cards.** Each service asks for GPU memory with the environment
  variable `BUAS_GPU_MEMORY` (MiB): 16 GiB for vLLM, 3 GiB for Kokoro, 4 GiB for the
  gateway. There is no `deploy.resources` block and no card number; the cluster picks
  the node with the most free GPU memory. vLLM sees only its slice, so
  `--gpu-memory-utilization=0.90` means 90 % of 16 GiB.
- **Service names carry a prefix.** A service name is shared by everyone who deploys
  to the cluster, so `vllm` became `gemma-llm` and `tts-kokoro` became `gemma-tts`.
  A name that another stack already uses makes the deploy fail with
  `DNS name "..." is already used`. The gateway finds the renamed services through
  `VLLM_BASE_URL` and `TTS_ENGINES`.
- **Images come from a registry.** They are pulled from `ghcr.io/dean-va/` by tag; the
  cluster cannot use local builds. After a rebuild, push a new tag and change it in
  the file.
- **The published port must be in 30000-32699.**
- **No health checks.** A service shows as running before its model has loaded; look
  at the service log for `Application startup complete`.
- The page is served over plain HTTP on a node port, which is not a secure context:
  the browser microphone and webcam need HTTPS or a tunnel to `localhost`
  (`kubectl port-forward -n apps svc/gemma-george-gemma-gateway-lb 8000:30730`).

## API (what the robot will call)

| Endpoint        | Purpose                                                            |
|-----------------|-------------------------------------------------------------------|
| `POST /chat`        | multipart `audio` (+ optional `session_id`, `instruction`, `image`, `max_new_tokens`, and the [visual fields](#several-images-vision-budget-and-video)) → `{reply, metrics}` |
| `POST /chat/stream` | same input → **SSE** token stream + final metrics                 |
| `POST /converse`    | `audio` (+ `session_id`, `instruction`, one `image`, `engine`) → **SSE** text + sentence-chunked TTS audio |
| `POST /transcribe`  | `audio` + `engine` (`gemma` \| `parakeet`) → `{text, ms}` (+ WER given `reference`) |
| `WS   /ws/converse` | continuous 16 kHz PCM mic stream in → turn events, text and TTS audio out |
| `POST /reset`       | clear a session's history                                         |
| `GET  /health`      | backend, quant mode, GPU, VRAM                                    |

Example:

```bash
curl -F audio=@samples/hello.wav -F session_id=demo http://localhost:8000/chat
```

`max_new_tokens` (optional, `/chat` and `/chat/stream`) sets the reply budget for
that one request, clamped to 1..1024. Without it the `MAX_NEW_TOKENS` setting (256)
applies, so voice replies and their latency are unchanged. Use it for long
structured output, e.g. a JSON scene description of a crowded image:

```bash
curl -F audio=@silence.wav -F llm_input=audio -F max_new_tokens=800 \
     -F image=@crowd.jpg -F instruction="Describe each person as JSON." \
     http://localhost:8000/chat
```

### Several images, vision budget and video

`/chat` and `/chat/stream` take more visual input than one still, for scene
understanding over time. All fields are optional; a request without them behaves
exactly as before (one `image` still goes in the same way). `/converse` and the voice
loop are unchanged.

| Field | What it does |
|---|---|
| `image` (repeated) | up to 32 images, put in the prompt in the order sent |
| `image_labels` | JSON list, one short string (≤ 64 chars) per image, put as text right before it, e.g. `["-2.5s", "now"]` |
| `max_soft_tokens` | vision budget of every image in the request: 70, 140, 280 (server default), 560 or 1120 soft tokens. Fewer = faster and coarser |
| `video` | one video file (mp4/webm), or up to 32 JPEG frames (repeat the field) |
| `video_fps` | frame rate of JPEG frames (default 1), used for the timestamps Gemma sees |

The prompt is: instruction, then each label + image, then the video, then the audio
(or transcript) last. Gemma 4 has no video tower: vLLM cuts a video into
timestamped frames at 70 soft tokens each (at most 32), so labelled images and a
video reach the model the same way. `max_soft_tokens` goes to vLLM per request as
`mm_processor_kwargs`, and JPEG frames as a `video/jpeg` data URL with
`media_io_kwargs` for the fps. `max_soft_tokens` and `video` need `BACKEND=vllm`;
the Transformers backend takes several labelled images only.

Mind the context (`--max-model-len 8192`): each image costs its budget plus ~2
tokens, so 32 images at 280 (about 9000 tokens) don't fit; 32 at 70 (about 2300)
do. A request that doesn't fit gets a 400 from `/chat`.

```bash
curl -F audio=@silence.wav -F llm_input=audio -F max_soft_tokens=140 \
     -F image=@t-5.jpg -F image=@t-2.5.jpg -F image=@t0.jpg \
     -F 'image_labels=["-5s", "-2.5s", "now"]' \
     -F instruction="What did the audience do over these five seconds?" \
     http://localhost:8000/chat
```

### Streamed voice loop (`/ws/converse`)

The **Continuous** toggle streams the mic to the gateway, which does the turn-taking
itself — the same split as the Reachy Mini conversation app and its
`huggingface/speech-to-speech` server, so a robot only has to stream audio:

- **Silero VAD** (32 ms chunks) finds speech; a 500 ms pre-roll keeps the first word.
- **Smart Turn v3** judges whether a pause really ends the turn. The reply is
  prepared straight away but held for a grace period: `REOPEN_MS` (800 ms) when the
  turn sounds complete, `SMART_TURN_MAX_WAIT_MS` (2 s) when it doesn't. Speech
  resuming before the reply is released continues the same turn.
- **Barge-in**: once the reply has started, talking over it cancels generation and
  stops playback. It relies on the client's echo cancellation; set
  `VAD_BARGE_IN=false` if the robot hears itself.
- Utterances with less than `VAD_MIN_SPEECH_MS` (384 ms) of speech are ignored, as
  upstream — lower it if short answers like "yes" get dropped.

Both models run on CPU (onnxruntime), so they take no VRAM. The message protocol is
documented at the top of `app/realtime.py`. To exercise it without a microphone:

```bash
pip install websockets soundfile librosa
python scripts/ws_client.py samples/hello.wav                 # one turn
python scripts/ws_client.py a.wav b.wav --barge-in            # talk over the reply
```

Tests for the segmentation logic: `pip install pytest && pytest tests`.

### Transcription engines (Gemma vs Parakeet)

Gemma answers from the raw audio; the *transcript* shown in the console is a
separate pass. Two engines can produce it, selectable in the UI (or with
`asr_engine` on the API, default `ASR_ENGINE`):

- `gemma` — a second call to the LLM asking for a verbatim transcript.
- `parakeet` — Parakeet TDT 0.6b v3 through `nano-parakeet`, loaded in the gateway
  (the default STT of the Reachy Mini backend). Uses some VRAM; `PARAKEET=false`
  skips loading it.

To compare them on your own voice, switch the console to **ASR eval** (the tab
next to Conversation): hold the talk button and read each test sentence aloud.
Every clip is saved to `samples/asr/` and transcribed by both engines, with its
word error rate and latency. For repeated timings and a CSV:

```bash
pip install requests
python scripts/asr_eval.py --runs 5
```

With Continuous on, eval mode is hands-free: read the sentence and the same
server-side VAD cuts the clip and moves to the next one.

The test sentences live in `web/asr-script.js`. `POST /transcribe` (`audio`, `engine`,
optional `reference`) is the endpoint both use.

### Cascade mode and time to first speech

By default Gemma answers from the audio itself. The **🧠 hears audio / reads
transcript** selector (or `llm_input=transcript` on the API, default `LLM_INPUT`)
switches to a cascade: Parakeet transcribes the turn and Gemma answers from that
text, with no audio in the prompt.

To compare the two on time to first speech, open the **Speech latency** tab: it
replays the clips recorded in ASR eval through `/converse` with Gemma hearing
the audio and with Gemma reading a transcript (written by Parakeet, by Gemma, or
both side by side; pick with the selector or `--asr-engines`) and reports, per clip and overall, how long until the first
spoken sentence is ready (with ASR, LLM first token and first-sentence TTS
broken out). The same as a script, with a CSV:

```bash
python scripts/speech_latency_eval.py
```

Repeat runs of one clip hit vLLM's prompt cache and look faster than a fresh
utterance, so the default is one run per clip.

## Benchmark

Put 16 kHz mono WAVs in `samples/` (see `samples/README.md`), then:

```bash
pip install requests
python scripts/benchmark.py --iterations 20
```

Outputs p50/p95 **TTFT** and **tokens/sec** — compare `vllm` vs `transformers` by
switching `BACKEND` and re-running.

## Configuration (`.env`)

| Var | Meaning |
|-----|---------|
| `BACKEND` | `vllm` or `transformers` |
| `MODEL_ID` / `QAT_MODEL_ID` | base checkpoint / QAT w4a16 checkpoint |
| `QUANT_MODE` | transformers backend: `qat` \| `bnb4` \| `bf16` |
| `MAX_AUDIO_SECONDS` | per-clip cap (model limit is 30 s) |
| `MAX_HISTORY_TURNS` | conversation memory depth |
| `MAX_NEW_TOKENS` | reply length cap (default 256; `/chat` and `/chat/stream` can override per request, up to 1024) |
| `SYSTEM_PROMPT` | keep short + stable to maximize prefix-cache hits |
| `VAD_*`, `SMART_TURN*`, `REOPEN_MS` | streamed-loop turn detection (see `.env.example`) |
| `ASR_ENGINE`, `PARAKEET*` | transcript engine and whether Parakeet is loaded |
| `LLM_INPUT` | `audio` (Gemma hears the speech) or `transcript` (cascade via Parakeet) |

## Notes & known caveats

- **Attention backend**: Gemma 4's mixed head dims (256 local / 512 global) disable
  FlashAttention-2; check the vLLM logs for the active kernel and confirm prefix
  caching is hitting the stable system prompt.
- **Exact ids/classes**: the QAT repo id (`QAT_MODEL_ID`) and the Transformers model
  class are resolved at runtime with fallbacks; adjust `.env` if the published id
  differs.
- **If audio-native TTFT is too high for the robot**, the next step is a cascaded
  streaming pipeline (VAD → streaming ASR → text LLM → TTS). The gateway, sessions,
  and metrics here are reusable for it.
```
