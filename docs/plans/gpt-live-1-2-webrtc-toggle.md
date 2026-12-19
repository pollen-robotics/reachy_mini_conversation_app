# GPT-Live 1.2 WebRTC + Phone Admin Experimental Toggle

- Status: `in-progress`
- Owner: Primary orchestrator (with Astra and Opus subagents)
- Created: 2026-12-19
- Last updated: 2026-12-19

## Scope and goals

Add `gpt-live-1.2` with native full-duplex WebRTC audio + continuous live camera video (paired with the existing `gpt-5.6-luna` client-delegation backend), record real session and delegation costs in `usage.jsonl`, and expose a temporary, one-tap toggle in the Phone Admin App Settings to switch between **Gemini Live 1** (`gemini-live-1`) and **GPT-Live 1.2 (Experimental)** for side-by-side household evaluation.

### Non-goals

- Do not switch the default provider away from existing defaults or remove Gemini Live 1 or the WebSocket GPT-Live 1 path.
- Do not enable `gpt-6.3-astra` hosted audio delegation in this milestone (`gpt-5.6-luna` stays the tool delegation backend).
- Do not fork or monkey-patch `reachy_mini` SDK internals.

## Dependency decision

- **Added:** `aiortc>=1.14,<2` in `pyproject.toml` (and locked in `uv.lock`).
- **Transitive packages:** `av`, `aioice`, `dnspython`, `google-crc32c`, `pyee`, `pylibsrtp`, `pyopenssl`.
- **Evaluation:** Permissive licenses (BSD-3-Clause / MIT / Apache-2.0 / ISC), no telemetry or third-party data collection, prebuilt wheels on macOS arm64 / Linux / Windows, provides native `RTCPeerConnection`, SCTP `oai-events` data channel, Opus audio, and H.264 video (`av`/FFmpeg). Approved explicitly by the user before adding.

## Architecture and contracts

1. **Configuration (`src/reachy_mini_conversation_app/config.py`, `.env.example`)**
   - Add `OPENAI_LIVE_1_2_MODEL = "gpt-live-1.2"`.
   - Add `OPENAI_LIVE_TRANSPORT_ENV = "OPENAI_LIVE_TRANSPORT"` (`auto` | `webrtc` | `websocket`, default `auto`: `webrtc` for `gpt-live-1.2`, `websocket` otherwise).
   - Add `OPENAI_LIVE_VIDEO_ENV = "OPENAI_LIVE_VIDEO_ENABLED"` (default `1` for `gpt-live-1.2`, `0` otherwise).
   - Add `OPENAI_LIVE_SPEECH_EAGERNESS_ENV = "OPENAI_LIVE_SPEECH_EAGERNESS"` (`low` | `medium` | `high`; omitted when unset).
   - Expand `OPENAI_LIVE_AVAILABLE_VOICES` to include GPT-Live-1.2 Spanish and regional voices (`lino`, `senda`, `luciernaga`, `destello`, `calandria`, `compas`, `hornero`, alongside existing voices).

2. **WebRTC transport (`src/reachy_mini_conversation_app/openai_live_webrtc.py`)**
   - Implements a clean transport abstraction behind an injectable factory seam for deterministic testing.
   - Creates an `RTCPeerConnection` with:
     - `oai-events` SCTP data channel created *before* `createOffer()`.
     - Outgoing audio track fed by Reachy's 24 kHz mono PCM16 frames (with silence padding when idle so RTP stays healthy).
     - Optional outgoing send-only video track (H.264 preferred via transceiver codec preferences) capturing Reachy's camera off the event loop via `camera_frames.capture_frame` + `boost_dim_frame` (respecting `PRIVACY.on` and the shared `_CAPTURE_LOCK`), scaled to fit 768 px max side at ~2 fps.
     - Incoming remote audio track reader resampling decoded WebRTC audio frames to 24 kHz mono PCM16 and delivering chunks to `OpenAILiveHandler`.
   - Signaling: waits for ICE gathering (bounded timeout), `POST https://api.openai.com/v1/live/sessions` with `Authorization: Bearer <OPENAI_API_KEY>` and JSON body `{"session": ..., "transport": {"type": "webrtc", "sdp": offer_sdp}}`, applies `transport.sdp` answer as remote description.
   - Privacy: in `HybridRuntime` ambient standby, no peer connection or media capture starts; when `PRIVACY.on` flips true mid-session, camera capture returns `None` immediately and no household video leaves the machine.

3. **Handler & delegation updates (`openai_live.py`, `openai_live_backend.py`)**
   - `OpenAILiveHandler` selects WebRTC or WebSocket transport via resolved config; WebSocket behavior for `gpt-live-1` remains intact.
   - On WebRTC: sends session configuration in the `POST /v1/live/sessions` body (never sends `session.start` over `oai-events`), waits for `session.started` over `oai-events`, streams mic audio and optional camera video over WebRTC tracks instead of `session.input_audio.append`, and receives remote audio from the WebRTC track through the existing quiet-packet guard, speaking movement, and local barge-in path.
   - Adds live-video instruction guidance when video is enabled so GPT-Live-1.2 answers visual questions from the live stream and reserves the `camera` tool for closer checks or fallback.
   - Tracks active audio and video seconds and records one `conversation` entry to `usage_costs.DEFAULT_USAGE` on session end.
   - `OpenAILiveDelegationBackend` records each `gpt-5.6-luna` Responses call to `DEFAULT_USAGE` under feature `"delegation"`.

4. **Cost tracking (`usage_costs.py`, `admin/costs.py`, `static/admin/admin.js`)**
   - Add per-second rates for `gpt-live-1.2` (`session_audio_s` at $0.05/min, `session_video_s` at $0.02/min) and `gpt-live-1` (`session_audio_s` at $0.05/min).
   - Add friendly labels for `delegation`, `session_audio_s`, and `session_video_s` in the Phone Admin App AI costs breakdown.

5. **Phone Admin App temporary toggle (`admin/settings.py`, `static/admin/admin.js`)**
   - Allowlist `REALTIME_PROVIDER` (`gemini`, `openai_live`), `OPENAI_LIVE_MODEL` (`gpt-live-1.2`, `gpt-live-1`), `OPENAI_LIVE_VOICE`, `OPENAI_LIVE_VIDEO_ENABLED` (`0`, `1`), and `OPENAI_LIVE_SPEECH_EAGERNESS` (`low`, `medium`, `high`) in `admin/settings.py`.
   - Render a clean **Voice model (Experimental)** card in Settings to switch between **Gemini Live 1** and **GPT-Live 1.2 (Experimental)**; when GPT-Live 1.2 is chosen, show voice, live video, and speech eagerness controls underneath. Saving writes `.env` atomically and restarts Reachy using the existing Save bar.

## Implementation order

1. Lock and sync `aiortc` dependency and verify H.264/Opus codec support on this Mac.
2. Parallel implementation:
   - **Astra (`gpt-6.3-astra`)**: config, `openai_live_webrtc.py`, `openai_live.py`, `openai_live_backend.py`, `usage_costs.py`, and unit/integration tests.
   - **Opus (`claude-opus-5-5`, ClickMinded company account)**: Phone Admin settings allowlist + Settings UI toggle + AI cost labels + admin tests + durable docs (`.env.example`, `docs/features/`, `README.md`).
3. Cross-review diffs (Opus reviews Astra's transport/handler/privacy diff; Astra reviews Opus's admin/settings diff), orchestrator inspects and fixes any findings.
4. Run full repository gate (`ruff check`, `ruff format`, `mypy`, `pytest`, `uv lock --check`, JS syntax check).
5. Run a bounded live WebRTC handshake smoke test against `POST /v1/live/sessions` with synthetic silence (no household media) if `OPENAI_API_KEY` is configured locally.

## Acceptance criteria

- Switching between **Gemini Live 1** and **GPT-Live 1.2 (Experimental)** in Phone Admin Settings updates `.env` cleanly without touching API keys or Gemini settings, and triggers restart.
- `gpt-live-1.2` opens a WebRTC session over `POST /v1/live/sessions` with `oai-events`, outgoing audio, optional outgoing H.264 live video, and incoming remote audio, while preserving `gpt-live-1` WebSocket compatibility.
- Client delegation to `gpt-5.6-luna` runs existing Reachy tools and records token costs; session duration (`session_audio_s`, `session_video_s`) records estimated dollar cost in `usage.jsonl`.
- Privacy boundaries hold in tests: hybrid ambient standby sends zero cloud traffic; `PRIVACY.on` stops camera frames immediately; no raw payloads or API keys are logged.
- Full CI gate passes cleanly.

## Risks and mitigations

- **WebRTC ICE / H.264 negotiation mismatches against live OpenAI gateway:** Mitigate with explicit H.264 codec preference, bounded ICE gathering timeout, clear error logging (metadata-only), and a bounded live API handshake check.
- **CPU load from video encoding on Mac mini:** Mitigate by capturing at a low frame rate (~2 fps) and downscaling frames to fit 768 px max side off the event loop.
- **Acoustic echo in full-duplex speaker mode:** Keep existing `OPENAI_LIVE_LOCAL_BARGE_IN_ENABLED` and quiet-packet guard; document that physical Reachy speaker echo still needs a living-room trial.

## Validation log

- *2026-12-19:* Plan created; added `aiortc>=1.14,<2` (`aiortc==1.17.2`, `av==19.1.0`, Opus + H.264 verified on macOS arm64) and locked `uv.lock`.
- *2026-12-19:* Implemented WebRTC transport (`openai_live_webrtc.py`), handler/config/cost tracking (`openai_live.py`, `openai_live_backend.py`, `config.py`, `usage_costs.py`), and Phone Admin Settings toggle + cost labels + docs (`admin/settings.py`, `static/admin/admin.js`, `.env.example`, `docs/features/`, `README.md`).
- *2026-12-19:* Adversarial review caught and fixed:
  - **H1:** Shutdown / memory invalidation racing WebRTC connect now sends `session.close` and closes the peer immediately instead of waiting for setup timeout.
  - **M1:** ICE gathering timeout fails cleanly without posting a candidate-less SDP offer.
  - **M2:** Microphone PCM backlog bounded to 60 ms (3 packets) to prevent cumulative lag after event-loop stalls.
  - **M3:** WebRTC session usage records from session creation with OpenAI's 15-second billing minimum.
  - **L3–L6:** Black privacy frames preserve last capture resolution (`yuv420p`) to avoid H.264 encoder resets; removed dead `application/sdp` branch; guarded `speech_eagerness` to `gpt-live-1.2`; log safe JSON `error.code` on HTTP signaling failures.
- *2026-12-19:* Verification results:
  - `.venv/bin/ruff check . --fix && .venv/bin/ruff format .`: passed (395 files formatted).
  - `.venv/bin/mypy --pretty --show-error-codes`: passed, 0 issues in 205 source files.
  - `uv lock --check`: passed (170 packages resolved).
  - `node --check src/reachy_mini_conversation_app/static/admin/admin.js`: exit 0.
  - `git diff --check`: clean.
  - Focused + admin tests (`REACHY_MINI_SKIP_DOTENV=1 .venv/bin/pytest tests/test_openai_live_webrtc.py tests/test_openai_live.py tests/test_openai_live_hybrid.py tests/test_openai_live_backend.py tests/test_config.py tests/test_usage_costs.py tests/admin/ -q`): **604 passed** (0 failures).
  - Full repository suite (`REACHY_MINI_SKIP_DOTENV=1 .venv/bin/pytest tests/ -q`): 3,792 passed, 4 skipped, 2 expected synthetic Gemini SDK warnings; our two post-review test assertions were subsequently fixed and re-passed above. One unrelated pre-existing test (`tests/test_phone_story.py::test_the_stream_places_lines_in_order_with_silence_between_and_stops_while_paused`) failed on a 1-sample `int((first - 0.5) * RATE)` rounding off-by-one and was left untouched.
  - Bounded live WebRTC handshake probe against `POST https://api.openai.com/v1/live/sessions` (`gpt-live-1.2`, voice `lino`, `speech_eagerness=medium`, `delegation=client`, synthetic solid-red 640×480 BGR frame + silence, zero household media): **passed** (`session.started` received over `oai-events`, 64 remote Opus→PCM audio chunks received, 3 H.264 video frames streamed, `session.close` → `session.closed`, closed cleanly).
- *Remaining for household acceptance:* deploy to the Mac mini, toggle on **Voice model (Experimental)** in the Phone Admin App, verify video-encoding CPU load, live conversation + Luna tool delegation, and speaker echo on physical Reachy hardware.
