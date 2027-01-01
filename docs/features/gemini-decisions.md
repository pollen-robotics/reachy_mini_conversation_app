# Feature: Gemini Decision 2 multimodal judgments

- Status: `in-progress` (built and tested with fakes; live smoke-tested on text, image, audio, and 2 s MP4 video; not yet played on the robot)
- Last updated: 2026-12-15
- Related: [games.md](games.md), [big-brain.md](big-brain.md), [usage-costs.md](usage-costs.md), [voice-recognition.md](voice-recognition.md)

## Overview

`gemini-decision-2` (Google's `v1beta/decisions` REST endpoint) answers bounded `noul` (yes/no), `choice`, and `score` questions over text, images, audio, and video with zero output tokens ($0.10 / 1M input tokens across all modalities).

Live benchmarks (`scripts/benchmark_decisions.py`, 2026-12-08) showed TypeSafe Jev remains faster and cheaper on warm text and single-image polling (~148–186 ms median vs. 237–663 ms for Gemini Decision 2), so single-frame games (`Color Hunt`, `Treasure Hunt`, static `Simón Dice`) and `web_pictures.py` stay on Jev. Gemini Decision 2 is used specifically where **audio or video** unlocks behavior Jev cannot perform:

1. **Action & Sound Simón Dice (`games/simon_says.py`):** 18 motion actions (`jump`, `spin`, `clap`, `wave`, `march`, `dance`, `stomp`, `flap`, `shake_head`, `nod`, `tiptoe`, `swim`, `wiggle`, `frog`, `kiss`, `pat_head`, `rub_belly`, `peekaboo`) judged from 2 s MP4 camera clips, and 18 sound actions (`roar`, `bark`, `meow`, `moo`, `duck`, `pig`, `sheep`, `chicken`, `snake`, `bee`, `blow`, `train`, `car`, `sneeze`, `snore`, `shh`, `laugh`, `whisper`) judged from 2.5 s room-audio WAV clips. Static poses stay on Jev.
2. **Freeze Dance / Estatuas Musicales (`games/freeze_dance.py`):** 5-round kids' game where Reachy dances and plays music (with party lights), cuts it suddenly with icy-blue lights, and sends a 2.0 s MP4 clip to check whether anyone wiggled.
3. **Big Brain direct raw-audio answer judging (`games/big_brain_judge.py`, `games/big_brain.py`):** When `decisions` and `recent_audio` are wired, spoken answers listen with `cloud=False` (skipping cloud ASR latency) and send the last 6 s of room audio straight to Gemini Decision 2; falls back to text matching + Jev on error.
4. **Multimodal addressee check (`addressee_check.py`, `main.py`):** `GeminiAddresseeCheck` evaluates text + last 5 s of room audio + a low-res camera frame in one pass (`to_reachy`, `tv_or_background`, `wrapping_up`) to close active sessions early when people talk among themselves, only the TV is speaking, or the exchange is wrapping up. Preferred over OpenAI `AddresseeCheck` when `GEMINI_API_KEY` is set.
5. **Multimodal activation pre-router (`activation_router.py`, `hybrid_runtime.py`, `gemini_live.py`):** Runs once per wake request that may open a cloud session (`ACTIVATION_ROUTER_ENABLED=1`, 0.8 s timeout, never in ambient mode). It starts from the fast transcript while the request clip is transcribed and Gemini Live connects (`HYBRID_EARLY_CONNECT_ENABLED=1`), so it adds no wait; on 2026-12-09 it ran before connecting and added 0.6–0.8 s to every answer. It works over request text + last 4 s of room audio to pre-load a matching skill's `skill_help` instructions/schema (saving a 1–2 s round-trip), flag `needs_camera` for an eager first camera frame, and flag `young_child` for shorter toddler-friendly replies.
6. **Second opinion on misheard commands (`command_guess.py`, `hybrid_runtime.py`):** When no quick command takes a short request (at most 8 words) from a confirmed wake, asks which everyday command the transcript most likely was (lights, music, volume, household routines except sleeping ones, or "other"). Sends the request's text only, no audio, with a 0.4 s timeout. `COMMAND_GUESS=log` (default) asks in the background and only logs the choice and its probability; `on` runs a guess of 0.9 or more as a quick command; `off` never asks. On 50 made-up transcripts (2027-01-01): 48 right, 1 left to the conversation at 0.89, and 1 wrong ("The next song is sad." skipped the song at 0.91); median 131 ms. Real requests must confirm this before it is switched on.

## Architecture and privacy boundary

- Calls only occur during active games or for a request made to Reachy (never in local ambient/idle mode).
- Room audio is captured on-demand from `VoiceIdentity.recent_audio_wav(seconds)` (the existing 15 s in-memory ring buffer, with Reachy's own playback excluded).
- Short MP4 clips are encoded locally in a temp file via `ffmpeg` (`decisions.encode_mp4`) and deleted immediately after reading bytes.
- Every call is recorded in `usage_costs.get_ledger()` with modality-specific input token counts under `gemini-decision-2`.

## Canonical files and contracts

| Area | File | Responsibility |
|------|------|----------------|
| Decisions client & encoders | `src/reachy_mini_conversation_app/decisions.py` | `ask`, `text_part`, `image_part`, `audio_part`, `video_part`, `encode_wav`, `encode_mp4`, `DecisionError` |
| Room audio snapshot | `src/reachy_mini_conversation_app/voice_identity.py` | `VoiceIdentity.recent_audio_wav(seconds, exclude_own=True)` |
| Game wiring | `src/reachy_mini_conversation_app/games/base.py`, `main.py` | `GameServices.decisions`, `GameServices.recent_audio`, `FreezeDance` registration |
| Action & Sound Simón Dice | `src/reachy_mini_conversation_app/games/simon_says.py` | `Pose.mode` (`still`, `motion`, `sound`), `_look_motion`, `_look_sound` |
| Freeze Dance | `src/reachy_mini_conversation_app/games/freeze_dance.py`, `games/catalog.py`, `static/admin/admin.js`, `static/admin/games/freeze.webp` | 5-round freeze dance game, catalog entry (`freeze`), admin card + 768×512 WebP art |
| Big Brain audio judge | `src/reachy_mini_conversation_app/games/big_brain_judge.py`, `games/big_brain.py` | `Judge(..., decisions=)` raw-audio path with Jev fallback |
| Usage pricing | `src/reachy_mini_conversation_app/usage_costs.py` | `DEFAULT_PRICES["gemini-decision-2"]` ($0.10/1M input) |
| Benchmark | `scripts/benchmark_decisions.py` | Side-by-side Jev vs. Gemini Decision 2 latency/token/calibration benchmark |

## Constraints and gotchas

- Requires `GEMINI_API_KEY`; without it, `GameServices.decisions` is `None`, Freeze Dance is not registered, Simón Dice samples only still poses, and Big Brain uses Jev as before.
- Sound poses in Simón Dice and raw-audio judging in Big Brain require `VoiceIdentity` (`VOICE_RECOGNITION_ENABLED=1` with enrolled voices) so `GameServices.recent_audio` is wired.
- Video encoding requires `ffmpeg` on `PATH` (present on both the laptop and the Mac mini).
- Switched from `gemini-decision-1` to `gemini-decision-2` on 2026-12-15 (same request shape and price; Google says higher accuracy and lower latency). Decision 2 returns `noul` over the full 0–1 range (Decision 1 clipped to 0.01–0.99) and its `confidence` values differ; nothing here reads `confidence` and every threshold is 0.5–0.75, so they carried over unchanged. Google advises re-tuning thresholds on labelled traffic. Roll back with `GEMINI_DECISION_MODEL=gemini-decision-1` in `.env`.
- Probability thresholds (`MIN_ACTION = 0.65`, `MIN_MOVED = 0.65`) are initial values; calibrate on real household clips before tightening.

## Test inventory

- `tests/test_decisions.py` — part builders, WAV/MP4 encoders, `decisions.ask` REST payload & modality usage ledger, HTTP error handling, `VoiceIdentity.recent_audio_wav`, Big Brain audio judge + Jev fallback.
- `tests/games/test_freeze_dance.py` — Freeze Dance catalog parsing, frozen star path, wiggled path, graceful degradation on `DecisionError`.
- `tests/games/test_simon_says.py` — still, motion (video), and sound (audio) pose paths.
- `tests/admin/test_game_cards.py` — verifies `freeze` card entry and `freeze.webp` art.
