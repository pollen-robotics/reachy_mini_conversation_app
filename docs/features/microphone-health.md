# Feature: Microphone health

- Status: `in-progress` (built 2027-01-01, tested with a fake microphone; not yet on the Mac mini)
- Last updated: 2027-01-01
- Plan: [Make Richie as dependable as a smart speaker](../plans/smart-speaker-parity.md)

## Overview

Three times (2026-12-20, 12-30 and 2027-01-01, up to 2.3 hours each) Reachy lost about 94% of what his microphone
heard until someone restarted him. Nothing showed it except GStreamer's "Can't record audio fast enough" in the log.
He now notices within about 20 s and rebuilds the sound pipeline himself.

## Cause

Diagnosed from the mini's logs; the mechanism is inferred, not observed directly:

1. macOS's USB audio driver restarts I/O on the sound card when a transfer runs late. Why it runs late is unknown.
2. Each restart leaves the capture timestamps further ahead of the pipeline clock.
3. The SDK's record `appsink` keeps `sync=True`, so it waits for the clock. Past about 1.2 s of lead its queue stays
   full and the source throws most audio away. The lead never shrinks, so only a rebuilt pipeline clears it.

`sync=False` on that `appsink` would remove the cause, but it is a private attribute of the SDK (see `AGENTS.md`), so
it belongs in a fix to `reachy_mini` itself.

## Behavior

- `_AudioCaptureWorker.captured_s` counts the seconds of audio received. `LocalStream._keep_microphone_alive` compares
  it with the clock every `MIC_CHECK_S` = 10 s.
- Under `MIC_HEALTHY_SHARE` = 50% it logs an ERROR, "Microphone gave only N% of its audio", and `_restart_media`
  stops and starts recording and playback through the SDK's public calls. "Microphone is back" follows once the
  audio flows again.
- Playback shares the pipeline, so while he is speaking the restart waits for him to finish. It is tried again about
  every 15 s for as long as the microphone stays bad.
- A microphone that never gave audio since the start is taken for missing and left alone.

## Constraints and gotchas

- With `AUDIO_OUTPUT_BACKEND=gstreamer` the speaker has its own pipeline and only recording is restarted.
- `stop_playing()` is needed besides `stop_recording()`: it resets the SDK's playback timestamps.
- Each I/O restart still loses up to about a second of audio.
- The daemon's own pipeline gets stuck the same way and is not repaired; that affects remote streaming, not listening.
- Nothing relaunches the app if it exits (the LaunchAgent has no `KeepAlive`), so recovery has to happen inside it.

## Tests

`tests/test_console.py`: `test_a_microphone_gone_deaf_gets_its_pipeline_rebuilt`,
`test_a_deaf_microphone_waits_for_him_to_finish_speaking`, `test_a_robot_without_a_working_microphone_is_left_alone`.
That a rebuild clears the real fault can only be seen on the mini: look for the two log lines.
