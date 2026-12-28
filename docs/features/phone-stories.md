# Feature: Stories on the phone

- Status: `in-progress` (deployed to the Mac mini 2026-12-18; not tried on a phone yet)
- Last updated: 2026-12-18 (sound as an MP3 stream; drawings fall back to the e-ink screens; music louder)
- Plan: [phone-stories.md](../plans/phone-stories.md)

## Overview

Richie's stories ([story mode](../plans/story-mode.md)) can play on a parent's phone instead of on Reachy, for
road trips. The same recordings, sounds and music play, and the kids join in the same way, heard through the
phone's mic. Nobody touches the phone after starting it. Reachy is not involved and stays free, even with privacy
on at home.

Out of scope: offline play (it streams from the Mac mini over Tailscale), resuming after a dropped connection, and
a "clap to knock" line for pat moments.

## User-facing behavior

- **Start:** each card on the Stories tab has **On phone** next to Play, in the language chosen on the tab. The
  first time, the phone asks for the mic. It is enabled whenever Reachy's app is running; with privacy on, the tab
  says "Privacy is on. Stories can still play on your phone."
- **The player:** full screen, with the story's title at the top, Stop (×), a pictures switch, a state chip
  ("Playing", "Listening…" glowing, "Paused") and a big pause button.
  - Pictures on (the default) shows each scene's drawing and keeps the screen awake.
  - Pictures off is sound only, and the phone may lock. The choice is remembered on the phone.
- **Locked:** the sound is one MP3 stream played by a plain `<audio>` element, so the story keeps playing like a
  music app. The lock screen and notification show the title and the current drawing, with pause, play and stop.
- **Pictures:** each scene's full drawing (`pictures/`). A story whose drawings are not on the Mac mini shows its
  grey e-ink screens (`screens/`) instead of only its title.
- **Music** (the Nutcracker's dances, copy moves) plays `MUSIC_GAIN_DB` (8 dB) louder than on Reachy, where it is a
  bed under his voice in a room; on a phone it is often all there is to hear.
- **Joining in:**
  - **Noises and chorus lines:** the phone listens after the line has played. Anything clearly louder than the
    car's hum counts.
  - **Choices and "¿Otro cuento?":** understood from what was said.
  - **Moving on:** once the kids have been heard and then quiet for `QUIET_S` (1 s), listening ends. For a choice
    Scribe checks first, and only a clear answer ends it; otherwise the whole window is heard, as with silence.
  - **Pats:** "knock on my head" is skipped. After a short pause (1.5 s) the knock and the "without" line play.
  - **Copy moves:** as on Reachy, the kids are trusted.
- **The end:** "¿Otro cuento?" works as on Reachy (a name, "otra vez", a plain yes offers two). The next story
  plays on the phone. No kids' story limit applies, because a parent started it. "The story is over." closes the
  player.
- **Errors:** an unknown story, a second phone ("A story is already playing on a phone."), Reachy not running, or
  the connection lost ("The story stopped: the connection to Richie was lost.") close the player with a message.
- **Activity:** "told a story on the phone" with the story's key, for each start.

## Architecture

```mermaid
flowchart LR
  Phone["Phone (admin.js player)"] -- "wss /api/phone-story?key&language" --> Admin["admin/server.py relay_socket"]
  Admin -- "ws /phone-story (token)" --> Control["control_api.py"]
  Control --> Session["phone_story.PhoneStory"]
  Session -- "GameServices (can_pat=False)" --> Story["games/story.StoryGame"]
  Session -- "choice audio + hints" --> Scribe["Scribe v2 (else local request model)"]
```

- **`phone_story.AudioStream`** is the story's sound as one endless MP3 stream. It runs one ffmpeg per session
  (`ENCODER`: 24 kHz mono PCM in, 48 kb/s MP3 out as it is made, about 6 KB/s). Queued audio goes out in order with
  silence between, audio written up to `AUDIO_LEAD_S` (4 s) and silence `STREAM_LEAD_S` (1 s) ahead of the stream's own clock, which stops while paused. So a
  place in the stream, in seconds, is a moment on the phone's playback clock, and `queue()` returns where queued
  audio ends.
- **`phone_story.PhoneStory`** gives `StoryGame` a `GameServices` whose `say_audio` queues the clip on the stream
  and sends a mark with where it ends (plus `MARK_DELAY_S` for the encoder's leading silence). A line returns once it is
  written to the stream, so the next follows after `LINE_GAP_S` (0.2 s) plus the recordings' own silence, however
  late the phone is. (Until 2026-12-28 every line waited for the phone's `played`: a gap of over 1 s, plus the
  phone's delay, between all lines.) A question waits for `played`. The sound after it is preceded by a `skip`, so the
  phone jumps the silence left, which also clears any delay from network stalls. The end waits for the last mark.
  - **Questions:** with an answer handler, a background task waits for the phone's recording of the listening
    window and makes it text:
    - `cloud=False` (noise, chorus): `joined_in`, loudness only, answers `♪` or `""`;
    - `cloud=True` (choice, again, offer): the `GameTranscriber` (Scribe) with the hints from `hint_answers`,
      else the `RequestTranscriber` in the story's language.
  - **Music:** `play_audio` queues the pieces on the stream, `MUSIC_GAIN_DB` louder (peaks clipped). Only music
    comes this way.
  - **Pictures:** `show` sends each picture as a JPEG data URL (at most 1024 px).
  - **Unused parts:** lines without a recording are skipped, and Reachy's head, emotions, lights and screen are
    no-ops.
  - **Order:** everything goes through one outbox. Marks carry their place in the stream, so they need not
    arrive in step with the audio.
  - **No encoder:** if ffmpeg cannot start, the phone is told "Stories on the phone need ffmpeg on the Mac mini."
  - **Clock:** a tick counts `played_s` while not paused, as the game host does. A mark the phone never reports
    counts as played after its length plus `PLAYED_MARGIN_S`.
- **`PhoneStories`** holds the story factories built by `main._story_games(game_data, ("pictures", "screens"))`,
  so stories read the drawings, and the e-ink screens where a story has none. It also holds the transcribers and
  the encoder, and allows one phone at a time.
- **Control API:** `WS /phone-story` runs the session and the phone's messages side by side. Either ending ends
  both, and `busy` is cleared.
- **Admin server:** `WS /api/phone-story` accepts only `[A-Za-z0-9_]` keys, relays to the app and audits.
- **Story engine:** `GameServices.can_pat` (default True) tells `StoryGame._pat` there is no head.
  `StoryVoice(folder, cast, screens)` reads each picture from the first of the `screens` folders that has it.
- **Phone:**
  - **Playback:** a `MediaSource` with one `audio/mpeg` `SourceBuffer` (`sequence` mode) behind
    `#phone-story-audio`. Stream pieces are appended as they come, and what was played more than
    `STORY_KEEP_S` ago is removed. A plain media element is what Android keeps playing while locked; the first
    version fed Web Audio into the element through a `MediaStream`, which stopped soon after locking, stuttered at
    the start and chopped the music (pieces arriving late were rescheduled with gaps).
  - **Marks:** `played` is sent once the element's `currentTime` passes a mark's `at`, checked on `timeupdate` and
    every 200 ms.
  - **Mic:** the intercom's `AudioWorklet` in a 24 kHz `AudioContext` of its own. Samples are sent only while
    listening, counted in samples, in 100 ms pieces, then `heard`.
    `storyMic()` keeps the story from becoming a phone call, as it did in the car on 2026-12-28 (thin, distant,
    choppy). Echo cancellation, noise suppression and auto-gain are all off, since any of them puts Android in call
    mode, and it asks for the phone's own mic ("Speakerphone" in Chrome on Android), since Chrome otherwise takes
    a Bluetooth car's mic, which works only as a call. It listens only while the story is silent, so it does not
    need echo cancellation. From Chromium's source; not yet confirmed in the car.
  - **Pause:** pauses the element (and the stream's clock on the Mac mini); listening waits too.
  - **Screen:** a wake lock while pictures are on.

## Wire contract

| Direction | Message |
|---|---|
| app → phone | `{"ready": true, "audio": "audio/mpeg"}` once; `{"story": key, "title": str}` at each story; binary: the next piece of the MP3 stream; `{"clip": n, "at": seconds, "listen": seconds}` for each line (`at`: where it ends in the stream; `listen` 0: no answer wanted); `{"picture": "data:image/jpeg;base64,…", "at": seconds}` (shown when playback reaches `at`); `{"enough": n}` (answered: stop listening for line `n`); `{"skip": seconds}` (after a question: jump there once buffered and done listening); `{"end": true}`; `{"error": str}` then close |
| phone → app | `{"played": n}` when line `n` has played; binary while listening: the mic, 24 kHz mono 16-bit PCM (at most `MAX_HEARD_S` kept, odd lengths dropped); `{"heard": n}` when the window is over; `{"pause": true/false}` |

Constants (`phone_story.py`): `STREAM_LEAD_S` 1, `AUDIO_LEAD_S` 4, `LINE_GAP_S` 0.2, `MARK_DELAY_S` 0.15, `MUSIC_GAIN_DB` 8, `LISTEN_TAIL_S` 1.5 (the window runs past the story's own wait), `DEFAULT_LISTEN_S`
6, `PLAYED_MARGIN_S` 10, `HEARD_MARGIN_S` 5, `MAX_HEARD_S` 20. The noise check takes 50 ms frames. The hum is the
20th percentile of the window's frames, and the noise must last `JOIN_S` 0.3 s at `JOIN_DB` 10 dB over the hum and
over `JOIN_FLOOR_DB` -45 dBFS. `games/story.py`: `PHONE_PAT_PAUSE_S` 1.5.

## Extension guide

- **Safe:** tuning the join thresholds from the `Phone story noise hum_db=… peak_db=… loud_s=…` log lines, and
  restyling the player.
- **Keep:** one continuous stream (gaps filled with silence, so stream time is playback time), marks answered from
  the element's playback position, and listening only after a mark has played (the phone must not hear itself).
- **Clap to knock:** add a `phone` line to pat steps in the story files (recorded by `story_build.py`). Then, when
  `can_pat` is false, ask it as a noise (`cloud=False`) in place of the pause.

## Constraints, privacy, and failure modes

- **Mic audio:** it leaves the phone only during listening windows. It goes to the Mac mini and, for choices,
  Scribe (as Reachy's game answers do). Nothing is stored. Logs carry levels, lengths and counts, never text or
  audio.
- **Privacy switch:** it covers Reachy's mic and camera, so a phone story is allowed with it on. The phone's own
  mic permission is the gate.
- **One phone at a time.** It runs alongside anything Reachy does.
- **Dropped connection:** the story ends on the Mac mini, and the phone says so. There is no resume.
- **Data:** about 6 KB/s of MP3 (under 3 MB for a 7-minute story), plus pictures (about 100 KB each).
- **ffmpeg** with `libmp3lame` is needed on the Mac mini (Homebrew's has it).
- **Latency grows with network stalls:** the phone plays everything it was sent, so a stall longer than what it has
  in hand (up to 4 s) delays the story until the next question's `skip`. Marks still match, since they follow playback.
- **Locked screen (2026-12-18):** the first version, Web Audio through a `MediaStream`, stopped soon after the
  phone locked. The MP3 stream in a plain media element is what music sites do. Whether the mic keeps recording
  while locked is not yet verified; the fallback is pictures on, which keeps the screen awake.

## Tests

| File | What |
|---|---|
| `tests/test_phone_story.py` | roar over a car's hum counts, hum or a faint blip does not; a story on the phone: marks, roar → `♪`, choice via Scribe with hints, picture, end; silence and Scribe falling back to the local model in the story's language; the next story told; pause holds it; refusals; the stream puts lines in order with silence between and stops while paused; no encoder tells the phone why |
| `tests/games/test_story.py` | `test_a_story_on_a_phone_skips_the_pat_and_knocks_after_a_pause`, `test_a_phone_gets_the_drawing_and_the_screen_where_a_story_has_no_drawings` |
| `tests/test_control_api.py` | `test_a_story_plays_on_the_phone_until_it_ends` (with privacy on, the stream reaching the phone), `test_a_story_on_the_phone_is_refused` |
| `tests/admin/test_server.py` | `test_a_story_on_the_phone_is_relayed_and_audited` |

The tests stream through the `passthrough_encoder` fixture (`tests/conftest.py`), so they do not need ffmpeg.
Run on 2026-12-18: `ruff check . --fix && ruff format . && mypy --pretty --show-error-codes && pytest tests/ -v`.
Results are in the plan's progress log. The phone side is not tested automatically.
