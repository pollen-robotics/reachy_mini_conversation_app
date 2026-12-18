# Feature: Stories on the phone

- Status: `in-progress` (built and tested on the laptop 2026-12-18; not deployed or tried on a phone yet)
- Last updated: 2026-12-18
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
- **Locked:** the sound goes through an `<audio>` element, so the story keeps playing like a music app. The lock
  screen and notification show the title and the current drawing, with pause, play and stop.
- **Joining in:**
  - **Noises and chorus lines:** the phone listens after the line has played. Anything clearly louder than the
    car's hum counts.
  - **Choices and "¿Otro cuento?":** understood from what was said.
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

- **`phone_story.PhoneStory`** gives `StoryGame` a `GameServices` whose `say_audio` sends the clip to the phone,
  then a mark. It waits until the phone says the mark played, then returns, as Reachy's `say_audio` does once he
  has said a line.
  - **Questions:** with an answer handler, a background task waits for the phone's recording of the listening
    window and makes it text:
    - `cloud=False` (noise, chorus): `joined_in`, loudness only, answers `♪` or `""`;
    - `cloud=True` (choice, again, offer): the `GameTranscriber` (Scribe) with the hints from `hint_answers`,
      else the `RequestTranscriber` in the story's language.
  - **Music:** `play_audio` sends the pieces straight on.
  - **Pictures:** `show` sends each picture as a JPEG data URL (at most 1024 px).
  - **Unused parts:** lines without a recording are skipped, and Reachy's head, emotions, lights and screen are
    no-ops.
  - **Order:** everything goes through one outbox, so audio and marks never overtake each other.
  - **Clock:** a tick counts `played_s` while not paused, as the game host does. A mark the phone never reports
    counts as played after its length plus `PLAYED_MARGIN_S`.
- **`PhoneStories`** holds the story factories built by `main._story_games(game_data, "pictures")`, so stories
  read the drawings, not the e-ink screens. It also holds the transcribers and allows one phone at a time.
- **Control API:** `WS /phone-story` runs the session and the phone's messages side by side. Either ending ends
  both, and `busy` is cleared.
- **Admin server:** `WS /api/phone-story` accepts only `[A-Za-z0-9_]` keys, relays to the app and audits.
- **Story engine:** `GameServices.can_pat` (default True) tells `StoryGame._pat` there is no head.
  `StoryVoice(folder, cast, screens)` picks the pictures folder.
- **Phone:** one 24 kHz `AudioContext`.
  - **Playback:** buffers are scheduled back to back with a 0.25 s lead, into a `MediaStreamDestination` played
    by `#phone-story-audio`. A mark sends `played` from the last buffer's `onended`, which is not a timer, so it
    still works in the background.
  - **Mic:** the intercom's `AudioWorklet`, at 24 kHz. Samples are sent only while listening, counted in samples,
    in 100 ms pieces, then `heard`.
  - **Pause:** suspends the context, so playback and listening stop together.
  - **Screen:** a wake lock while pictures are on.

## Wire contract

| Direction | Message |
|---|---|
| app → phone | `{"ready": true, "rate": 24000}` once; `{"story": key, "title": str}` at each story; binary: story audio, 24 kHz mono 16-bit little-endian PCM; `{"clip": n, "listen": seconds}` after each line (`listen` 0: no answer wanted); `{"picture": "data:image/jpeg;base64,…"}`; `{"end": true}`; `{"error": str}` then close |
| phone → app | `{"played": n}` when line `n` has played; binary while listening: the mic, 24 kHz mono 16-bit PCM (at most `MAX_HEARD_S` kept, odd lengths dropped); `{"heard": n}` when the window is over; `{"pause": true/false}` |

Constants (`phone_story.py`): `LISTEN_TAIL_S` 1.5 (the window runs past the story's own wait), `DEFAULT_LISTEN_S`
6, `PLAYED_MARGIN_S` 10, `HEARD_MARGIN_S` 5, `MAX_HEARD_S` 20. The noise check takes 50 ms frames. The hum is the
20th percentile of the window's frames, and the noise must last `JOIN_S` 0.3 s at `JOIN_DB` 10 dB over the hum and
over `JOIN_FLOOR_DB` -45 dBFS. `games/story.py`: `PHONE_PAT_PAUSE_S` 1.5.

## Extension guide

- **Safe:** tuning the join thresholds from the `Phone story noise hum_db=… peak_db=… loud_s=…` log lines, and
  restyling the player.
- **Keep:** one outbox (order matters), marks answered from playback events (not timers), and listening only after
  a mark has played (the phone must not hear itself).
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
- **Data:** about 48 KB/s of audio (around 20 MB for a 7-minute story), plus pictures.
- **Not yet verified:** that Android Chrome keeps the mic and playback going with the screen locked. The fallback
  is pictures on, which keeps the screen awake.

## Tests

| File | What |
|---|---|
| `tests/test_phone_story.py` | roar over a car's hum counts, hum or a faint blip does not; a story on the phone: marks, roar → `♪`, choice via Scribe with hints, picture, end; silence and Scribe falling back to the local model in the story's language; the next story told; pause holds it; refusals |
| `tests/games/test_story.py` | `test_a_story_on_a_phone_skips_the_pat_and_knocks_after_a_pause` |
| `tests/test_control_api.py` | `test_a_story_plays_on_the_phone_until_it_ends` (with privacy on), `test_a_story_on_the_phone_is_refused` |
| `tests/admin/test_server.py` | `test_a_story_on_the_phone_is_relayed_and_audited` |

Run on 2026-12-18: `ruff check . --fix && ruff format . && mypy --pretty --show-error-codes && pytest tests/ -v`.
Results are in the plan's progress log. The phone side is not tested automatically.
