# Plan: Stories on the phone

- Status: `in-progress` (deployed to the Mac mini 2026-12-18; not yet tried on a phone)
- Owner: Eduardo
- Created: 2026-12-18
- Last updated: 2026-12-18
- Builds on: [Story mode](story-mode.md), [Phone admin app](phone-admin-app.md), the intercom
  ([intercom.md](../features/intercom.md))
- Feature doc: [phone-stories.md](../features/phone-stories.md)

## Goal

On a road trip the kids want Richie's stories. From the admin app's Stories tab, a parent starts a story **on the
phone** instead of on Reachy. The story sounds the same (the same recordings, sounds and music), the kids still
join in, and nobody has to touch the phone once it starts.

## Decisions (Eduardo, 2026-12-18)

- **Online only.** There is good cell coverage on the route, so nothing is downloaded or kept offline.
- **The phone hears the kids** like Richie does: noises and the lines everybody says count, and choices are
  understood.
- **No touching the phone.** A head pat ("knock on the door") becomes a short pause and then the knock comes. A
  recorded "clap to knock" line per pat moment is a possible later step, not built.
- **Locked screen is fine**, like Spotify or a call. Pictures are optional: the player can be sound only.

## Design

The story engine is not rebuilt for the phone. `StoryGame` already only needs "play this clip" and "tell me what
was heard" (`GameServices.say_audio`), so a phone session gives it a phone-backed `GameServices`. The story runs
on the Mac mini in the conversation app, next to Reachy's own game host but separate from it. Reachy's speaker,
mic, head, screen and lights are not used.

- `phone_story.py`: `PhoneStories` (the stories, one phone at a time) and `PhoneStory` (one session). It sends
  audio and marks, waits for each mark to play, records the answer window, and turns it into text. Noises use
  loudness over the window's own hum (no model). Choices use Scribe with the options as keyterms, or the local
  request model when Scribe fails.
- `control_api.py`: `WS /phone-story?key=&language=`.
- `admin/server.py`: `WS /api/phone-story`, relayed and audited.
- `admin.js`: an **On phone** button on each story card, and a full-screen player. Sound goes through an `<audio>`
  element fed by Web Audio, with Media Session metadata and play, pause and stop handlers, so it keeps going while
  locked. The mic runs with echo cancellation and without noise suppression or auto-gain.
- `games/story.py`: `GameServices.can_pat` false skips the pat's ask line, pauses `PHONE_PAT_PAUSE_S` and plays
  the knock with the "without" line. `StoryVoice` takes the pictures folder, so the phone gets the drawings
  (`pictures/`) rather than the e-ink screens.

## Acceptance criteria

1. A story starts from the Stories tab on the phone and plays start to end with every line, sound and music.
2. With the screen locked, it keeps playing and listening; the lock screen shows it with pause and stop.
3. A roar or blow in a moving car counts; the car's hum alone does not.
4. A spoken choice ("¡la roja!") is understood in the car.
5. "¿Otro cuento?" answered with a story starts that story on the phone.
6. Pictures on keeps the screen awake with the drawings; pictures off is sound only.
7. Privacy on at home does not stop a phone story, and Reachy is free meanwhile.

## Tests

- `tests/test_phone_story.py`: the noise check over a car's hum (roar counts, hum and faint blip do not), a story
  played with marks and answers (roar to `♪`, choice through Scribe with its hints, picture as JPEG, end), silence
  and the Scribe fallback to the local model in the story's language, the next story told, pause holds the story,
  refusals.
- `tests/games/test_story.py`: `test_a_story_on_a_phone_skips_the_pat_and_knocks_after_a_pause`.
- `tests/test_control_api.py`: the `/phone-story` socket end to end with privacy on, and its refusals.
- `tests/admin/test_server.py`: the relay with its audit entry, and a bad key refused.
- Not automated: the phone side (Web Audio, mic, locked-screen playback, Media Session).

## Risks and open questions

- **Locked-screen playback and mic on Android Chrome.** Playing through an `<audio>` element with a media session
  should keep the page running and the mic open while locked, but this is not verified on the family's phones.
  This is the first thing to check. If the mic stops while locked, the fallback is pictures on (screen awake).
- **Thresholds.** `JOIN_DB` (10 dB over the hum) and `JOIN_FLOOR_DB` (-45 dBFS) are guesses from synthetic audio.
  Each noise check logs `hum_db`, `peak_db` and `loud_s`, which are the numbers to tune them on after a drive.
- **Dropped connection** (a tunnel): the story ends and the phone says so. There is no resume.
- **Data use:** 24 kHz 16-bit audio is about 48 KB/s, roughly 20 MB for a 7-minute story. Compressing it is the
  next step if that matters.
- Lines without a recording are skipped on the phone. Every shipped story is fully recorded.

## Progress log

- 2026-12-18: decisions above; built `phone_story.py`, the control socket, the admin relay and the phone player;
  tests added. Gate on the laptop: `ruff check . --fix && ruff format .` clean, `mypy` no issues (204 files),
  `pytest tests/` 3748 passed, 4 skipped. `node --check admin.js` passes; the phone side has not been tried on a
  phone. Deployed to the Mac mini the same day (3f0471b): Reachy and the admin app restarted cleanly, no errors
  in the log. Next: one story on a phone with the screen locked, then a drive.
