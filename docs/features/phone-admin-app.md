# Phone admin app

- Status: running on the Mac mini (LaunchAgent `com.eduardo.reachy-admin`, Tailscale Serve on 9443) since 2026-10-31
- Plan: [Phone admin app](../plans/phone-admin-app.md)

## Overview

Eduardo and Adriana manage Reachy from a web app installed on their phones' home screens. It has six tabs:

| Tab | What it does |
|-----|--------------|
| Home | Reachy drawn as he is (awake, napping, quiet hours, privacy mask, not running, restarting) with the one action that fits (wake, sleep, privacy off, restart); volume; while a game runs, a Now playing card (its art, round, Pause or Resume and End, and the join QR code for latecomers in phone games); WhatsApp, calls, the e-ink screen (battery) and storage; notifications; restart. Refreshes every 8 s. |
| Games | A card per game with its own illustration (`static/admin/games/<key>.webp`, made with the image connector, Git LFS), its pitch, what it needs and the phrase that starts it by voice, on shelves: party games (phones), Big Brain editions, kids' games for little ones (the camera games), and learning games (shown when populated). Every game in the catalog must have a card and its art (`tests/admin/test_game_cards.py`; see AGENTS.md, "Adding a game"). Language (Español or English) and Kids mode are chosen at the top and remembered on the phone; Play starts the game at once with them (waking him), and asks first when another game is on. The Now playing card sits on top here too. See [games.md](games.md). |
| Stories | A full-width card per story with its whole 3:2 picture, its pitch, what the kids do and the phrase that starts it, under an Español / Italiano switch (kept on the phone); the same Now playing card as Games. **On phone** plays the story on the phone instead of Reachy, hearing the kids through its mic: see [phone-stories.md](phone-stories.md). |
| Devices | Replaced the Camera tab (2026-11-12): a link to the camera, routines (run and edit), lights by group (a switch per group and per light), the TV remote and the music on Reachy's speaker, all through his own tools: see [home-controls.md](home-controls.md). |
| Camera (from Devices) | A live view from Reachy's camera (about 5 frames a second, 640 px, never recorded). A pad turns his head; while he sleeps it lifts his head without waking him, and "Lift his head" looks straight ahead. The head lowers again two minutes after the last turn. **Listen** and hold to talk (the intercom), and **Be Reachy** (full screen, his head follows the phone): see [intercom.md](intercom.md). |
| Gallery | Photos Reachy took (sent to WhatsApp or shown on the e-ink screen, and photo edits titled by the change asked for; kept since 2026-10-31), his drawings (older styles marked), drawing lessons with their steps and pictures from the web (with where they came from), by day in a square grid. Search (title, who, lesson steps; accents ignored) and filter chips with counts. A full-screen viewer swipes between them and shares (Android share sheet), saves or deletes. |
| Activity | Calls in, out and missed (with minutes), voice notes and photos sent, by day; who changed what in the admin app; AI costs today, this week, this month. Tapping the costs opens a breakdown for today (by hour), 7 or 30 days (by day): the total against the period before, a bar chart (tap a bar for its amount), where it goes by feature with counts, what a conversation pays for (reading its instructions and memories, hearing, seeing, speaking, thinking, writing; split by each token kind's price so the parts add up), and by model. |
| Settings (gear in the header) | Memory (what he remembers, by person with counts, grouped into what he knows, notes, plans and for now, with when it was saved and until when; search; tap to correct or forget; replaced or done ones on request; also reachable from a person's card), Personality (his instructions as editable sections, each marked Edited or New with Undo, a new section, back to the original; used from his next conversation), quiet hours (switch and two times), languages, who may start calls (face chips), wake sensitivity (a slider), face recognition, speaker following, the song on the e-ink screen, keeping photos for the gallery, and the temporary Voice model (Experimental) switch (below). A save bar appears on a change; saving restarts Reachy. |
| People (a row at the top of Settings; a back arrow returns there) | A tile per person, including anyone Reachy only knows by face. A bottom sheet edits the name, face photos (from the phone, each cropped first by dragging a box around their head, since family photos often hold several people; Reachy checks each crop at once (`POST /api/faces/check`: no whole face, more than one face, or someone else's face) and the photo stays open to re-crop, swap for another photo, use whole or skip; problems and skipped photos are explained in the card; or from Reachy's camera; or link a face Reachy already knows: "Martin" onto "Abuelo Martín"), the WhatsApp call number, the group for voice notes and photos (by name; "New group with …" creates one with Reachy and that number; Reachy's own number is shown to add him to any other group) and other names people say (chips). Warns when two people answer to the same spoken name. |

The **privacy switch** sits at the top of every tab. On: the microphone audio is dropped before anything
hears it (wake word, local speech, the cloud conversation, calls, voice notes), the camera is not read (face
recognition, photos, the Gemini video stream, the camera view, the daemon's head tracking), incoming calls
are declined, and an antenna bend does nothing. Reachy goes to sleep and the e-ink screen's resting card
becomes "Privacy on". Only the admin app turns it off; voice cannot (the mic is off). It survives restarts.

**Quiet hours** (`QUIET_HOURS=21:30-07:00`): Reachy does not listen, an antenna bend does nothing, and
incoming calls are declined. The camera stays available to the admin app.

**Notifications** (Web Push to the installed app):
- Reachy stopped, WhatsApp unlinked, the call service disconnected, a missed call, privacy still on after four
  hours.
- **The daily wake-word reminder** (below).

**Wake word** ([wake-learning.md](wake-learning.md)):
- **Home card.** It shows this week's score ("47 of 49 calls answered first time · 0.6 false wakes a day", with
  the goal), a badge for what's waiting ("6 clips · new model"), and two big buttons:
  - **He missed me** keeps the minute before now as a call he missed. It is also an Android home-screen shortcut
    (long-press the icon → `/#missed`).
  - **Woke for nothing** marks his latest wake (in the last ten minutes) as one nobody meant, and ends its
    conversation if it is still going.
- **The sheet** (tap the card, or `/#wake`), with what to do first:
  - **Check clips:** a card stack. Each clip plays by itself: "Did someone say his name?" Yes (swipe right) then
    asks "To him or about him?"; No (swipe left) and Not sure (swipe down) answer at once. "Is this the call
    he missed?" is just Yes or No. At most 10 a day. Back (under the card) takes the last answer back and
    plays that clip again with what was said ("You said: No. Answer again."); it reaches every clip answered
    from the current list, even after closing and reopening the sheet.
  - **New model:** the proposal's before → after numbers, with Switch / Keep current. Undo is shown for 7 days.
  - **Teach Reachy your voice:** pick a person, then about 20 short prompts ("by the sofa", "from the kitchen",
    "louder", "quietly", "in a sentence", "from the hallway", "with the TV on", "as if he didn't hear"). Reachy
    records each on his own microphones; a quiet or too-long take asks again.
  - **Then:** the score by TV on or off and by day, the live and shadow heads with their numbers, the switch
    history, and the reminder time.
- **The reminder.** One push a day at `WAKE_REMINDER_TIME` (default 19:30, `off` to stop), never in quiet hours
  (a time inside them fires at the first minute after), and only when something waits. It bundles three things:
  - a new model, with Android buttons Switch / Not now ("Switch" switches without opening the app; "Not now"
    only closes it);
  - clips to check ("Check now");
  - at most monthly, a voice refresh for anyone who hasn't recorded in 30 days.

  The day it was sent is kept in `wake-reminder.json`.
- **Switch and undo** restart Reachy at once if he is waiting for his name and not in a call. Otherwise they check
  every minute for up to 30 minutes; if he isn't running, the head loads when he next starts.

## Voice model (Experimental)

A temporary card at the bottom of Settings for comparing **Gemini Live 1** with **GPT-Live 1.2** at home:

- **Use GPT-Live 1.2 (Experimental)** off: `REALTIME_PROVIDER=gemini`; `GEMINI_LIVE_MODEL` is never written, so
  switching back restores Gemini Live 1 as it was. On: `REALTIME_PROVIDER=openai_live` and
  `OPENAI_LIVE_MODEL=gpt-live-1.2` ([GPT Live provider](openai-live-provider.md)).
- While on: **Voice** (`OPENAI_LIVE_VOICE`, Spanish voices first, default `lino`), **Live camera video**
  (`OPENAI_LIVE_VIDEO_ENABLED`, default on; ~$0.07/min against $0.05/min) and **Reply speed**
  (`OPENAI_LIVE_SPEECH_EAGERNESS`: Patient, Balanced (default), Quick).
- The page keeps these four `OPENAI_LIVE_*` keys as the `.env` has them, so turning the switch on writes every
  one, including an unset `OPENAI_LIVE_MODEL` (the app's own default is `gpt-live-1`) and voice (the app's own
  default is `marin`). Turning it on and off again before saving changes nothing.
- When the `.env` already selects `openai_live` with another model, the switch shows off and says which model runs.
- `OPENAI_API_KEY`, `GEMINI_API_KEY` and `OPENAI_LIVE_TRANSPORT` are not editable here.

## Who can reach it

Nobody outside the tailnet, and on the tailnet only the logins in `ADMIN_ALLOWED_LOGINS`.

| Layer | Guarantee |
|-------|-----------|
| `reachy-admin` binds `127.0.0.1:7870` | Nothing listens on the home network. |
| `tailscale serve --bg --https=9443 http://127.0.0.1:7870` | Tailnet-only HTTPS with a real certificate (a PWA needs HTTPS). Never port 443: Maribel's Funnel is on 443, and Funnel publishes a whole port. |
| Tailscale access rules | Only Eduardo's and Adriana's users reach the mini on 9443 (set in the admin console). |
| `admin/server.py` `refusal` | Every request, static files included, needs a loopback peer (the Serve proxy) and a `Tailscale-User-Login` in the allowlist. Serve sets that header and strips any the client sent; Funnel traffic has none, so even a Funnel mistake is refused. |
| Same-origin writes | Every POST/PUT needs an `Origin` matching `Host` or `X-Forwarded-Host`, and JSON bodies. |
| App control API | `127.0.0.1:7861`, `Authorization: Bearer` with the token in `APP_CONTROL_TOKEN_FILE` (created by the app, mode 600, read by the admin app on each call). |
| Audit log | `ADMIN_DATA_DIR/audit.jsonl`: who, what and when for every change (no phone numbers). |

The page caches nothing (`Cache-Control: no-store` on the API; the service worker caches nothing), so a
lost phone that leaves the tailnet shows nothing.

## Architecture

```mermaid
flowchart LR
  Phone[Phone PWA] -- "tailnet HTTPS :9443" --> Serve[Tailscale Serve]
  Serve -- "Tailscale-User-Login" --> Admin["reachy-admin 127.0.0.1:7870"]
  Admin -- "contacts.json, calls.json" --> Files[(People files)]
  Admin -- ".env (allowlisted keys)" --> Env[(App settings)]
  Admin -- "Bearer token" --> Control["control API 127.0.0.1:7861 (in the app)"]
  Admin -- "/api/volume" --> Daemon["Reachy daemon :8000"]
  Admin -- "groups, link status" --> GOWA[GOWA]
  Admin -- "activity.jsonl, usage.jsonl, TRMNL device.json" --> Logs[(Read only)]
  Admin -- "Web Push (encrypted)" --> PushService[Apple / Google push]
  Control --> Privacy[PRIVACY switch]
  Control --> Movement[MovementManager: peek, sleep, wake]
  Control --> Camera[capture_jpeg -> MJPEG]
  Control --> Faces[face_routes -> FaceRecognitionService]
```

- The admin app is its own process so it keeps working while the conversation app is stopped or
  restarting (status, restart, people, settings, activity all work then; camera, faces, privacy and
  sleep/wake need the app).
- People files are edited in place in the formats `whatsapp_contacts.py` and the call service already read;
  both re-read them on each use, so changes need no restart. Entries may carry a `face` field (the face
  store's person id) so a card joins them; otherwise cards join by normalized name.
- Faces stay in the app's face store; the admin app reaches them through the control API, which mounts the
  same `face_routes.register_face_routes` the 7860 settings page uses.

## Key files

| File | Role |
|------|------|
| `admin/server.py` | `AdminSettings.from_env`, `refusal` (the guard), `create_app` (routes, health, the watch), `main` (`reachy-admin`). |
| `admin/people.py` | `PeopleFiles.load/save`, `person_from_json`, `validate`, `shared_spoken_names`. Faces with no card become cards; people with neither a group nor a number are kept under `others` in the contacts file (the app's contact loader reads only `contacts`). |
| `admin/records.py` | `read_json`/`write_json` with versions (a hash of the file) so two phones never silently overwrite each other; atomic owner-only writes with three backups. |
| `admin/settings.py` | `SETTINGS` (the only `.env` keys the app may change), `read_settings`, `write_settings` (other lines kept byte for byte). |
| `admin/app_link.py` | `AppLink`: the control API client. |
| `admin/notifier.py` | `Notifier` (subscriptions in `push.json`, VAPID key `vapid.pem`), `Watch` (checks every minute). |
| `admin/web_push.py` | RFC 8291 aes128gcm encryption and RFC 8292 VAPID with `cryptography`; checked against the RFC 8291 example. |
| `static/admin/` | `index.html` (icons as an inline SVG sprite, Reachy as inline SVG whose pose follows `data-state`), `admin.js`, `admin.css` (light and dark tokens; Unbounded and Figtree from Google Fonts), `manifest.webmanifest`, `sw.js`, icons. Plain JS, no build step. |
| `admin/wake.py` | `WakeWord` (summary, clips to check and their audio, answers, keep, switch and undo with a restart once he is idle) and `WakeReminder` (the daily push) over `wake_learning.store.WakeLearningStore`. Routes in `server.py`: `GET /api/wake`, `GET /api/wake/queue` (clips waiting, and those already answered from this list), `GET /api/wake/clip?item=`, `POST /api/wake/answer`, `/take-back`, `/missed`, `/take`, `/switch`, `/keep`, `/undo`; audited as `wake clip checked`, `wake clip answer taken back`, `wake miss marked`, `wake call recorded`, `wake model switched`, `wake model kept`, `wake model switch undone` (never what was said). |
| `admin/gallery.py` | `Gallery.items/path/thumbnail/delete` over `PHOTO_ARCHIVE_DIR` and the display cache (`drawings-v3`, older `drawings-v2`/`drawings`, `lessons`, `pictures`; never album art); ids are `<folder>/<file>` and nothing else opens. Routes `GET /api/gallery`, `GET /api/gallery/file?id=&thumb=1`, `POST /api/gallery/delete` (audited). |
| `memory_routes.py` | `register_memory_routes`: `GET /memory`, `POST /memory/update`, `POST /memory/forget` on the control API (the app owns the memory file and writes it constantly, so changes go through its process). The admin app relays them as `/api/memory...` and audits who changed whose memory, never the text. |
| `admin/costs.py` | `breakdown(entries, now, days)` over the usage ledger; route `GET /api/costs?days=1\|7\|30`. |
| `admin/personality.py` | `read_personality`, `write_personality(text, version)`: edits go to `PERSONALITY_DIR/<profile>.md`, never the profile in the repository (an update cannot overwrite them); saving the original removes the file. Routes `GET/PUT /api/personality` (audited). `prompts.get_session_instructions` uses the edited text when present. |
| `photo_archive.py` | `keep(image, who, outcome, suffix=, edit=)`: `<time>.jpg`/`.png` and `<time>.json` (who, outcome, edit, time), owner-only; called by `photographer.take_and_share` after sending and by `show_on_display` for camera photos and their edits. |
| `whatsapp.py` | `WhatsAppLink.groups` (names and ids), `create_group` (GOWA `POST /group`), `ServerStatus.number` (Reachy's own number). |
| `control_api.py` | `ControlApi` (status, privacy, camera, head, look-up, sleep, wake, faces, intercom and look sockets), `load_or_create_token`, `start_control_server`. |
| `privacy.py` | `PrivacySwitch`, `PRIVACY`, `quiet_now`, `listening_allowed`. |
| `activity_log.py`, `json_lines.py` | `record(kind, who, outcome, seconds)` into `ACTIVITY_LOG_FILE`; `JsonLines` shared with the audit log. |
| `face_routes.py` | Face routes shared by the settings page and the control API. |
| `moves.py` | `MovementManager.peek(yaw, pitch, hold_s)` and `.sleeping`; head tracking refused while private. |

Where privacy is enforced: `console.LocalStream.record_loop` (mic frames, with quiet hours),
`camera_frames.capture_jpeg`/`capture_frame` (every camera read in the app), `MovementManager._set_head_tracking`
(the daemon's own camera use), `main._start_calls` `on_incoming` (declines), `main` `antenna_touched`.
`main.privacy_changed` puts him to sleep and swaps the TRMNL resting card (`EInkDisplay.set_resting_card`).

Activity is recorded in `CallManager` (`place`, `answer`, `decline`, `finished`, missed rings),
`QuickCommands.record_and_send` (voice notes) and `photographer.take_and_share` (photos).

## Control API (app, loopback)

| Route | Body | Result |
|-------|------|--------|
| `GET /status` | | `mode`, `sleeping`, `privacy {on, since}`, `quiet_hours`, `calls_linked`, `in_call`, `faces`, `camera`, `game` (`state`, `game`, `progress`, `kids`, `join_url`, `games [{key, title, pitch}]`; null without games) |
| `POST /game` | `{"action": "start"\|"pause"\|"resume"\|"end", "game": "colors", "language": "es"\|"en", "kids": true}` | status; start wakes him and is 409 while private, 400 for an unknown game; 404 without games |
| `POST /privacy` | `{"on": bool}` | status |
| `POST /sleep`, `POST /wake` | | status; wake is 409 while private |
| `POST /head` | `{"direction": "left"\|"right"\|"up"\|"down"\|"center"}` | asleep: a peek step (20° yaw, 15° pitch; ±60°/±30°); awake: the `move_head` tool |
| `POST /look-up` | | asleep: peek straight ahead for 120 s; awake: 409 |
| `GET /camera` | | `multipart/x-mixed-replace` JPEG frames; 409 while private; ends when privacy comes on; `?fast=1`: 512 px at 12 fps (Be Reachy) |
| `WS /intercom`, `WS /look` | | the intercom and the head following the phone; see [intercom.md](intercom.md) |
| `/api/faces...` | as the settings page | list, photo, enroll, upload, forget-photo, forget |
| `POST /wake/missed` | `{"who": login}` | `{"ok": true}`; 409 when he isn't listening (privacy, quiet hours, no wake clips) |
| `POST /wake/take` | `{"person", "prompt"}` | after the person has spoken (up to about 10 s): `{"ok", "seconds", "level_db", "reason": null\|"quiet"\|"too_long"}`; 409 when he can't record now |

## Configuration

| Variable | Default | Meaning |
|----------|---------|---------|
| `ADMIN_ALLOWED_LOGINS` | (none: all refused) | Tailscale logins allowed in, comma separated. |
| `ADMIN_PORT` | 7870 | The admin app's loopback port. |
| `ADMIN_DATA_DIR` | `~/.local/share/reachy-admin` | Audit log, push subscriptions, VAPID key, `wake-reminder.json`. |
| `WAKE_REMINDER_TIME` | `19:30` | The daily wake-word push (`HH:MM`, or `off`); read from `.env` on each check and set from the Wake word sheet without restarting Reachy. |
| `ADMIN_ENV_FILE` | the app's `.env` | The file Settings edits. |
| `ADMIN_APP_SERVICE` | (none: no restart) | The app's LaunchAgent label. Restart sends the app SIGINT, waits up to 2 minutes for it and any `start-reachy` launcher to exit (the launcher may stop the daemon on its way out), then runs `launchctl kickstart -k`; nothing is started if something is still running. No "Reachy stopped" notification for 5 minutes after. |
| `REACHY_DAEMON_URL` | `http://127.0.0.1:8000` | For the volume. |
| `APP_CONTROL_PORT` | 7861 | The app's control API. |
| `APP_CONTROL_TOKEN_FILE` | `~/.local/share/reachy/control-token` | Shared token. |
| `PRIVACY_STATE_FILE` | `~/.local/share/reachy/privacy.json` | Saved privacy state. |
| `ACTIVITY_LOG_FILE` | `~/.local/share/reachy/activity.jsonl` | Calls, voice notes, photos. |
| `QUIET_HOURS` | (none) | `HH:MM-HH:MM`, may cross midnight. |
| `PHOTO_ARCHIVE_ENABLED` | 1 | Keep photos Reachy takes for the gallery. |
| `PHOTO_ARCHIVE_DIR` | `~/.local/share/reachy/photos` | Where they are kept. |
| `PERSONALITY_DIR` | `~/.local/share/reachy/personality` | Instructions edited in the app, one file per profile. |
| `REALTIME_PROVIDER`, `OPENAI_LIVE_MODEL`, `OPENAI_LIVE_VOICE`, `OPENAI_LIVE_VIDEO_ENABLED`, `OPENAI_LIVE_SPEECH_EAGERNESS` | (app defaults) | Set by the Voice model (Experimental) card; see above. |

## Setting it up on the Mac mini

1. In `.env`: `ADMIN_ALLOWED_LOGINS=eduardo@…,adriana@…` (the logins shown in the Tailscale admin
   console) and `ADMIN_APP_SERVICE=<the app's LaunchAgent label>`.
2. A LaunchAgent for `reachy-admin` (like `com.eduardo.reachy-calls`): program `.venv/bin/reachy-admin`,
   working directory the checkout (so it finds `.env`), `RunAtLoad` and `KeepAlive` true, log
   `~/Library/Logs/Reachy/admin.log`.
3. Publish it to the tailnet (in a Terminal window on the mini, as for Funnel):
   `/Applications/Tailscale.app/Contents/MacOS/Tailscale serve --bg --https=9443 http://127.0.0.1:7870`.
   Check `tailscale serve status` shows 9443 and `tailscale funnel status` shows only `/maribel/reply`.
4. In the Tailscale admin console: invite Adriana as a user, and add an access rule that lets only the two
   users reach the mini on 9443.
5. On each phone: Tailscale signed in (iPhone: VPN On Demand for `*.ts.net`), open
   `https://<mini>.<tailnet>.ts.net:9443` in Safari, Share → Add to Home Screen, open it from the home
   screen, Home → Notifications.

## Constraints and gotchas

- A call already in progress when privacy comes on keeps playing the other side but sends silence; the
  ringing of a new one is declined.
- `REALTIME_TRANSCRIPTION_LANGUAGE` and the other settings apply on restart; Settings restarts Reachy after
  saving when `ADMIN_APP_SERVICE` is set.
- The camera view shares the SDK's JPEG encoder lock with the Gemini video stream and face recognition; at
  5 frames a second each frame waits for at most one other capture.
- iOS shows notifications only for the installed app (iOS 16.4+), after the permission prompt from a tap.
- The peek pose is neutral height with the antennas folded; how it looks on the robot is unverified.
- Getting stuck (2026-11-01): requests had no timeout, so after the phone slept or Tailscale reconnected a
  hung request kept a button disabled and Home frozen until the app was reopened; and Tailscale can send a
  request without `Tailscale-User-Login` while it reconnects, which refused `admin.js` and left a dead page.
  Now `api()` gives up after 20 s (changes 45 s, restart 180 s), a refused look is asked again once after
  1.5 s, Home's 8-second refresh never stacks, a refused `admin.js` or page reloads up to three times
  (`reloadSoon` in `index.html`, `RETRY_PAGE` for a navigation with no login), and refusals are logged with
  their reason (`refusal_reason`).
- The phone reports what goes wrong (script errors, timeouts, unreachable, 5xx answers) to
  `POST /api/client-log`, logged in `admin.log` as `Phone <login> <kind>: <message> (screen=…)`: one line
  each, control characters removed, at most 15 a visit and 20 a minute, bodies up to 2 KB.

## Tests

| File | Covers |
|------|--------|
| `tests/test_privacy.py` | Switch persistence and permissions, listeners, quiet hours across midnight, `listening_allowed`. |
| `tests/test_json_lines.py` | Append/read, trimming, failures logged, activity entries. |
| `tests/test_control_api.py` | Token and loopback, status, privacy and the refused camera, MJPEG frames and stop on privacy, peeking steps and limits, awake head turns, sleep/wake, faces, token file. |
| `tests/test_console.py` | `record_loop` drops mic audio when listening is not allowed. |
| `tests/test_moves.py` | Peek while asleep, expiry, replace, wake, go to sleep; tracking refused while private. |
| `tests/test_eink_display.py` | Resting card swap, battery voltage. |
| `tests/test_whatsapp_calls.py`, `tests/test_quick_commands.py`, `tests/tools/test_take_photo.py` | Activity entries for calls (with seconds, missed, declined), voice notes, photos; incoming calls declined during privacy and quiet hours; `CallManager.linked`. |
| `tests/admin/` | Records, people (round trip through the app's own loaders), settings (including the GPT-Live keys: choices the app's config accepts, secrets refused, switching back keeps `GEMINI_LIVE_MODEL`), Web Push (RFC 8291 vector, VAPID signature), notifier and watch, app link, the server's guard and every route. |
| `tests/admin/test_game_cards.py` | Every game in the catalog has a Games-tab card on a shelf and its art; the kids' games are on the little ones' shelf. |
| `tests/admin/test_wake.py` | The wake summary, clips to check and their audio, answers (bad, unknown, already answered), missed and takes relayed, switch/keep/undo with the restart now, when free or on start; the reminder bundled, once a day, after quiet hours, nothing when nothing waits, the proposal marked only when delivered, the voice refresh, the payload's actions. |

Commands run and results are recorded in the plan's progress log.
