# Plan: Hats (NFC accessory kit)

- Status: `in-progress`
- Last updated: 2026-12-31
- Feature doc: [nfc-hats.md](../features/nfc-hats.md)

## Scope

Eduardo got Pollen's NFC kit for the Lite (2026-12-19) and asked for hats to change Reachy's voice and personality
first. Milestone 1: a hat on his head makes him play its character in its voice from his next conversation until it
comes off; the pack's three hats work as they come; the admin app gives a hat another character or clears it.

## Assumptions

- The Mac mini's daemon is updated to 1.15 or later (Reachy Mini Control) before the kit is plugged in. Older
  daemons can take the kit's board, which shares the Lite motor controller's USB IDs, for the motors.
- The pack's hats carry `hf_captain_circuit`, `hf_chef_bot_appetit` and `hf_queen_antennette` (Pollen's docs: each
  hat "comes linked to a personality of the conversation app").
- The app does not need SDK 1.15: it only calls the daemon's HTTP routes. The `<1.13` pin moves separately
  (`goto_target` raises `MoveBusyError` from 1.14).
- No new dependency (urllib in the app, httpx already in the admin app).

## Decisions

- **Layer, don't swap.** Pollen's app replaces the personality; here the hat's character is added to the household
  profile so Spanish, the kids, stories, tools and memory stay. Chosen for a family robot; revisit if a hat should
  ever fully replace him.
- **Apply on the next conversation**, closing any open one, through the existing personality-change restart path,
  instead of switching voices mid-session.
- **A voice per provider** for each hat (`voice = { gemini = ..., openai_live = ... }`): the house switched to GPT-Live,
  whose voice names differ from Gemini's.
- **Hats override his tone** (2026-12-19, after the first try: "he still talks normally but says oh lala"): the
  household profile keeps his character to one reply in four, so the hat section now replaces his usual voice and
  personality in every reply, and the characters were rewritten as big comic acts for the kids.

## Implementation order

1. `nfc_hats.py`: tag format, watcher, worn hat. Done.
2. Instructions and voice: `prompts.py`, `LocalStream.get_startup_voice`. Done.
3. `main.py`: start/stop the watcher, restart and amazed move on a change. Done.
4. Hat characters rewritten for the household: `captain_circuit`, new `chef_bot_appetit` and `queen_antennette`.
   Done.
5. Admin app: `/api/hats` routes and the Hats sheet. Done.
6. Update the daemon on the Mac mini and deploy. Done (2026-12-19).
7. A new hat wakes him to greet in character (Eduardo, 2026-12-19: "yes build it, keep hat off silent"): an opening
   note on `HybridRuntime.activate`, `HatGreetings` for when, taking a hat off stays silent. Done.
8. Install the kit and try the three hats with the kids.

9. Story and game cards (Eduardo, 2026-12-31): card in plays, card out pauses; written from the admin app. Built and
   tested; the book hat's reading distance (about 4 mm) is being checked with a test print.

## Acceptance criteria

- A card slid into the book hat plays its story within a few seconds; out, it pauses; back in, it plays on.
- Putting the crown on wakes him and Queen Antennette greets whoever did it; the next "Richie" is answered by her in Kore's voice, in Spanish, and lights,
  timers and stories still work; with it off, the next is his own voice and character.
- A hat knocked askew does not end a conversation.
- The admin app shows the hat on his head and can give it another character or clear it.
- With no reader the app runs as before.

## Risks

- A hat greeting opens a cloud session; kids swapping hats could open many. Bounded to one greeting per 30 s.
- The GPT-Live hat voices were chosen by name without hearing them; swap any that do not fit.
- The amazed move may be too much if hats go on and off often; drop it if it is.

## Test strategy

Unit tests for the tag format and every watcher transition with a fake reader and clock; instruction layering and
the voice precedence on a real `LocalStream`; admin hat logic against a fake daemon; the admin routes with the
daemon down. Hardware check after install (step 6).

## Documentation updates

Feature doc `docs/features/nfc-hats.md`, README "Hats" section, plans and features indexes.

## Progress log

| Date | Step | Notes |
|------|------|-------|
| 2026-12-19 | 1–5 | Built on branch `feat/nfc-hats`. Daemon 1.16 source read: tags via `GET /api/nfc/tag`, no push events, absence declared after 3 missed 0.2 s polls. Lint and types clean; 3826 tests pass, 4 hybrid capture tests in `test_console.py` fail the same on `main`. Not tried on hardware: kit not installed yet. |
| 2026-12-19 | 6 | Daemon on the Mac mini upgraded 1.11.0 → 1.16.0 in Reachy Mini Control's venv (winnie-nfc 1.1.0 added); motors found, `/api/nfc/status` answers `NO_BOARD` with no kit; hats deployed (446dcaf2) and `reachy-admin` restarted. |
| 2026-12-19 | 7 | Hat greeting built on `feat/hat-greeting`. |
| 2026-12-19 | 9 | Kit installed; hats work but the characters were tame and on GPT-Live the voice never changed (Gemini names). Hat framing overrides his tone, characters rewritten, voices per provider. |
| 2026-12-19 | 10 | All hat characters male: the crown (tag `hf_queen_antennette`, kept so the pre-written tag works) plays King Antennón, voices Puck / hornero. Greeting spacing 30 s → 5 s: the log showed swaps 6 s and 25 s apart ended the conversation with no greeting. |
| 2026-12-19 | 11 | Sting per hat (ElevenLabs, `--set hats`) played the moment it goes on, before the greeting (which takes 3–5 s). Caribbean pirate, Castilian aristocrat king (voice lino). |
