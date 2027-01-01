# Feature documentation

Feature documents explain behavior that exists in the application and how a
future agent can safely extend it. Read the relevant feature document before
modifying a major or cross-cutting feature, and update it in the same change as
the implementation.

## Index

| Feature | Document | Status |
|---------|----------|--------|
| GPT Live provider | [openai-live-provider.md](openai-live-provider.md) | conversation + standby accepted |
| Household memory | [household-memory.md](household-memory.md) | M1–M2 user accepted; M3 daily tidy-up default off; synthetic Luna review passed; live follow-up pending |
| Gemini Live provider | [gemini-live-provider.md](gemini-live-provider.md) | in-progress |
| Gemini Decision 2 (multimodal game judgments) | [gemini-decisions.md](gemini-decisions.md) | in-progress: decisions helper, Action & Sound Simón Dice, Freeze Dance, Big Brain audio judge |
| Hybrid runtime | [hybrid-runtime.md](hybrid-runtime.md) | in-progress |
| Hats and cards (NFC accessory kit) | [nfc-hats.md](nfc-hats.md) | in-progress: hats in use; story and game cards not yet tried on the robot |
| Timers and alarms | [timers.md](timers.md) | in-progress: built and tested, living-room try pending |
| Event-loop watchdog | [loop-watchdog.md](loop-watchdog.md) | in-progress: logs the stack of whatever blocks the asyncio loop for 30 s |
| Microphone health | [microphone-health.md](microphone-health.md) | in-progress: rebuilds a sound pipeline that lost the microphone; not yet on the Mac mini |
| Stories on the phone | [phone-stories.md](phone-stories.md) | in-progress: deployed 2026-12-18; not tried on a phone yet |
| Games | [games.md](games.md) | in-progress: game host and color hunt built and tested; not yet played on the robot |
| Big Brain (team quiz show) | [big-brain.md](big-brain.md) | in-progress: played twice on 2026-11-01 and fixed after each; Hogwarts (Harry Potter), Middle-earth (Lord of the Rings), Galactic (Star Wars) and Disney editions |
| Scribble Rush (drawing race) | [scribble-rush.md](scribble-rush.md) | in-progress: built and tested with fakes on 2026-11-01; not yet played, vision guesses not yet measured on real drawings |
| Sheeple (survey party game) | [sheeple.md](sheeple.md) | in-progress: built 2026-11-01 and deployed with a 636-board survey bank; not yet played |
| Ballpark (range-guessing party game) | [ballpark.md](ballpark.md) | in-progress: built and tested 2026-11-05 with 149 fact-checked questions; not yet deployed or played |
| Detectives (mystery party game) | [detectives.md](detectives.md) | in-progress: built and tested on the laptop (two adult cases, one kids' case); not deployed or played |
| Local ambient context | [ambient-context.md](ambient-context.md) | in-progress |
| Local audio backends | [local-audio-backends.md](local-audio-backends.md) | in-progress |
| Simulator speaker output bypass | [simulator-speaker-output.md](simulator-speaker-output.md) | in-progress |
| Local transcript wake word | [wake-word.md](wake-word.md) | in-progress |
| Wake cue (antennas) | [wake-cue.md](wake-cue.md) | in-progress |
| Wake clip capture | [wake-clip-capture.md](wake-clip-capture.md) | in-progress |
| Conversation record | [conversation-record.md](conversation-record.md) | in-progress: built 2026-11-05, recording on the Mac mini |
| Deterministic local intents | [local-intents.md](local-intents.md) | in-progress |
| Speaker following | [speaker-following.md](speaker-following.md) | in-progress |
| Speech gestures | [speech-gestures.md](speech-gestures.md) | in-progress: gestures on what Reachy says live 2026-12-02; reactions to what people say live too |
| Face recognition | [face-recognition.md](face-recognition.md) | in-progress |
| Voice recognition (adults-only checks) | [voice-recognition.md](voice-recognition.md) | in-progress: live 2026-12-02 |
| Home lights (IKEA, Tuya) | [home-lights.md](home-lights.md) | in-progress |
| AI usage and cost tracking | [usage-costs.md](usage-costs.md) | in-progress |
| TV control (Android TV) | [tv-control.md](tv-control.md) | in-progress |
| Quick commands (no cloud) | [quick-commands.md](quick-commands.md) | in-progress |
| Music on a Bluetooth speaker | [music-speaker.md](music-speaker.md) | in-progress |
| E-ink display (TRMNL) | [eink-display.md](eink-display.md) | in-progress |
| Phone admin app, privacy switch, quiet hours | [phone-admin-app.md](phone-admin-app.md) | running on the Mac mini; phone checks pending |
| Photos and messages to WhatsApp | [whatsapp-photos.md](whatsapp-photos.md) | in-progress; photos checked live on the Mac mini; family messages checked live |
| Home controls (admin app Devices tab: routines and their editor, lights, TV, music) | [home-controls.md](home-controls.md) | in-progress: on the mini 2026-11-12; Devices tab and routine editor tested with fakes |
| Intercom and "Be Reachy" (admin app) | [intercom.md](intercom.md) | in-progress: built and tested with fakes 2026-11-10; not yet tried on the robot |
| WhatsApp calls through Reachy | [whatsapp-calls.md](whatsapp-calls.md) | in-progress; outgoing calls checked live; incoming calls built (stage 3), live check pending |
| Skill tools (progressive tool disclosure) | [skill-tools.md](skill-tools.md) | in-progress |
| Maribel hand-off (Grok Bot) | [maribel-handoff.md](maribel-handoff.md) | in-progress |
| Changes to Reachy by voice (Claude in T3 Code) | [claude-code.md](claude-code.md) | in-progress: built and tested with a fake T3 2026-12-02; T3 commands checked on the mini; new stories by voice too |

Do not describe planned architecture as shipped behavior. The living
implementation plan in [`../plans/reachy-hybrid-household-companion.md`](../plans/reachy-hybrid-household-companion.md)
is the source for work that has not landed yet.

## When a feature document is required

Create or update one when a change introduces or significantly changes:

- a user-facing flow or runtime mode;
- a provider, audio path, VAD/STT boundary, tool dispatcher, or AI pipeline;
- persistent data, configuration, or a privacy/security invariant; or
- a cross-cutting extension point another feature will depend on.

Trivial fixes, cosmetic-only changes, and pure test/tooling changes normally do
not require a new feature document, but a regression test is still required
for a bug fix.

## Required contents

Copy [`_template.md`](_template.md) and include the overview, user behavior,
architecture/data flow, canonical files and contracts, configuration, safe
extension points, constraints/gotchas, failure modes, dependencies, and an
exact test inventory. Add a dated changelog. Keep the document focused; split
an area only when one document becomes difficult to navigate.
