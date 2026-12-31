# Feature: Games

- Status: `in-progress` (built and tested on the MacBook; not deployed or played on the robot yet)
- Last updated: 2026-12-08 (removed la gallina loca and the number race)
- Plan: [games.md](../plans/games.md)

## Overview

Reachy plays games with the household, started by name in Spanish or English, and they all start, pause and
end the same way. A game runs on the Mac mini with no Gemini session open: the room is already transcribed
locally, the lines are cached by the reply voice, and only narrow judgments go to the cloud (Jev on a camera
frame, a small fraction of a cent).

Three games so far. The Spanish is Venezuelan (2026-10-31): "listo", "bueno", "una media", "un carrito",
"rosado", "cachetes"; "ya va" pauses, and "listo", "chévere", "dale" say yes.

Two finding games on one engine (`games/hunt.py`):

- the **color hunt** ("juguemos a los colores", "let's play color hunt"): Reachy names a color, a tune speeds
  up for 30 seconds, and the children show him something of that color;
- the **treasure hunt** ("juguemos a buscar tesoros", "let's play treasure hunt"): Reachy names something
  from around the house (a ball, a shoe, a Lego, an animal, something round), the screen shows a drawing of
  it, and they have 60 seconds to find it and show it.

And **Simón dice** ("juguemos a Simón dice", "let's play Simon says"): Reachy names a still pose ("Simón dice:
¡tócate la nariz!"), the screen shows a child doing it, and the camera checks they do it and hold still.

**Game lights** (`games/lights.py`, since 2026-11-15): the home's color lights (today only the TV strip; the
white ceiling lights and the plugs never take part) light up at a game's big moments, then go back as they were:

| Game | Moment | Effect |
|------|--------|--------|
| Color hunt, treasure hunt | Found it | three green flashes |
| Big Brain | A bomb square is picked | 3 s red glow |
| Big Brain | The bomb blows up (wrong or silent) | three red flashes |
| Big Brain | A team buzzes in | 3 s glow in that team's color, so the room sees whose answer it is |
| Big Brain | A right answer | three flashes in the team's color (the teams are red, blue, green, yellow) |
| Big Brain | One team wins | three flashes in the winner's color |
| Detectives | The reveal starts | 3 s purple glow |
| Detectives | Solved / unsolved | three green / red flashes |

**Room moods** (the dimmable white lights, today the seven IKEA ceiling lights): only lights that are on when the
game first touches them take part, and each dims to a share of its own level, so the room never lights up for a
game and comes back exactly. A game declares its mood (`Game.ambience`): Big Brain, Detectives, Sheeple and
Ballpark play at "show" (45%); stories (since 2026-11-25, at the household's request; they dimmed to "cozy", 30%),
the camera games and Scribble Rush (drawings held up to the camera) leave the lights alone. The host sets the mood at the start and again on resume. Big Brain's bomb and the
Detectives reveal drop to "tense" (15%) and back; a winner gets "party": three pulses to full and down to 25%, then
the game's mood again (Sheeple, Ballpark and Scribble Rush too, with a flash in the winning team's color).

A flash goes bright then dim (100% then 15%) rather than on and off, which the strip does slowly and unreliably.
The first effect in a game saves each color light as its system reports it, including its color (the Tuya strip
reports it in color mode; a DIRIGERA color bulb would not yet, and would go back on or off only). Every effect ends
by putting the lights back, and so do a pause and the end of the game: the saved color first (which also lights
it), then off again if it was off, so the strip's next plain "on" still shows the household's color. Effects run
in the background, one at a time: a newer one waits for the current step of the last one and replaces it. A light
that fails is logged and skipped; the game never waits on the lights. The camera games flash only after a find,
so the colored light never tints what the camera checks.

Out of scope for now: lights in Scribble Rush, Sheeple, Ballpark and Simón dice, pausing camera
games when nobody is in view, writing practice on the host, and every other game from the 2026-10-30 brainstorm.

Big Brain, the team quiz show played on phones, runs on the same host and has its own page:
[big-brain.md](big-brain.md). It adds `GameServices.say_audio` (recorded speech played as Reachy's line, through
`request_announcement(..., audio=...)`), which any game can use for a recorded voice.

**Scribble Rush**, the drawing race Reachy guesses with a vision model, uses Big Brain's phone server with its
own page: [scribble-rush.md](scribble-rush.md).
**Sheeple**, the survey game played on phones, has its own page too: [sheeple.md](sheeple.md). So does
**Ballpark**, the range-guessing game on phones: [ballpark.md](ballpark.md).

Detectives, the mystery party game played on phones, also runs on the host and has its own page:
[detectives.md](detectives.md).

**Story mode** runs on the same host too. Richie tells a classic story (Los tres cerditos, El nabo gigante, Ricitos de Oro, Los músicos de Bremen, La gran carrera, ¿Dónde está Bigotes?, La monedita de plata, La Befana, El Cascanueces, Cenicienta, Jack y los frijoles mágicos, La pulga y el piojo, Los tres chivitos, El patito feo, El hombrecito de jengibre, Tío Tigre y Tío Conejo, La gallinita roja, El gato con botas, El león y el ratón, Blancanieves) in Spanish or
Italian, and the kids knock, shout, blow, copy moves and pick small things. Each story is a data file under
`stories/`, and its audio is recorded ahead of time by `scripts/story_build.py`. Plan:
[story-mode.md](../plans/story-mode.md). Stories are catalog entries with `kind="story"`, and Italian is used only
for them.

**The kids' story limit** (asked by Eduardo on 2026-12-02, after days of 7–10 stories, mostly chained through
"¿Otro cuento?"): the kids may start 3 stories before noon and 3 after (`games/story_limit.py`).

- Counted: every story started by voice (quick command or Gemini) or by a yes to "¿Otro cuento?", in either
  language. One ended within 2 minutes of playing is given back. The count is kept in
  `game-data/stories-told.json`, so a restart does not reset it.
- Not counted, and allowed past the limit: a story Eduardo or Adriana asks for (the adults-only check: their voice
  on the request; past the limit also the camera, up to 8 s, as for calls and Claude), and Play in the admin app.
- With stories left, only the voice is checked (no wait), to tell whether a parent asked. Past the limit the
  camera looks too, so a refused kid waits up to 8 s for the answer.
- The kids' third story starts with the narrator's "Este es el último cuento de esta mañana / de hoy". At its end
  "¿Otro cuento?" is not asked, just goodbye.
- After a story a parent started past the limit, "¿Otro cuento?" is asked. Another story starts only when a parent
  is heard or seen as it is answered. Otherwise the narrator says "Ya les conté tres cuentos esta mañana. ¡En la
  tarde les cuento más!" (or "…esta tarde. ¡Mañana les cuento más!").
- A kid asking past the limit hears the same line in Richie's own voice (the quick command's reply, or Gemini told
  to say it word for word). Nothing is offered, and the start question is not asked.
- The Stories tab in the admin app shows "Kids' stories this morning: 2 of 3".
- The kids cannot be told apart by voice, so the limit is for the whole room.

A story's `excited` and `dance` moves are recorded dances (`dance3`, `dance2`). Since 2026-11-20 every recorded dance
plays at half its swing (`SOFTENED_MOVES` in `dance_emotion_moves.py`): at full size Reachy tipped over during La
monedita de plata. The rhythm, the length (17–18 s) and the antennas stay the same. Tested in
`tests/test_moves.py` (`test_recorded_dances_swing_half_as_far`, `test_other_emotions_keep_their_full_swing`).

## User-facing behavior

- **Starting by voice:** "Richie, juguemos a los colores" / "vamos a jugar al juego de los colores" / "let's
  play color hunt" / "play the color game". Reachy asks first, with a one-line pitch: "¿Jugamos a los
  colores? Yo digo un color y tú me traes algo de ese color." "Sí", "vale", "dale", "yes", "ok", or a pat on
  his head starts it; "no" gets "Bueno, otro día."; silence or anything else (30 s) starts nothing. The yes
  guards against starts from the TV or chatter. "Juguemos" alone asks "¿A qué jugamos? Puedo jugar a los
  colores."; answering with a game's name starts it. "Play Coldplay" stays music.
- **Starting through Gemini:** the `play_game` tool is always offered. Gemini must read a game's rules
  (`action=rules`) before it may start it (`action=start`, refused otherwise or after 5 minutes), so it always
  asks first; then it says "¡Vamos!" and ends the conversation, and the game runs locally.
- **Starting from the phone:** the admin app's Games tab has a card per game; Play starts it at once (the tap
  is the yes) in the language and Kids mode chosen there, and wakes Reachy if he sleeps. Kids mode reaches the
  game as `GameContext.kids` (the phone lobby can still switch it). Voice starts work as before, without kids
  mode. While a game runs, Home and the Games tab show it with Pause or Resume, End, and its join QR code
  (`GameContext.join_url`, drawn by the admin server at `GET /api/game/qr`).
- **Starting by card:** a story or game card slid into Reachy's book hat starts it, and taking it out pauses it
  ([hats and cards](nfc-hats.md)). The card is the yes; a story it starts counts as the kids'.
- **Language:** the game speaks the language it was asked for in.
- **While a game plays:** Spotify is paused (and not resumed afterwards), the game owns the e-ink screen (the
  music card waits), other announcements (Maribel's replies) wait until the game is paused or over, and the
  `home_lights` and `spotify_control` tools refuse changes.
- **Pause:** "pausa", "espera", "para el juego", "pause", "wait" heard without his name; or his name alone, or
  an antenna bend: "Pausa. ¿Seguimos o terminamos?". The screen shows a pause sign, PAUSA, the game's name and how to go on; timers stop; the
  head is held still so a pat resumes. "Seguimos", "continue", "sí" or a pat plays on. 10 minutes paused ends
  the game. An incoming WhatsApp call pauses it.
- **Quit:** "se acabó el juego", "terminamos", "ya no quiero jugar", "stop the game", "game over" (with or
  without the name), or End in the admin app: "Listo, se acabó el juego." A bare "para" or "stop" does not
  count (children shout it in games).
- **Other requests mid-game:** "Richie, enciende la luz" gets "Estamos jugando a los colores. ¿Lo
  terminamos?". Yes ends the game and then turns the light on (as if just asked: quick command or Gemini); no,
  or 20 s of silence, plays on.
- **After a game:** the screen shown before comes back, the head moves freely again, Reachy listens as usual.
  A game nobody plays for 5 minutes ends by itself.
- **"¿Otra vez?" (the three kids' games):** the answer is read loosely, as children answer: a yes anywhere in
  it ("¡Sí, otra, otra!", "yes yes", "one more time") plays again; another kids' game named anywhere ("no, ¡el
  tesoro!", "Simón dice", "the color game") ends this one without a goodbye and starts that one at once, in the
  same language; "otro juego" / "something else" asks "¿A cuál? ¿A los colores, a buscar tesoros o a Simón
  dice?"; a no ("no", "ya no", "chao") ends with "¡Gracias por jugar!". When a yes and a no are both there, the
  first one wins. An answer that says none of these, or that the speech model could not read, gets "¿Otra
  vez?" once more; silence for 12 s ends the game. Only the kids' games switch this way: other games are started
  by asking Reachy as usual.

### The color hunt

- Each round: "¡Busca algo ROJO!", the screen shows ROJO inside the kids' frame, "Busca…" on a tab at the top and a tray of five stars, and a staccato tune
  plays, speeding up from 100 to 180 BPM over 30 seconds of play.
- About twice a second a camera frame that changed (or one every 1.5 s if nothing did) goes to Jev:
  "is someone holding an object up to the camera?" (a Noul) and "what is its main color?" (a Choice).
- Two of the last three frames held up (≥ 0.5) with the target's color find it: the tune stops, a happy
  move, "¡Sí! ¡Rojo!", a filled star.
- Eleven colors, each accepting its neighbors (generous on purpose, chosen 2026-10-31; Reachy's camera
  shows red and hot pink as orange): rojo (red, orange, pink), naranja (orange, red, yellow), amarillo (yellow,
  orange), verde (green), azul (blue, purple), morado (purple, pink, blue), rosa (pink, red, orange), marrón
  (brown, orange, black), blanco (white, gray), negro (black, gray, brown), gris (gray, white, black).
  Purple, brown and gray were not in the camera spike.
- A sure color outside the group (≥ 0.7) is named at most every 5 s: "Mmm, eso es azul. ¡Busca algo rojo!".
- A color already in view when the round starts (a bottle on the table) counts only after it has left.
- Time up: "¡Se acabó el tiempo! Era el rojo." Nobody loses. After five rounds: "¡Tres estrellas!",
  "¿Otra vez?" (see above): yes plays five more, another kids' game starts that one, otherwise "¡Gracias por
  jugar!" and the game ends.

### The treasure hunt

- Things at home: una pelota, un zapato, una media, un libro, un peluche, un carrito, una cuchara, un vaso,
  una gorra, una muñeca, un Lego, un creyón o un lápiz, and the kids' favorites (asked for 2026-11-03): un
  autobús, un avión, una olla o un sartén (real or toy), un libro de Buscando a Wally (its cover, or a page
  crowded with tiny people), un Bluey and un Spider-Man (a toy, a book, a picture or clothes with them on it). They
  come up as often as the rest. Groups: un animal, una fruta, algo con
  ruedas, algo redondo, algo cuadrado, algo blando, algo con letras, algo más pequeño que tu mano. No letters
  ("algo que empieza con P") and no combinations ("algo verde y redondo") yet. No repeats within five rounds.
- The screen shows a drawing of the thing on the left (for the 2-year-old) and its name on the right. The
  drawings are made once by the image model (about $0.03 each, 24 of them; the last two groups have none;
  Bluey and the Wally book are drawn as themselves, three good drawings out of three tries; Spider-Man is
  refused by gpt-image and Gemini's image model alike, however he is described, so his is a spider web with a
  friendly spider. The Spider-Man hands pose draws fine, as it shows only a child)
  and kept in `game-pictures/` beside the display cache, apart from the gallery's drawings. The first game
  draws the missing ones in the background; until a drawing exists its rounds show the name alone. A drawing
  is kept by its subject, so changing the subject draws it again: "a children's picture book" came out as an
  elephant (an illustration from one), so the book is now "a closed hardcover book, seen at an angle".
- Jev is asked "is the object held up {a ball of any kind}?": ≥ 0.6 counts (two of the last three frames). Held
  up surely (≥ 0.7) and surely not it (≤ 0.15): "Mmm, eso no. ¡Busca una pelota!", at most every 5 s. These two
  thresholds were not tested on real frames.
- Rounds last 60 s with the same tune speeding up; "¡Se acabó el tiempo! Era una pelota." when nothing is found.

### Simón dice

- 57 still poses Jev judges from one frame (no sounds or movement, chosen 2026-10-31): face and head (tócate
  la nariz, tápate los ojos, pon cara de bravo, saca la lengua, mira hacia arriba, cara de pez, cachetes de pez
  globo, hazte el dormido…), arms (levanta los brazos, haz el avión, saca músculos, brazos de zombi, T-rex,
  trompa de elefante, vuela como superhéroe…), hands and fingers (pulgar arriba, un corazón con las manos,
  cachos de toro, enséñame dos dedos, orejas de conejo, manos de Spider-Man, bigotes de gato…) and the whole body
  (agáchate, siéntate en el piso, párate en un pie, voltéate de espaldas, haz una estrella, pose de superhéroe,
  flamenco…). The ten newest were added 2026-11-03: Spider-Man hands, which the kids asked for, and superheroes,
  animals and silly faces Eduardo picked; still no trick rounds (he chose to keep it simple). `games/simon_says.py` `POSES` has each one's words,
  what Jev is asked ("Is a person in `frame` touching their nose with a finger?") and its drawing.
- Eight poses a game, random, close-up ones first; before the first whole-body pose "¡Da un paso hacia
  atrás!", after the last "¡Ahora acércate!". For "mira hacia arriba" and "mira hacia un lado" Reachy turns his
  head too, and back after.
- Each pose: "Simón dice: ¡tócate la nariz!", the screen shows a drawing of a child doing it (for the
  2-year-old; the 57 drawings are made once like the treasure ones) beside short words, then 8 s of play for
  two of the last three checked frames to show it (≥ 0.6, untested on real frames). Done: a cheer ("¡Muy
  bien!", "¡Eso!", "¡Chévere!", "¡Perfecto!"), a happy move, a star. Not done: "¡Así! Mira la pantalla." and on.
  Nobody loses; "¡Ocho estrellas!" and "¿Otra vez?" at the end. No trick rounds (without "Simón dice") yet.

### Recorded voice, sounds and music (the three kids' games)

Built 2026-11-02 so the games stop sounding flat after a few rounds, while staying easy on adults nearby.

- **Richie's lines are recorded** with ElevenLabs in "Richie kids host" (voice `o5eAiNLN0h2ipUCjBmju`, designed
  2026-11-02 as an upbeat preschool-TV presenter, option C take 1 of three designs Eduardo heard), two or three takes of every
  moment (`games/kids_lines.py`, 176 moments, 381 takes per language), never the same take twice in a row:
  an opening per game, round intros ("¡Primera ronda!", "¡Otra!", "¡Última ronda!"), every color, thing and
  pose said two or three ways, finds, "eso es azul", time up, one nudge halfway through a treasure round
  ("¿Dónde estará?"), "¡Rápido!" for the last 10 s of a round, stars up to eight, "¿Jugamos otra vez?" and
  goodbyes. Spanish is Venezuelan and gender-neutral. Lines carry audio tags; nothing shown has them.
- **Sounds**: a jingle opens each game, a whoosh before each round, a sparkle on a find and a twinkle for the
  star, a soft boing for a wrong thing, a slide whistle at time up, a shutter for a pose, tiptoes for "un paso
  atrás", a short celebration before the stars.
- **Music bed**: quiet searching music during a hunt round that turns faster for the last 10 s, and bouncy
  "freeze" music while children hold a pose. It replaces the beep tune and stops by itself while Richie
  speaks or listens.
- **Levels**: every sound is levelled by loudness (ElevenLabs' takes differ by 15 dB or more): sounds at
  -24 dB RMS, jingles -22, the music bed -33, against about -20 for the voice.
- **Without the recordings** (or any one clip), the games say the old lines in Richie's everyday voice and
  play the beep tune, exactly as before.

### Hearing game answers

- What is said right after a game's question (a buzzed answer, a Sheeple guess, a Detectives question, a
  child's name, "¿Otra vez?") is transcribed by **ElevenLabs Scribe v2** (`scribe_stt.py`), sent as raw 16 kHz
  PCM. If Scribe fails or takes more than 3.5 s, the local request model (Qwen3-ASR 1.7B) hears it instead.
  Before, Qwen heard every answer, and the room overruled it a few times a game (9 times in 8 Big Brain games
  on 2026-11-01).
- Each game tells the speech model which words to expect (`GameServices.hint_answers`), sent as Scribe
  keyterms: Big Brain the whole board's answers (each clue's answer, then the forms it accepts; never one clue
  alone, so a wrong answer is not pulled toward the right one), Sheeple each board's answers in both languages,
  Detectives the characters' names and the evidence. At most 100 are sent:
  more would bill each answer as at least 20 s. The host clears them when a game starts and ends.
- Only game answers go to the cloud (Eduardo agreed on 2026-11-03: they are game words, not conversation).
  Everything else Reachy hears stays on the Mac mini. `GAME_ANSWERS_SCRIBE=false` turns it off; without
  `ELEVENLABS_API_KEY` the local model hears everything.
- Cost: about $0.004–0.006 a minute plus 20% for keyterms, so 1–2 cents for a game's 2–3 minutes of answers.
  It draws on the same ElevenLabs credits as the host voices. The log keeps counts only (seconds, characters,
  hints, milliseconds), never words.

### What the screens look like

Every game screen is drawn for the TRMNL's four greys and for reading from across the living room: flat greys or
bold patterns (no gradients), outlines of 3 px or more, Atkinson Hyperlegible for words and Anton (a condensed
poster face, OFL) for game names, numbers and big titles.

- **The kids' games** share one frame: a thick rounded border with the caption ("Busca…", "Simón dice…") on a
  black tab over its top edge, the word as large as it fits (up to three lines, never cut), and the stars on a
  light-grey tray: won stars solid black, the rest white in a dark-grey outline (two rows when there are eight).
  With a drawing, the drawing fills the left and the word and stars the right.
- **Paused** (any game): a black pause disc beside PAUSA, the game's name on a grey pill, how to go on, and
  striped bands top and bottom.
- **The party games** (Big Brain, Sheeple, Scribble Rush, Detectives, Ballpark) share a header: a black band with
  the game's icon and name, a status pill on the right (points, round), and the game's motif under it (marquee
  bulbs, wool, a checkered flag, crime-scene tape, a measuring tape). Join screens keep the QR code exactly as large as before on white,
  with a black panel beside it: title, "scan to play" pointing at the code, the six-letter code as tiles, and the
  teams or players. Teams are told apart by shape and fill as well as name: red a black circle, blue a striped
  square, green a dark-grey triangle, yellow a light-grey diamond. Shared helpers live in `eink_display.py`
  (`_game_header`, `_badge`, `_pill`, `_pattern`, `_draw_star`, `_star_rows`, `_big_words`) and the team tiles and
  join screen in `games/big_brain_screens.py`.

## Current architecture

```mermaid
flowchart LR
  Room[Room transcript, no name] -->|room listener| Host
  Quick[Quick command: juguemos a X] -->|offer, addressed| Host
  Gate[Wake no quick command took] -->|cloud gate| Host
  Tool[Gemini play_game rules then start] --> Host
  Admin[Admin app Games tab] -->|control API /game| Host
  Host[GameHost: asking, playing, paused] --> Game[ColorHunt.play]
  Host --> Services[GameServices: speak, ask, show, tune, head, music, camera, Jev]
  Game --> Services
  Services --> Runtime[HybridRuntime: announcements, ambient audio, hold]
```

- The host (`games/host.py`) runs one game at a time: `offer` asks, `start` begins (pausing music and saving
  the screen), `heard` takes room transcripts, `addressed` takes every request by name while a game runs (and
  the start answer while asking), `pause` / `resume` / `end`, and a watch loop (every 50 ms) for pats, playing
  time, a ringing call and the idle and pause timeouts.
- A game is one coroutine, `Game.play(context)`. `GameContext.sleep` counts playing time only and
  `GameContext.playing()` blocks while paused, so a paused game's timers and tune stop by themselves.
- Hybrid runtime hooks: `set_room_listener` (games first, then writing practice), `set_cloud_gate` (a wake no
  quick command took reaches the host before Gemini; his name alone pauses), `set_announcement_hold` (other
  announcements wait while a game plays; game lines are marked `game=True`), `request_announcement(...,
  on_spoken=)` (a line has been heard: the tune starts after it), `play_ambient_audio` (the tune, accepted
  only while Reachy waits for his name; a wake clears it), `request_when_free` (the request a game ended for)
  and `loop` (the control API schedules game actions on it).
- Jev requests go through `jev.py`, shared with web pictures, and are recorded as `game_check` (the color hunt's
  first day as `game_color_check`).

## Canonical files and contracts

| Area | File or interface | Responsibility / contract |
|------|-------------------|---------------------------|
| Names and words | `games/catalog.py` | `GAMES`, `parse_game_request(text)`, `find_game`, `words`, the YES / NO / PAUSE / RESUME / QUIT word sets (whole transcripts, normalized); `KIDS_GAMES`, `again_answer(text, playing)` (a game key, `STOP`, `ANOTHER_GAME` or None; cues anywhere, the first of a yes and a no wins) |
| Host | `games/host.py` | `GameHost(services, factories, stories=None)`: `request` (a spoken request: a story past the limit is refused, else `offer`), `offer`, `story_asked() -> True parent / False kids / None refused`, `no_more_stories(language)`, `start(key, language, kids, by_parent=False) -> str | None` (refuses a kids' story past the limit; counts it otherwise), `heard`, `addressed`, `pause`, `resume`, `end`, `holding`, `status`; `host_phrases()` for the speech cache |
| Story limit | `games/story_limit.py` | `StoryLimit(path, now)`: `left()`, `told()`, `morning()`, `count(key) -> stamp`, `uncount(stamp)`, `status()` (in the host's `status()["stories"]`); `PER_HALF` 3, `NOON` 12, `COUNTS_AFTER_S` 120; `GameServices.parent_spoke(look)` and `GameContext.stories` / `by_parent` / `next_by_parent` |
| Game lights | `games/lights.py` | `GameLights(home).effect(kind, color)` (`glow` 3 s or three `flash`es, a `LIGHT_COLORS` name), `.mood(name)` (`show`, `cozy`, `tense`, `party`; exposed as `GameServices.room`, with `Game.ambience` set by the host) and `.restore()`; exposed to games as `GameServices.light` / `restore_lights` (no-ops without a home hub); the host restores on pause and at the end |
| Game interface | `games/base.py` | `GameServices` (wired in `main._build_games`), `GameContext` (`next_game`: set by a game as it ends, the host starts it), `Game` (`phrases`, `play`, `heard`, `paused`) |
| Finding engine | `games/hunt.py` | `Hunt` (rounds, tune, frame loop, two-of-three, already in view, wrong line), `ask_again(context, audio) -> next game or None` (all three kids' games; asked twice at most, `AGAIN_LISTEN_S` 12 s to start answering), `Check`, `HELD_QUESTION`, thresholds from the 2026-10-31 spike |
| Color hunt | `games/color_hunt.py` | `ColorHunt`, `TARGETS` (accepted Jev answers per color), `color_hunt_phrases()` |
| Simón dice | `games/simon_says.py` | `SimonSays`, `POSES` (words, Jev question, drawing, whole body, head gesture), `pose_drawings()`, `simon_says_phrases()` |
| Kids' audio | `games/kids_audio.py`, `games/kids_lines.py` | `KidsAudio(folder, LINES)`: `say(context, *moments, sounds, after)` (one recorded line with sounds, or Richie's voice), `ask(context, moment, seconds, listen_s=)` (the answer's text), `play_music(context, pick, until)`, `leveled`, `loopable`; `LINES[moment][language]` takes with tags, `TAGS`. Data in `game-data/kids/voice/<moment>/<lang>-NN.wav` and `game-data/kids/sounds/` (`chosen.json`). Made by `scripts/big_brain_voice.py --set kids --voice ID` and `scripts/big_brain_sounds.py --set kids` (convert the mp3s with ffmpeg on the laptop: the mini has none) |
| Treasure hunt | `games/treasure_hunt.py` | `TreasureHunt`, `TREASURES` (names, what Jev is asked, drawing subject), `treasure_drawings()`, `treasure_hunt_phrases()` |
| Jev client | `jev.py` | `ask(client, api_key, model, state, questions, images, feature)`, `sized_jpeg`, `JevError` |
| Tool | `tools/play_game.py` | `play_game(game, action=rules|start, language)`; direct (not a skill); added with `games_configured()` |
| Screens | `eink_display.py` | `render_game_prompt(word, stars, total, caption)`, `render_game_picture(picture, word, stars, total, caption)`, `render_game_paused(title, language)`; screen owner `game`; `game_picture(subject)` (kept only, never waits), `draw_game_pictures(subjects)`, `GAME_PICTURES_DIR` |
| Admin | `control_api.py` `/status` (`game`), `POST /game`; `admin/server.py` `POST /api/game` (audited), `GET /api/game/qr`; `static/admin` Games tab and Now playing card | |
| Config | `HYBRID_RUNTIME_ENABLED`, `QUICK_COMMANDS_ENABLED`, `TYPESAFE_API_KEY`, `DISPLAY_CHECK_MODEL` | Games need all three flags/keys; the color hunt also needs the camera |

## Extension guide

### Safe to extend

- A new game: a `GameInfo` in `catalog.py` (names in both languages with mishearings, title, pitch, rules), a
  `Game` subclass with its fixed lines in `phrases()`, its factory in `main._build_games`, and its phrases in
  the speech cache. The host gives it the yes, pause, quit, screen and music handling for free.
- More names or mishearings for a game, and more words in the word sets.

### Do not change without updating this document and its tests

- Nothing starts without a yes: the spoken question, Gemini's rules-before-start, a tap in the admin app, or a card put in his hat.
- A story the kids start is counted, and past 3 in this half of the day only a parent (voice or face) or the admin
  app starts one. A new way to start a story must go through `GameHost.start` with `by_parent` set honestly.
- During a game every addressed request reaches the host first (quick commands and the cloud gate).
- A bare "para" / "stop" is not a quit word.
- Game lines are `game=True` announcements; other announcements wait only while a game plays.
- The screen is put back and the head released when a game ends, however it ends.

## Constraints, privacy, and failure modes

- Camera frames go to TypeSafe (Jev) during the color hunt only, one at a time, never stored; with privacy on
  the camera returns nothing, so nothing is found. Starting a game from the phone is refused while privacy is on.
- A Jev failure skips that frame. A game line not heard within 20 s (Reachy busy) is skipped.
- Head pats only register while the head is held still: while asking and while paused, and while playing a
  game with `holds_head` (stories). Otherwise, while playing, voice and the antennas are the controls.
- Reachy's own tune reaches the room transcription; game words must be heard over it (to check live).

## Testing

`tests/games/` (catalog, host with a waiting game and a fake clock, color and treasure hunts with a fake camera,
Jev and drawings; "¿Otra vez?" read loosely, asked again when unclear, and switching to another kids' game from
the color hunt and Simón dice; `test_kids_audio.py` for recorded lines, the fallback voice, levelling, the music bed, a
recorded color hunt, and that every moment the games use is written in both languages),
`tests/tools/test_play_game.py`, the runtime hooks in `tests/test_hybrid_runtime.py`, quick-command routing in
`tests/test_quick_commands.py`, `tests/games/test_lights.py` (only color lights, bright-dim flashes, the strip
put back color-first then off, no-color lights back on/off only, a newer effect replacing a running one, restore
last, unknown colors, no color lights and failing lights), the lights asserted in the color hunt,
Big Brain bomb, Detectives whole-game and host pause/end tests, the strip's color read in
`tests/test_tuya_devices.py`, the screens in `tests/test_eink_display.py`, `tests/test_control_api.py` and
`tests/admin/test_server.py`. The story limit is covered in `tests/games/test_story_limit.py`: mornings and
afternoons counted apart and kept across restarts, a broken file, the kids' fourth refused while a parent's and
the app's go ahead uncounted, an early stop given back, a kid's request refused with the line and the camera
checked, a parent's request offered and started uncounted, voice-only checks under the limit, a refused pat or
yes said aloud, the third story's "last" line with no "¿Otro cuento?", a kid's yes refused after a parent's story,
a parent's yes telling another uncounted, and Gemini's refused rules. On 2026-12-02 the touched suites
(`test_story_limit.py`, `test_story.py`, `test_host.py`, `test_play_game.py`, `test_control_api.py`,
`test_quick_commands.py`) passed: 396 tests. The 8 new narrator clips were transcribed with whisper-1 and match
their lines. Jev thresholds come from the 2026-10-31 spike on 258 frames from Reachy's camera
(see the plan).

## Changelog

- 2026-12-08: Removed la gallina loca (Crazy Hen) and la carrera de números (Number Race), their assets, lines,
  sounds, admin cards and tests after they didn't work out in play.

- 2026-12-02: The kids' story limit: 3 stories before noon and 3 after. Eduardo, Adriana (by voice or face) and
  the admin app start stories past it, uncounted. There is a "last story" line, "¿Otro cuento?" is skipped after
  the kids' last story, and the app shows the count.

- 2026-11-16: Room moods: the ceiling lights dim for party games and stories, darker for the bomb and the
  Detectives reveal, and pulse for a winner; put back exactly on pause and at the end.
- 2026-11-16: Big Brain lights also glow the buzzing team's color and flash the winner's: in the first real game
  (one team, no right answers) nothing lit up. Each effect and each Big Brain ruling is now logged
  ("Game lights: flash on 1 light(s)", "Big Brain: red answered, wrong").
- 2026-11-15: Game lights: the color lights (the TV strip) flash and glow at finds, eggs, bombs, right answers and
  the Detectives reveal, and are put back exactly afterwards (`HubDevice.color` now carries the strip's color).
  Not yet seen in a real game.
- 2026-11-09: La carrera de números, the first learning game (a 1–10 counting race with Tito and Flecha, pats to
  spin, counts heard by Scribe, the cars as drawn in the story), on a new "Learning games" shelf in the admin app. Kids' games may sit on the
  "For little ones" or the "Learning games" shelf.

- 2026-11-03: Game answers are heard by ElevenLabs Scribe v2, biased toward the words each game expects, with the
  local model as the fallback (the room kept overruling Qwen on short answers).

- 2026-11-03: La gallina loca, a hot-potato kids' game without the camera (names said at the start, turns passed
  by a pat or "¡listo!", a secret timer, a silly forfeit). A game can hold the head still while it plays, so pats
  count (`Game.holds_head`). The kids' screens draw no star tray when there are no stars.

- 2026-11-02: "¿Otra vez?" in the kids' games reads the answer loosely (before, only a bare "sí" counted: on
  2026-11-02 a yes followed by more words ended a color hunt, and a reply the speech model could not read ended a
  treasure hunt), asks once more when it is unclear, and starts another kids' game when one is named.
- 2026-11-02: Redesigned game screens: a shared header and motif per party game, team shapes, the kids' frame
  and star tray, a new paused screen, and Anton bundled for titles and numbers. Previews checked by eye from the
  2-bit PNGs the TRMNL gets; not yet seen on the device.
