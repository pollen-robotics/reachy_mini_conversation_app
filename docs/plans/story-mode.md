# Plan: Story mode (Richie tells classic stories the kids join in)

- Status: `in-progress` (deployed to the Mac mini 2026-11-07; not played with the kids yet)
- Owner: Eduardo
- Created: 2026-11-07
- Last updated: 2026-11-07
- Builds on: [Games on Reachy](games.md) (the game host, the kids' recorded voice, sounds and music, "¿Otra vez?"),
  [La gallina loca](la-gallina-loca.md) (pats and "¡listo!" during play)

## Goal

Richie tells classic folk tales (Los tres cerditos first) with designed character voices, sound effects and
music. The kids don't just sit and listen. Every 30 to 45 seconds the story asks them to do something: blow like
the wolf, knock on the door by patting his head, say the line everyone knows, or pick between two small things.
The story **never waits on them**: whatever they do, or don't do, it carries on.

Each story is a data file, so adding a story means writing a file and running a build. No new code. All the
audio is made once, ahead of time, so telling a story spends almost nothing.

## Decisions (Eduardo, 2026-11-07)

- **Languages: Spanish and Italian.** Spanish is Venezuelan like the games. Italian is standard Italian and only
  for stories: the other games stay es/en (quick commands already understand Italian). No English stories for
  now.
- **A new storyteller voice narrates**, not the kids-host voice the games use.
- **The wolf is silly**, not scary.
- **For both kids: the 2-year-old and the 4-year-old.** Short sentences and lots of repetition. Every interaction
  is something a 2-year-old can do (a noise, a pat, a move). Choices are mainly for the 4-year-old. Any try counts.
- **Daytime only.** Roaring, blowing and silly sounds are welcome. No calm bedtime version.
- **Small choices that rejoin the story.** A choice changes a detail (the house's color, what the pigs eat at the
  end), never the plot. It never blocks: after a short wait, or when the answer is random or unclear, Richie
  picks one himself and carries on.
- **Prototype: Los tres cerditos**, with every kind of interaction, played on the robot before more are written.
- **All audio pre-generated:** every line, in every language, with every choice's branch, plus "nobody answered"
  and "Richie picks" lines. Nothing is spoken live, because stories use no names.
- **ElevenLabs** for the voices (Eleven v4 with audio tags), the sound effects and the music.
- **Adapt public-domain folk tales in our own words.** No copying a particular book or film.

## Story limit (Eduardo, 2026-12-02)

- The kids may start 3 stories before noon and 3 after. A request past that is refused warmly, with no offer.
- Eduardo and Adriana override by voice (or the camera), and so does Play in the admin app. Their stories are not
  counted.
- A story stopped in its first 2 minutes is not counted. Italian stories count too. The limit is for the whole
  room.
- The kids' third story says up front that it is the last one, and "¿Otro cuento?" is not asked after it. After
  a parent's story past the limit it is asked, but only a parent's answer starts another.
- Built in `games/story_limit.py` and the host; behavior and tests in
  [docs/features/games.md](../features/games.md).

Stories can also play on a parent's phone (road trips): [phone-stories.md](phone-stories.md).

## How a story goes

1. **Start** in one of three ways:
   - by voice: "Richie, cuéntanos un cuento" / "Richie, raccontaci una storia" gets "¿Cuál? Puedo contar los tres
     cerditos." Naming one ("cuéntanos los tres cerditos", "i tre porcellini") goes straight to the usual yes;
   - from the admin app's new **Stories** shelf, where Play is the yes;
   - through Gemini's `play_game` (rules, then start), like the games.
2. A short jingle, then the narrator opens: "Había una vez…" / "C'era una volta…".
3. The story plays step by step. Each step is narration, a character line, a sound, music, a new drawing on the
   e-ink screen, or a head or antenna move. Every 30–45 s comes an interaction (below).
4. **Pause and quit** work as in the games: "ya va" / "aspetta", his name, an antenna bend, or End in the app. Pats
   don't pause a story: the head is held still the whole time so a pat can knock on a door, and pats outside a
   knock are ignored.
5. **The end:** "Colorín colorado, este cuento se ha acabado" / "E vissero felici e contenti", a short celebration,
   then "¿Otro cuento?". This is read loosely like the kids' games' "¿Otra vez?": a story's name or one of its
   keywords ("el de carros") starts that one; "otra vez" / "el mismo" / "ancora" plays it again; a plain yes offers
   two others by name, the two told least lately ("¿Les cuento La gran carrera... o El Cascanueces?", lines
   `offer_<key>` and `or_<key>` in common.yaml), and the pick (a name, "el primero", "el segundo"; anything else the
   first) starts; no or silence ends. A plain yes used to play the same story again, and the kids looped on it
   (2026-11-10: "Sí, otro cuento, el de carros" told Los tres cerditos again).
   Asked for by what it is about, a story is found by its `keywords` (single words, one story each): "la historia
   de los carros", "el de los carros, por favor" (Enzo, 2026-11-08/09) start La gran carrera, with or without a
   request verb, as long as a story word ("cuento", "historia", "el de"...) is in the request.
6. **The screen naps:** the TRMNL sleeps 5 minutes after one failed check-in and keeps the old picture up. The mini
   keeps serving a replaced picture for 90 s, so a picture that changes between the check-in and its download is
   no longer a failure (2026-11-09: two naps came from that). When the screen has still gone 75 s without checking
   in, Richie asks the children to press its back button (`screen_nap` in common.yaml), once per nap, at most twice
   a story, and only if it was awake earlier in the story.

## Interactions

Each one has a time limit, one "¡Más fuerte!" retry at most, and a pre-recorded way to carry on without the kids.
Nobody is ever told they got it wrong. Detection starts after Richie's own audio has finished, so he doesn't hear
himself.

| Kind | Example | How it's detected | If nothing happens |
|------|---------|-------------------|--------------------|
| **Make a noise** | "¡Ayúdame a soplar! Uno, dos, tres… ¡FUUU!", a roar, a knock-knock | Mic loudness clearly above the room's level for ≥ 0.3 s within 6 s; no speech recognition | One "¡Más fuerte!", then "¡Bueno, lo hago yo!" and the sound plays anyway |
| **Say the line together** | Wolf: "¡Cerdito, cerdito, déjame entrar!" Kids: "¡Ni por los pelos de mi barbita!" | Any voice within 6 s (voice activity, words not checked) | The pig says it, and the kids can join in |
| **Pat Richie** | "¡Toquen la puerta! Denle un golpecito a mi cabeza." | A head pat within 8 s (head held still, like the gallina) | A knock sound and the story goes on |
| **Pick one of two** | "¿De qué color pintamos la casa de ladrillos, roja o azul?" | 8 s of listening, heard by Scribe with the two options as keyterms (game answers may use Scribe) | Unclear, random, both, or silence: "¡Yo elijo… roja!" from Richie's pre-recorded lines, then the branch |
| **Copy a move** | "¡Escóndanse! Tápense los ojos." "Tiemblen como el cerdito." | Not checked: kids are trusted. A few seconds of music and a matching Richie move | Same: the story carries on |

The pick-one branch rejoins at once: only the next line or two differ, and a few lines later can mention the
choice ("la casa roja") as its own pre-recorded take.

## Story files

**Making a new story:** follow the new-story skill, `.claude/skills/new-story/SKILL.md` (what to ask, write,
record, draw, check and deploy). Eduardo or Adriana can also ask Reachy by voice ("Richie, hazme un cuento nuevo"),
which starts a Claude thread on the Mac mini that follows it ([claude-code.md](../features/claude-code.md)).

One folder per story under `src/reachy_mini_conversation_app/stories/<key>/`, with `story.yaml` and a cover
picture for the app. The cast's voices live in one shared `stories/cast.yaml`, so the wolf sounds the same in
every story he's in. ElevenLabs voices are multilingual, so one voice covers both languages.

```yaml
key: tres_cerditos
title: {es: Los tres cerditos, it: I tre porcellini}
names: {es: [tres cerditos, los cerditos, cerditos], it: [tre porcellini, porcellini]}
pitch: {es: "…", it: "…"}
cast: [narrator, wolf, pig_straw, pig_sticks, pig_bricks]
steps:
  - scene: {picture: "three little pigs waving goodbye to their mother outside a farmhouse", move: happy}
  - say: narrator
    es: "[warm] Había una vez tres cerditos que vivían con su mamá."
    it: "[warm] C'era una volta tre porcellini che vivevano con la loro mamma."
  - sound: door_knock
  - noise:
      ask: {es: "¡Ayúdame a soplar! Uno, dos, tres…", it: "Aiutami a soffiare! Uno, due, tre…"}
      done: {es: "¡Uy, qué fuerte soplaron!", it: "Wow, che soffio fortissimo!"}
      louder: {es: "¡Más fuerte!", it: "Più forte!"}
      without: {es: "¡Bueno, lo hago yo! ¡FUUU!", it: "Va bene, lo faccio io! FUUU!"}
  - choice:
      ask: {es: "¿Roja o azul?", it: "Rossa o blu?"}
      options:
        red: {words: {es: [roja, rojo], it: [rossa, rosso]}, then: {es: "¡Roja!…", it: "Rossa!…"}}
        blue: {words: {es: [azul], it: [blu, azzurra]}, then: {es: "¡Azul!…", it: "Blu!…"}}
      pick: {es: "¡Yo elijo…", it: "Scelgo io…"}
```

Steps can name the chosen option later (`{choice: house_color, red: "…", blue: "…"}`). Lines carry audio tags and
nothing shown on screen has them.

## Build (one-off audio, pictures and cover)

`scripts/story_build.py <key>` reads the story and makes whatever is missing:

- **Lines:** one ElevenLabs take per line per language on Eleven v4 Turbo, like the games (not 2–3 takes: a story is heard in order, so
  variety matters less), in the character's voice. Each clip is named by a hash of its text, tags and voice, so
  editing a line re-records only that line.
- **Sounds and music:** from a shared story sound list, made like `scripts/big_brain_sounds.py` and levelled the
  same way (sounds -24 dB RMS, music -33, voice about -20).
- **Scene drawings and the cover:** drawn by the image model on the mini the first time the story plays
  (`draw_pictures`, in the background, like the treasure drawings, about $0.03 each); until then the screen
  shows the title.
- **Output:** `game-data/stories/<key>/<lang>/…` with a manifest. The mp3s are converted with ffmpeg on the laptop
  (the mini has none), then copied to the mini.
- **Listening check:** `--play es` plays the whole story on the laptop with the no-answer path everywhere, so a
  bad take can be found and re-recorded (`--redo <step>`).

One-off cost for Los tres cerditos (`--cost`, 2026-11-07): 172 clips, 10,914 characters (about 10.9k credits) for
both languages and the shared lines, plus 17 sounds and 3 music beds (about 4.9k credits), and 9 drawings (~$0.30).
**Per play:** only the choice answers go to Scribe (well under a cent). Noise, voice and pats are all local.

## Runtime

- A `Story` game (`games/story.py`) plays any story file: the host gives it yes, pause, quit, screen and music
  handling, the head hold, and "¿Otro cuento?". Stories appear as one catalog entry per story file, read at
  startup, so a new folder shows up in the app and in voice starts with no code change.
- It reuses `KidsAudio`-style clip playback (`GameServices.say_audio`), the music bed, the e-ink picture screen
  (`render_game_picture`) and recorded moves (scared, happy, dance).
- A missing clip falls back to Richie's everyday voice saying the line, like the games.

### Italian for stories only

The other games stay es/en. Only what an Italian story needs while it plays:

- Italian titles, names and pitches for stories, and the yes / no / pause / resume / quit words in Italian ("sì",
  "dai", "va bene"; "aspetta", "pausa"; "basta", "abbiamo finito"), heard only while a story is offered or playing.
- An Italian button on the admin app's Stories tab only (the Games tab picker keeps es/en).
- Scribe and the local speech model told to expect Italian while an Italian story plays.
- Voice starts in Italian ("raccontaci una storia", "raccontami i tre porcellini") in the quick-command grammar.

## Pictures on the TRMNL (decided 2026-11-07)

- **Paced by the story:** a picture at each important event, which can be as often as every 30 s. Los tres cerditos
  has 17 scenes, and the play and feast scenes each have two versions, one per choice. The screen flashes at every
  change, so in code a new picture waits until 5 s of story (`MIN_SCENE_GAP_S`) have passed since the last one and
  changes only between steps, never during an interaction. A picture still waiting when the next arrives is skipped.
- **Full screen, no title** (`story_pictures.screen_png`: cut to 5:3 from the 3:2 drawing, four greys).
- **Consistent characters** (OpenAI's image prompting guide):
  - each character has a `look` in `cast.yaml`, told apart by outfit and shape, not color;
  - each has a character sheet drawn once (`stories/cast/<role>.png`, in Git LFS), which Eduardo reviews;
  - every scene is an `images.edit` with the sheets of the characters in it as numbered references. The prompt
    restates each look and says not to redesign the characters.
  - One style for every story: a soft hand-drawn children's anime look (`STYLES["anime"]`, the default since
    2026-11-07), dithered to the four greys. The first picture-book style (`book`) is kept in the `-book` folders.
    Since 2026-11-25 the dithering is a fixed 4x4 pattern (`ordered_dither`), not error diffusion: screens dropped from
    about 53 KB to 36 KB, because the TRMNL on weak Wi-Fi (−77 to −82 dBm) often timed out downloading them and
    stayed blank for 5 minutes.
- **Made ahead of time:** `story_build.py --sheets`, then `--pictures`. The scenes go to `pictures/`, the screens to
  `screens/`, and `contact.png` shows them all as the TRMNL will. Nothing is drawn on the mini; the runtime
  `draw_pictures` path is no longer used by stories.

## Los tres cerditos (prototype outline)

About 6–7 minutes and 10 interactions. Written by a Claude Code agent from this outline, then read by Eduardo
before anything is recorded.

1. The pigs leave home ("¡Adiós, mamá!"). *Kids wave and say adiós* (voice).
2. Pig 1 builds with straw, quickly, to go and play. *Choice:* what does he play with, ball or kite?
3. The wolf arrives (a silly wolf, not scary: hungry and grumpy, a big tummy rumble). *Kids knock* (pat).
4. "¡Cerdito, cerdito, déjame entrar!" *Kids say the line* (voice).
5. "¡Soplaré y soplaré!" *Kids help blow* (noise). Straw flies away, and pig 1 runs to pig 2's house.
6. Pig 2 builds with sticks. *Copy a move:* shake like a scared pig.
7. Knock, the line, the blow again (pat, voice, noise). The sticks fall, and both run to pig 3.
8. Pig 3 builds with bricks. *Choice:* red or blue house. *Copy a move:* lift heavy bricks.
9. The wolf blows and blows (*kids blow as hard as they can*, noise), then gets dizzy. The house holds.
10. The wolf climbs onto the roof and slides down the chimney into a pot of **cold** water: "¡SPLASH!". He runs off
    and never comes back. *Kids roar a big "¡bravo!"* (noise).
11. *Choice:* party food, pizza or cake. A dance (Richie's dance move and celebration music).
12. "Colorín colorado…" and "¿Otro cuento?".

The softened ending (cold water, the wolf runs away) is on purpose for the 2-year-old.

## Next stories

Shipped after the prototype (2026-11-07): El nabo gigante, Ricitos de Oro, Los músicos de Bremen, La gran carrera; then
(2026-11-09) ¿Dónde está Bigotes? and La monedita de plata; (2026-11-11) La Befana and El Cascanueces; (2026-11-13) Cenicienta; (2026-11-29) Jack y los frijoles mágicos, La pulga y el piojo, Los tres chivitos, El patito feo, El hombrecito de jengibre, Tío Tigre y Tío Conejo, La gallinita roja, El gato con botas, El león y el ratón and Blancanieves. Ideas for later: an
own Christmas reindeer story (Rudolph is still in copyright and trademarked, so only the bare idea of a teased
reindeer whose difference saves Christmas, with a different gift), a Venezuelan Christmas (patinatas, hallacas, the
Niño Jesús), La araña de Navidad, La flor de Nochebuena, Pinocchio in short episodes (Collodi's book,
drawn from his descriptions), Los tres chivitos, El hombrecito de jengibre, La gallinita roja, El león y el ratón (could
be the fire truck story), Caperucita Roja (softened), Tío Tigre y Tío Conejo (Venezuelan; the big wind first), Chicken
Little, The Little Mitten, La cucarachita Martina, The Elves and the Shoemaker, The Emperor's New Clothes. A story from
a book still in copyright (such as Mireya Tabuas's Gato encerrado) is never retold: at most its bare idea, in a story of
our own.

## Implementation order

1. Story file format, loader and validation (every step in both languages, every choice with words and a pick
   line), with tests.
2. The `Story` game on the host: steps, the five interactions, timeouts and fallbacks, tested with fake audio,
   mic levels and transcripts.
3. Italian for stories (word sets, story names, Scribe and speech hints, Stories shelf picker, voice starts).
4. `cast.yaml` voices: design a storyteller narrator and the four characters (a silly wolf, three pigs). Eduardo
   picks from 2–3 options each, as he did with the kids' host voice, hearing each in Spanish and Italian.
5. Write Los tres cerditos (agent draft, Eduardo reads it), then `story_build.py` and a full listening check on
   the laptop.
6. Admin app Stories shelf (cards with cover art, es/it, play, pause, end).
7. Deploy to the mini and play it with the kids.

## Acceptance

- Los tres cerditos plays start to finish in Spanish and in Italian on the robot, from the app and by voice.
- With nobody answering at all, the story still finishes, with no step waiting more than 8 s plus one retry.
- On a real play, most noise, voice and pat moments are caught (no false "lo hago yo" when the kids clearly did
  it), and a choice said clearly takes its branch.
- Pause, resume, quit and "¿Otro cuento?" work as in the games.
- A second story can be added by writing a folder and running the build, with no code change.
- Per play, only Scribe is billed (choices); nothing else goes to the cloud.

## Progress

- 2026-11-07: designed with Eduardo; then settled standard Italian for stories only, a new storyteller voice and a
  silly wolf.
- 2026-11-07: built and tested on the laptop:
  - `games/story_file.py` reads and checks story files (`stories/<key>/story.yaml`, `cast.yaml`, `sounds.yaml`,
    `common.yaml`). A line about a choice is `say:` with `about: <choice id>`.
  - `games/story.py` (`StoryGame`) tells a story with the five interactions and their fallbacks. Noise and chorus
    answers stay on the local speech model: `say_audio(..., cloud=False)`, which became
    `request_announcement(cloud_answer=False)`.
  - Stories are catalog entries (`GameInfo.kind="story"`, `languages=("es", "it")`). The host offers, pauses and
    ends them with story wording, and has its lines in Italian. The Italian yes, no, pause, resume and quit words
    are in the shared word sets. Voice starts: "cuéntanos (el cuento de) los tres cerditos", "cuéntanos un cuento"
    (asks which), "raccontaci i tre porcellini", "raccontami una storia". Gemini's `play_game` takes `it`.
  - The admin app has a Stories shelf with an Español/Italiano picker and the card art. The control API accepts
    `it`.
  - `scripts/story_build.py` handles voice design (`--design`, `--save`), `--cost`, recording, sounds and a
    `--play LANG` listening preview.
  - Los tres cerditos: 71 steps, 13 interactions, about 5,600 characters per language.
  - Tests: `tests/games/test_story.py` (22). The full suite passes, and ruff and mypy are clean.
- 2026-11-07: voice previews made for all six roles (`~/.local/share/reachy/story-voice-previews/`). ElevenLabs'
  voice design blocks child-like voice descriptions, so the pigs are described as adult voice actors doing cartoon
  voices. Next: Eduardo picks the voices, then record (`story_build.py tres_cerditos`), listen (`--play es` and
  `--play it`), copy `game-data/stories` to the mini, deploy, and play with the kids.
- 2026-11-07: voices picked and Los tres cerditos recorded.
  - Eduardo asked for a friendly male narrator in the style of option 3. Option 3 was saved and remixed into three
    male versions, and he was happy with any of them, so the narrator is male version 1. Every other role uses
    option 1. The voice ids are in `cast.yaml`.
  - The temporary base voice was deleted to free a slot: the ElevenLabs Creator plan holds 30 voices, and it was
    full.
  - `story_build.py` recorded 172 clips and made 17 sounds and 3 music beds (about 16k credits). The music endpoint
    allows two requests at a time, so sound and music requests now retry on 429.
  - Whisper heard every clip as written; the only differences were spellings of "toc toc" and "fuuu", and no tag
    was read aloud.
  - The full listening previews (`--play es`, `--play it`) are 8 minutes each with every pause left for answers.
  - Next: copy `~/.local/share/reachy/game-data/stories` to the mini, deploy the code, and play it with the kids.
- 2026-11-07: pictures. Scenes now have an `id`, the characters in them (`with:`) and, with `about:`, a picture per
  option. The story game shows the prepared screens full-screen with the 5 s gap (20 s until 2026-11-07). `story_build.py` has `--sheets`
  and `--pictures` on gpt-image-2.6-flare (falling back to 2.5-flare). Five character sheets were drawn; the wolf
  and the straw pig were redrawn because their first versions had a black vignette background, and the sheet
  prompt now asks for pure white. Waiting for Eduardo to approve the sheets before the 19 scenes are drawn.
  Tests: 24 in `test_story.py` (pictures wait for the gap, prompts restate looks, the screen is 800x480).
- 2026-11-07: all 19 scenes drawn on gpt-image-2.6-flare from the approved sheets. The characters stay consistent
  across every scene. The first screens had speckled light-grey fills: the drawings' fills carry a faint texture
  near the edge between two greys. `screen_png` now averages each fill over itself, leaving out outlines and dark
  fills, then snaps it to the four greys, so fills are solid and outlines stay sharp. Eduardo has the contact
  sheet; waiting for his review.
- 2026-11-07: Eduardo asked for the whole set in a children's anime style, "sort of like Ghibli". It is described
  in our own words, without the studio's name: soft hand-drawn animated film look, big shining eyes, cozy
  countryside. The two styles are `story_pictures.STYLES` (`book`, the default, and `anime`), built with
  `--style anime` into `stories/cast-anime/`, `pictures-anime/`, `screens-anime/` and `contact-anime.png`.
  Snapped to four flat greys, the anime shading turned to mud, so anime screens are dithered like photos
  (`DITHERED`). How dithering looks on the actual TRMNL panel is not checked yet. Both sets were sent to Eduardo to
  pick; the runtime shows `screens/`, so the chosen style becomes the default.
- 2026-11-07: Eduardo picked the anime set and made it the default for all future stories: `DEFAULT_STYLE =
  "anime"`. Its sheets are now `stories/cast/`, its scenes `pictures/` and `screens/`; the picture-book set moved to
  `stories/cast-book/`, `pictures-book/`, `screens-book/` and `contact-book.png`. A build with the default style
  redraws nothing.
- 2026-11-07: deployed (`4bdd8be`). The full suite passed (3,223), and ruff and mypy were clean. The 156 MB of
  game-data/stories was copied to the mini (172 clips, 19 screens, 20 sounds), the code pulled, and the app
  restarted (SIGINT, then `launchctl kickstart`). The log lists `tres_cerditos` under "Games enabled", and the
  control API's `/status` shows it as a story in es and it. Not checked yet: a play on the robot (the mic catching
  blows, pats, choices), and how the dithered pictures look on the TRMNL.

- 2026-11-07: three more stories, built straight to final at Eduardo's request (no voice or sheet review):
  `nabo_gigante` (El nabo gigante / La rapa gigante, about 5 min, 12 moments), `ricitos_de_oro` (Ricitos de Oro /
  Riccioli d'oro, kind ending where she says sorry, 13 moments) and `musicos_de_bremen` (Los músicos de Bremen / I
  musicanti di Brema, silly robbers, 12 moments, mostly animal noises). ElevenLabs' 30 voice slots were full, so
  the 14 new roles in cast.yaml reuse voices already on the account (the kids' Detectives cast and two pig voices);
  each role's `description` names whose voice it is, and Lola and Goldilocks share one. 437 clips (about 27k
  credits) and 19 new sounds and music beds (`story_march`, `story_tiptoe`). Whisper heard every clip as written
  apart from animal-noise spellings; the Italian donkey's "Hi-ho" came out English, so it is "Ih-oh". 14 new anime
  sheets (one was blocked once by OpenAI's output filter and drew fine on retry) and 41 screens. Admin card art is
  each cover recoloured. Not checked yet: a play on the robot, and whether the mic hears brays and meows as noise.
- 2026-11-07: Eduardo spotted extra limbs (the donkey drumming with arms on top of four legs, the rooster with
  hands, a cat with an extra paw). Every scene prompt now says to keep each body exactly as on its sheet, with no
  extra limb, paw or hand; the donkey, dog, cat and rooster looks say how many legs and wings they have; and the
  Bremen scenes no longer ask the donkey to drum. All 40 scenes of the three new stories were redrawn and checked
  one by one, and the Bremen card was redone. The pigs' scenes were not redrawn.
- 2026-11-07: stories got their own tab in the admin app (in People's old place; People is now a row in
  Settings). The story cards are full width and show the whole 3:2 picture, like the party game cards, and the
  Español/Italiano switch sits at the top of the tab.
- 2026-11-07: after the first plays, two fixes. Pictures came half a minute after the lines they show: a picture
  waited 20 s after the last one, so a scene asked for during the intro or a quick run of events showed late. The
  gap is now 5 s (the TRMNL takes about 5 s more to fetch and draw), and in a simulation from the clip lengths no
  scene of the four stories is late except the first after the cover (about 9 s, while the opening plays). El nabo
  gigante now says "jalar" (jalan, jalen, jalaron), as in Venezuela, instead of "tirar": 13 clips re-recorded.
- 2026-11-07: every scene of Los tres cerditos, Ricitos de Oro and Los músicos de Bremen checked against the lines
  around it. A picture that depends on a choice (the ball or the kite, the feast, Baby Bear's present, the animals'
  supper) now goes up as soon as the choice is made, before Richie says what happened, not after. The dizzy wolf
  now shows before "el lobo sopló tanto que se mareó", and Goldilocks asleep after she climbs the stairs, not before.
- 2026-11-07: `tests/games/test_story_timing.py` plays every story, in both languages, with the children joining in
  and without, through the real story player on a pretend clock (lines at 11 characters a second, as the recordings
  average; sounds as long as sounds.yaml says). It fails when a picture goes up more than 6 s after the story gets to
  it (15 s for the first after the cover), stays up less than 7 s, or is dropped for the next one. With the old 20 s
  gap, or without showing a choice's picture as it is made, it fails. It found the pigs' ball/kite picture replaced
  after about 5 s; the wolf's picture now waits for "¡el lobo!". A new story must pass it.
- 2026-11-07: `la_gran_carrera` (La gran carrera / La grande corsa), a car story Enzo asked for: our own telling of
  the tortoise and the hare with Flecha, a show-off sports car, and Tito, a slow little old truck, announced by Don
  Bus. Flecha stops for ice cream, a car wash and a nap; Tito never stops and wins ("poquito a poquito se llega
  lejos"). 13 moments (rev, Tito's saying three times, cap or sunglasses, the countdown, steering, chocolate or
  strawberry, a pat for the horn, the car wash, pushing up the hill, tiptoeing past, cheering). The three roles reuse
  Marco Bellini (Flecha), the oldest pig (Tito) and Uncle Pancho (Don Bus). The image model kept drawing a race car
  with eyes on its windshield, the look of Pixar's Cars, so Flecha is an open-top roadster whose headlights are his
  eyes; nothing in the story comes from any film. 142 clips (about 11k credits), 7 sounds and a race music loop.
- 2026-11-09: two stories Eduardo asked for. `donde_esta_bigotes` (¿Dónde está Bigotes? / Dov'è Baffo?) is our own
  story on the idea of a book he read as a child (Gato encerrado, Mireya Tabuas, 1995, still in copyright, so nothing
  of it is used but the idea): Lola looks for her black cat and four neighbours each describe a cat of their own, an
  artist, a singer, a gourmet and a dreamer, each what its neighbour loves; the folded ear and white tail tip give it
  away, and Bigotes is a she, hiding in Lola's closet with four kittens, one per neighbour. 13 moments (calling,
  doorbell pat, painting, sun or fish, Lola's question four times, knocking, a sung meow, cheese or milk, butterflies,
  same cat yes or no, calling together, counting kittens). `la_monedita_de_plata` (La monedita de plata / La monetina
  d'argento) is Andersen's The Silver Shilling (1862) without its sad parts, about what Eduardo loved: the people and
  their uses for a coin that can't buy anything far from home (heads or tails, a magic trick, a crow's treasure, a
  button, a cake surprise, a lucky charm). Ten roles on voices already on the account; Lola is the turnip story's
  girl. About 22k credits for 302 clips and 8 sounds.
- 2026-11-11: two Christmas stories. `la_befana` (La Befana) is the Italian folk tale: the three kings call, she is
  too busy sweeping, changes her mind and flies off on her broom with a basket of sweets, leaving a treat in every
  stocking; the coal is sugar coal, and the last house is Misifú the cat's (the Bremen cat). 12 moments (sweeping,
  knocking, sweets or cookies, flying, the "vien di notte" rhyme twice, shivering, tiptoeing, a sneeze, a sweet or
  coal for the cat, the dance). `el_cascanueces` (El Cascanueces / Lo Schiaccianoci) is Hoffmann's tale as the ballet
  tells it, with Tchaikovsky's own music: the March, the Russian dance, the Sugar Plum Fairy and the Waltz of the
  Flowers, cut by `story_build.py` from recordings anyone may use (sounds.yaml `source` and `license`: US Air Force
  and Marine bands, public domain; a 1939 Dresden recording marked public domain; Kevin MacLeod, CC BY 3.0). 12
  moments (cracking nuts, striking midnight with pats, squeaking mice, marching, slipper or pillow, cheering, blowing
  snow, the fairy's tiptoe, chocolate or candyfloss, the Russian dance, the waltz). Seven new roles on voices already
  on the account. About 25k credits. Whisper changed the Italian sweep "fsc, fsc" into "Reachy, Reachy", so it is
  "fru, fru". The same day: the two-story offer after "¿Otro cuento?", story keywords, recently replaced screens
  kept fetchable for 90 s, and the request to press the screen's button.
- 2026-11-11: the characters kept one pose. Every scene was drawn from a single sheet (standing, three-quarter view,
  smiling) "exactly as on the sheet", so faces copied its head angle, gaze and smile (Eduardo). A story with
  `turnaround: true` is now drawn from turnaround sheets (`stories/cast-turnaround/<role>.png`: front, three-quarter,
  side and back, five expressions, drawn with `story_build.py --sheets ROLE --turnaround` from the single sheet) and
  a scene prompt that keeps who the character is but never its pose, so the characters act each moment out.
  `--pictures --turnaround` on another story draws into `pictures-turnaround/` to compare first. El Cascanueces is
  the first story drawn this way; the same day every other story was redrawn from turnaround sheets for all 39
  roles (the coin's and the crow's came out on a dark background at first and were drawn again).
- 2026-11-11: in Bigotes the children's lines were too long to remember (Eduardo): Lola's question is now four words,
  "¿orejita doblada? ¿Colita blanca?" / "orecchio piegato? Codina bianca?", and the big call is "¡Bigotes, ven!".
- 2026-11-11: story choices were never heard: right after the question a short sound (an echo, a "mmm") came back as
  no words and ended the listening, so Richie picked every time. A game answer whose words count (a choice, "¿otro
  cuento?") now listens again for the rest of its time when it hears no words (`listen_until`, `_RELISTEN_MIN_S`);
  noises still count as joining in. La Befana's Spanish lines are said with an Italian accent, its Venezuelan
  diminutives are gone, and the coal is explained first (sweets for good children, coal for naughty ones) and turns
  out to be sugar coal, so the cat eating it makes sense.
- 2026-11-11: the Befana's accent still sounded Venezuelan (Eduardo): voices designed from a description ("an
  Italian grandmother speaking Spanish") came out Latin American, so she now speaks with "Angelina", a native
  Italian voice from the ElevenLabs library, and only the characters' lines carry the `[Italian accent]` tag (the
  narrator keeps his own). Three unused "Reachy Pilot" voices were deleted to free slots.
- 2026-11-13: `cenicienta` (Cenicienta / Cenerentola) is Perrault's Cendrillon (1697), with nothing from the Disney
  film: the bossy stepmother and two silly stepsisters, the fairy godmother's pumpkin carriage and mice-horses, the
  ball, midnight, the glass slipper that fits only her, and (as in Perrault) she forgives her stepsisters. 13
  moments (scrubbing, the herald's trumpet, "¡calabaza, carroza!", neighing, a dress of stars or flowers, the
  carriage gallop, the waltz, striking midnight with pats, the stairs or the garden, running, "¡nooo!" twice for the
  stepsisters' feet, cheering the wedding). No free recording of Rossini's Cenerentola turned up, so the music is his
  William Tell gallop and Strauss's Blue Danube, both by the US Marine Band (public domain). Six new roles on voices
  already on the account; the Befana's old voice is now the fairy godmother. `story_build.py` keeps a downloaded
  recording and reuses it, since Wikimedia answers repeated downloads with 429. About 12k credits.
- 2026-11-29: two stories Eduardo asked for, because Enzo already knows all the others. `jack_frijoles` (Jack y los frijoles mágicos / Jack e
  il fagiolo magico) is the English folk tale (Jacobs 1890, Tabart 1807): the cow traded for five magic beans, the
  beanstalk to the clouds, a silly giant ("¡fi, fai, fo, fum!" / "ucci, ucci"), the hen with golden eggs and the
  singing harp. As in Tabart, the giant took them from Jack's village, so Jack brings them home; the giant stays in
  his castle before the beanstalk comes down, and Jack buys Blanca the cow back. 13 moments (mooing, "¡crece,
  crece!", climbing, knocking, the giant's words, teapot or boot, clucking, snoring, tiptoeing, climbing down, chopping
  with pats, cheering, a hat for mum or a bell for Blanca). `la_pulga_y_el_piojo` (La pulga y el piojo / La pulce e il
  pidocchio) is the old Spanish children's ballad sung across Latin America: the refrain "se quieren casar, pero no se
  casan por falta de..." spoken in rhythm, the ant's bread, the cricket's music, the bee's cake and the mouse
  godfather, each guessed from a sound; the parrot marries them, and the cat who ate the mouse in the old ending only
  wants to be invited (milk or a dance). 13 moments, and an original fiesta tune (`pulga_fiesta`), not the ballad's
  melody. 15 new roles on voices already on the account; the cat is Misifú. Both languages cost 4,313 credits for 270
  clips, 12 sounds and the tune: v4 Turbo costs half a credit per character (the account history), so `--cost` now
  says so. Whisper heard every clip as written apart from spellings of sounds ("bzzz", "muuu", "la, la, laaa").
- 2026-11-29: four more the same day, each drafted by its own agent in parallel and merged: `tres_chivitos` (Los tres
  chivitos / I tre capretti, Asbjørnsen and Moe: trip-trap pats three times louder, "¡espera a mi hermano!", a lonely
  troll who splashes into the river, says sorry and is given flowers or an apple), `patito_feo` (El patito feo / Il
  brutto anatroccolo, Andersen 1843, with the sad middle short: the kids crack the eggs, stand up for him ("¡él sabe
  nadar!") and say what he sees in the water; a tuft of feathers tells him apart on the grey screen, as duckling and
  as swan), `hombrecito_jengibre` (El hombrecito de jengibre / L'omino di pan di zenzero: the kids shout "¡salta!" so
  the fox's trick fails, and the fox comes home for a cookie of his own) and `tio_tigre_tio_conejo` (Tío Tigre y Tío
  Conejo / Zio Tigre e Zio Coniglio, the Venezuelan "big wind" trick in our own words, nothing from Antonio Arráiz's
  book: the kids are in on the secret, blow the fake hurricane and tell the tied-up tiger "¡no hay viento!"; a slow
  morrocoy unties him, and a joropo ends it). 15 new roles on voices already on the account, 12 sounds and two tunes
  (`pato_vuelo`, `tio_joropo`). 3,328 credits for 484 clips and the sounds. The first reflection scene showed the
  duckling in the water and was redrawn.
- 2026-11-29: a third batch the same day, drafted by four agents in parallel: `gallinita_roja` (La gallinita roja /
  La gallinella rossa: the kids shout every "¡Yo no!", blow the windmill round and decide who gets the bread; the
  lazy ones promise to help and do), `gato_con_botas` (El gato con botas / Il gatto con gli stivali, Perrault 1697,
  nothing from the DreamWorks cat: the kids are his secret helpers and dare the ogre into a lion and a mouse; the
  mouse is not eaten, he likes being small and leaves with a present), `el_leon_y_el_raton` (El león y el ratón /
  Il leone e il topo, Aesop expanded: the big animals fail at the net and the kids gnaw it free with fast pats) and
  `blancanieves` (Blancanieves / Biancaneve, Grimm, nothing from Disney: unnamed miners in candle-lantern helmets,
  the apple only puts her to sleep and a sneeze or a hiccup pops it out). 24 new roles on voices already on the
  account and 16 sounds, no new music. About 7,900 credits went in the batch window (it also covers Richie's own
  use). OpenAI's image moderation kept blocking Blancanieves scenes with the girl and many miners together (output
  stage, "other", most likely the likeness): fewer miners per scene, and no smallest miner in the sneeze scene, got
  them through; her colour card is the cottage scene, recoloured with non-Disney colours. La gran carrera is our own
  Tortoise and the Hare, so that fable is already covered.
