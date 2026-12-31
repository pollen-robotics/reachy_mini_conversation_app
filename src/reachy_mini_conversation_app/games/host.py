"""The game host: what every game shares, from the question before it starts to putting things back after.

A game starts only after a yes: "¿Jugamos a los colores?" heard as a quick command, answered "sí" (or with a
pat on his head); through Gemini, its own question is the yes. While a game runs it owns the screen and the
speaker (music is paused), other announcements wait, and every request to Reachy reaches the host first:
"pausa" / "seguimos" / "se acabó el juego" heard without the name, his name alone (or an antenna) pauses and
asks "¿Seguimos o terminamos?", and anything else asks whether to end the game, then does it. The screen
before the game comes back when it ends, unless the game named another to play right after (a kids' game's
"¿Otra vez?" answered "no, ¡el tesoro!"): that one starts at once, in the same language.

Stories the kids start are counted, 3 before noon and 3 after (games/story_limit.py). Past that, only Eduardo or
Adriana (by voice or face) or the admin app can start one, and theirs are not counted.
"""

import enum
import asyncio
import logging
from typing import Any, Final, Callable, Iterable, Awaitable

from reachy_mini_conversation_app.games.base import Game, GameContext, GameServices
from reachy_mini_conversation_app.eink_display import render_game_paused
from reachy_mini_conversation_app.games.catalog import (
    GAMES,
    NO_WORDS,
    YES_WORDS,
    QUIT_WORDS,
    PAUSE_WORDS,
    RESUME_WORDS,
    GameInfo,
    GameRequest,
    words,
    find_game,
    parse_game_request,
)
from reachy_mini_conversation_app.quick_commands import QuickReply
from reachy_mini_conversation_app.games.story_limit import COUNTS_AFTER_S, StoryLimit


logger = logging.getLogger(__name__)

# The start question is open this long for a yes or a pat.
ASK_TIMEOUT_S: Final[float] = 30.0
# "¿Lo terminamos?" with no answer: the game goes on after this long.
END_QUESTION_RESUME_S: Final[float] = 20.0
# A game nobody plays ends after this long; a paused one after PAUSED_END_S.
IDLE_END_S: Final[float] = 300.0
PAUSED_END_S: Final[float] = 600.0
# Holding the head still lapses after moves.HEAD_HOLD_MAX_S (180 s); it is renewed well before.
HOLD_RENEW_S: Final[float] = 60.0
_TICK_S: Final[float] = 0.05

# Just the name: a summary with it was long and annoying (2026-11-14).
_ASK: Final[dict[str, str]] = {"es": "¿Jugamos {title}?", "en": "Shall we play {title}?"}
_ASK_STORY: Final[dict[str, str]] = {
    "es": "¿Quieren que les cuente {title}?",
    "it": "Volete che vi racconti {title}?",
    "en": "Do you want me to tell {title}?",
}
_MENU: Final[dict[str, str]] = {
    "es": "¿A qué jugamos? Puedo jugar {titles}.",
    "en": "What shall we play? I know {titles}.",
}
_STORY_MENU: Final[dict[str, str]] = {
    "es": "¿Qué cuento les cuento? Me sé {titles}.",
    "it": "Quale storia vi racconto? Conosco {titles}.",
    "en": "Which story shall I tell? I know {titles}.",
}
_NOT_NOW: Final[dict[str, str]] = {
    "es": "Bueno, otro día.",
    "en": "Okay, another time.",
    "it": "Va bene, un'altra volta.",
}
_PAUSED_ASK: Final[dict[str, str]] = {
    "es": "Pausa. ¿Seguimos o terminamos?",
    "en": "Paused. Keep playing, or stop?",
    "it": "Pausa. Continuiamo o finiamo?",
}
# A story asked for past the kids' limit, in Richie's own voice: (before noon, after noon).
_NO_MORE_STORIES: Final[dict[str, tuple[str, str]]] = {
    "es": (
        "Ya les conté tres cuentos esta mañana. ¡En la tarde les cuento más!",
        "Ya les conté tres cuentos esta tarde. ¡Mañana les cuento más!",
    ),
    "it": (
        "Vi ho già raccontato tre storie stamattina. Nel pomeriggio ve ne racconto altre!",
        "Vi ho già raccontato tre storie oggi pomeriggio. Domani ve ne racconto altre!",
    ),
}
_PAUSED: Final[dict[str, str]] = {"es": "Pausa.", "en": "Paused.", "it": "Pausa."}
_RESUMED: Final[dict[str, str]] = {"es": "¡Seguimos!", "en": "Let's keep going!", "it": "Andiamo avanti!"}
_ENDED: Final[dict[str, str]] = {
    "es": "Listo, se acabó el juego.",
    "en": "Okay, game over.",
    "it": "Va bene, abbiamo finito.",
}
_ENDED_STORY: Final[dict[str, str]] = {
    "es": "Listo, se acabó el cuento.",
    "en": "Okay, that's the end of the story.",
    "it": "Va bene, la storia è finita.",
}
_END_FOR: Final[dict[str, str]] = {"es": "Estamos jugando {title}. ¿Lo terminamos?", "en": "We're playing {title}. Shall we stop?"}  # fmt: skip
_END_FOR_STORY: Final[dict[str, str]] = {
    "es": "Estoy contando {title}. ¿Lo terminamos?",
    "en": "I'm telling {title}. Shall we stop?",
    "it": "Sto raccontando {title}. Finiamo qui?",
}
# "¿Seguimos o terminamos?" answered with an end.
_STOP_ANSWERS: Final[tuple[str, ...]] = (
    "terminamos",
    "terminar",
    "stop",
    "para",
    "acabamos",
    "we stop",
    "finiamo",
    "basta",
)


class GameState(enum.Enum):
    """Where the host is: no game, asking whether to play, playing, or paused."""

    IDLE = "idle"
    ASKING = "asking"
    PLAYING = "playing"
    PAUSED = "paused"


def _titles(language: str, keys: Iterable[str] = GAMES, kind: str = "game") -> str:
    """Name the games (or stories) ``keys`` for the "which one?" question: "a los colores y a buscar tesoros"."""
    titles = [
        GAMES[key].title[language]
        for key in keys
        if key in GAMES and GAMES[key].kind == kind and language in GAMES[key].languages
    ]
    if not titles:
        return ""
    joiner = {"es": " y ", "it": " e "}.get(language, " and ")
    return titles[0] if len(titles) == 1 else ", ".join(titles[:-1]) + joiner + titles[-1]


def start_question(info: GameInfo, language: str) -> str:
    """Return the question before ``info`` starts: "¿Jugamos a los colores?" or "¿Quieren que les cuente …?"."""
    table = _ASK_STORY if info.kind == "story" else _ASK
    return table[language].format(title=info.title[language])


def _ending_for(info: GameInfo, language: str) -> str:
    """Return the question before ending ``info`` for another request."""
    table = _END_FOR_STORY if info.kind == "story" else _END_FOR
    return table[language].format(title=info.title[language])


def host_phrases() -> frozenset[str]:
    """Return the host's fixed lines in every language, for the speech cache."""
    lines: set[str] = set()
    for language in ("es", "en", "it"):
        lines |= {_NOT_NOW[language], _PAUSED_ASK[language], _PAUSED[language], _RESUMED[language]}
        lines |= {_ENDED[language], _ENDED_STORY[language]}
        lines |= set(_NO_MORE_STORIES.get(language, ()))
        if language in _MENU:
            lines.add(_MENU[language].format(titles=_titles(language)))
        if stories := _titles(language, kind="story"):
            lines.add(_STORY_MENU[language].format(titles=stories))
        for game in GAMES.values():
            if language in game.languages and (game.kind == "story" or language in _ASK):
                lines.add(start_question(game, language))
                lines.add(_ending_for(game, language))
    return frozenset(lines)


class GameHost:
    """Runs one game at a time and everything around it."""

    def __init__(
        self, services: GameServices, games: dict[str, Callable[[], Game]], stories: StoryLimit | None = None
    ) -> None:
        """Build games from ``games`` (key to factory) and drive Reachy through ``services``.

        ``stories`` counts the stories the kids start; None leaves stories unlimited.
        """
        self._services = services
        self._factories = games
        self._stories = stories
        self._by_parent = False  # the story asked for (the question open now) was asked by a parent
        self._stamp: str | None = None  # the playing story's place in the kids' count
        self._state = GameState.IDLE
        self._offered: GameInfo | None = None
        self._language = "es"
        self._asked_at = 0.0
        self._game: Game | None = None
        self._context: GameContext | None = None
        self._task: asyncio.Task[None] | None = None
        self._watch: asyncio.Task[None] | None = None
        self._restore_screen: Callable[[], None] | None = None
        self._head_held = False
        self._paused_at = 0.0
        self._resume_at: float | None = None
        self._card: str | None = None  # the game of the card in his hat
        self._card_out = False  # paused because its card was taken out
        self._background: set[asyncio.Task[Any]] = set()

    # State ---------------------------------------------------------------------------------------

    @property
    def state(self) -> GameState:
        """The host's state now."""
        return self._state

    @property
    def active(self) -> bool:
        """Whether a game is playing or paused (it owns the screen, speaker and requests)."""
        return self._state in (GameState.PLAYING, GameState.PAUSED)

    def holding(self) -> bool:
        """Whether other announcements should wait: a game is playing."""
        return self._state is GameState.PLAYING

    def status(self) -> dict[str, Any]:
        """Return what the admin app shows: the state, the game and its progress, and the games there are."""
        context = self._context
        return {
            "state": self._state.value,
            "game": context.info.key if context is not None and self.active else None,
            "progress": context.progress if context is not None and self.active else "",
            "kids": context.kids if context is not None and self.active else False,
            "join_url": context.join_url if context is not None and self.active else "",
            "stories": self._stories.status() if self._stories is not None else None,
            "games": [
                {
                    "key": game.key,
                    "title": game.title,
                    "pitch": game.pitch,
                    "kind": game.kind,
                    "languages": list(game.languages),
                }
                for game in GAMES.values()
                if game.key in self._factories
            ],
        }

    # Starting ------------------------------------------------------------------------------------

    async def request(self, request: GameRequest) -> QuickReply:
        """Answer a spoken request to play: a story past the kids' limit is refused, anything else is offered."""
        story = request.story or (request.game is not None and request.game.kind == "story")
        self._by_parent = False
        if story:
            asked = await self.story_asked()
            if asked is None:
                language = request.language if request.language in _NO_MORE_STORIES else "es"
                return QuickReply(self.no_more_stories(language), language, "game")
            self._by_parent = asked
        return self.offer(request)

    async def story_asked(self) -> bool | None:
        """Check who just asked for a story: True a parent, False the kids with stories left, None refused.

        None is the kids past their limit; nothing is said. With stories left only the voice is checked (no wait); past the limit the camera looks too.
        """
        if self._stories is None:
            return False
        if self._stories.left() > 0:
            return await self._services.parent_spoke(False)
        if await self._services.parent_spoke(True):
            logger.info("Story past the kids' limit: a parent asked")
            return True
        logger.info("Story refused: the kids' %d stories this %s are told", self._stories.told(), self._half())
        return None

    def no_more_stories(self, language: str) -> str:
        """Return "Ya les conté tres cuentos esta mañana…" for this half of the day, in ``language`` (es or it)."""
        morning = self._stories.morning() if self._stories is not None else True
        return _NO_MORE_STORIES.get(language, _NO_MORE_STORIES["es"])[0 if morning else 1]

    def _half(self) -> str:
        return "morning" if self._stories is None or self._stories.morning() else "afternoon"

    def offer(self, request: GameRequest) -> QuickReply:
        """Ask whether to play the requested game (or which one); the yes, a pat or a name starts it."""
        language = request.language
        game = request.game if request.game is not None and request.game.key in self._factories else None
        if game is not None and language not in game.languages:
            language = game.languages[0]
        self._offered, self._language, self._asked_at = game, language, self._services.clock()
        self._set_state(GameState.ASKING)
        story = request.story or (request.game is not None and request.game.kind == "story")
        if game is None and story and (stories := _titles(language, self._factories, kind="story")):
            text = _STORY_MENU[language].format(titles=stories)
        elif game is None:
            language = language if language in _MENU else "es"
            self._language = language
            text = _MENU[language].format(titles=_titles(language, self._factories))
        else:
            text = start_question(game, language)
        logger.info("Game offered: %s", game.key if game is not None else "which game")

        async def listen() -> str | None:
            self._services.expect_answer(self._start_answer, language)
            return None

        return QuickReply(text, language, "game", after=listen)

    async def _start_answer(self, text: str) -> QuickReply:
        """Take the answer to the start question: yes starts it, a game's name starts that one, no drops it."""
        return self._answer_start(words(text))

    def _answer_start(self, said: str) -> QuickReply:
        language = self._language
        if self._state is not GameState.ASKING:
            return QuickReply(None, language, "game")
        request = parse_game_request(said)
        named = request.game if request is not None else find_game(said)
        if named is not None and named.key in self._factories:
            self._start_asked(named.key, language)
        elif said in YES_WORDS and self._offered is not None:
            self._start_asked(self._offered.key, language)
        elif said in NO_WORDS:
            self._set_state(GameState.IDLE)
            return QuickReply(_NOT_NOW[language], language, "game")
        else:
            logger.info("Game not started: the answer was neither yes nor a game")
            self._set_state(GameState.IDLE)
        return QuickReply(None, language, "game")

    def _start_asked(self, key: str, language: str) -> None:
        """Start ``key`` after a yes (or a pat) to the start question; a story past the limit is refused aloud."""
        if self.start(key, language, by_parent=self._by_parent) is not None and self._is_story(key):
            self._set_state(GameState.IDLE)
            self._say_no_more_stories(language)

    def _say_no_more_stories(self, language: str) -> None:
        spoken = language if language in _NO_MORE_STORIES else "es"
        self._spawn(self._services.speak(self.no_more_stories(spoken), spoken), "game-say")

    def card_in(self, key: str, language: str) -> None:
        """Play the game of a card put in his hat, or play on when it is the one under way.

        Whoever holds the card is not known, so its story counts as the kids'; past their limit he says so.
        """
        self._card = key
        if self.active and self._context is not None and self._context.info.key == key:
            self.resume(say=True)
            return
        problem = self.start(key, language)
        if problem is None:
            return
        logger.info("Card not played: %s", key)
        if self._is_story(key) and key in self._factories:
            if self._state is GameState.ASKING:
                self._set_state(GameState.IDLE)
            self._say_no_more_stories(language)

    def card_out(self) -> None:
        """Pause the game of the card just taken out; putting it back plays on."""
        key, self._card = self._card, None
        if self._state is GameState.PLAYING and self._context is not None and self._context.info.key == key:
            self.pause()
            self._card_out = True

    @staticmethod
    def _is_story(key: str) -> bool:
        return key in GAMES and GAMES[key].kind == "story"

    def start(self, key: str, language: str, kids: bool = False, *, by_parent: bool = False) -> str | None:
        """Start game ``key`` now (a yes, Gemini or the admin app); return why it cannot start instead.

        ``by_parent``: Eduardo or Adriana asked, or the admin app; a story they start is not counted and may go
        past the kids' limit.
        """
        factory = self._factories.get(key)
        if factory is None:
            return f"There is no game {key!r}."
        counted = self._is_story(key) and self._stories is not None and not by_parent
        if counted and self._stories is not None and self._stories.left() <= 0:
            logger.info("Story not started: %s; the kids' stories this %s are told", key, self._half())
            return (
                f"The children have had their {self._stories.told()} stories this {self._half()}; only Eduardo "
                "or Adriana can start another (by voice or the app)."
            )
        if self.active:
            self.end("another game", say=False)
        game = factory()
        if language not in game.info.languages:
            language = game.info.languages[0]
        services = self._services
        context = GameContext(info=game.info, language=language, services=services, kids=kids)
        context.stories, context.by_parent = self._stories, by_parent
        services.hint_answers([])  # the last game's words are not this one's
        context.resume = lambda: self.resume(say=True)
        context.active_at = services.clock()
        self._game, self._context, self._language = game, context, language
        self._restore_screen = services.save_screen()
        self._spawn(services.pause_music(), "game-pause-music")
        self._set_state(GameState.PLAYING)
        if game.ambience is not None:
            services.room(game.ambience)
        self._task = asyncio.get_running_loop().create_task(self._play(game, context), name=f"game-{key}")
        if counted and self._stories is not None:
            self._stamp = self._stories.count(key)
        who = ", kids" if kids else ""
        who += ", by a parent" if by_parent and self._is_story(key) else ""
        logger.info("Game started: %s (%s%s)", key, language, who)
        return None

    async def _play(self, game: Game, context: GameContext) -> None:
        try:
            await game.play(context)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Game %s failed", context.info.key)
        if self._context is context:
            logger.info("Game over: %s", context.info.key)
            self._finish()
            following = context.next_game
            if following is not None and following in self._factories:
                logger.info("Game switched: %s to %s", context.info.key, following)
                problem = self.start(following, context.language, kids=context.kids, by_parent=context.next_by_parent)
                if problem is not None and self._is_story(following):
                    self._say_no_more_stories(context.language)

    # While playing -------------------------------------------------------------------------------

    def heard(self, text: str) -> bool:
        """Offer a room transcript (said without the name); True when the game or the host acted on it."""
        said = words(text)
        if self._state is GameState.ASKING:
            if said in YES_WORDS or said in NO_WORDS or find_game(said) is not None:
                reply = self._answer_start(said)
                if reply.text:
                    self._say(reply.text)
                return True
            return False
        context, game = self._context, self._game
        if context is None or game is None or not self.active:
            return False
        if said in QUIT_WORDS:
            self.end("asked")
        elif said in PAUSE_WORDS:
            if self._state is GameState.PLAYING:
                self.pause()
                self._say(_PAUSED[self._language])
        elif said in RESUME_WORDS:
            if self._state is GameState.PAUSED:
                self.resume(say=True)
        elif self._state is GameState.PLAYING and game.heard(context, text):
            context.played()
        else:
            return False
        return True

    async def addressed(self, text: str) -> QuickReply | None:
        """Answer a request to Reachy by name (or his name alone) while a game runs; None when no game does."""
        said = words(text)
        language = self._language
        if self._state is GameState.ASKING:
            return self._answer_start(said)
        if not self.active:
            return None
        if self._state is GameState.PLAYING:
            self.pause()
        if said in QUIT_WORDS:
            ended = self._ended_line()
            self.end("asked", say=False)
            return QuickReply(ended, language, "game")
        if said in RESUME_WORDS or said in YES_WORDS:
            self.resume()
            return QuickReply(_RESUMED[language], language, "game")
        if said in PAUSE_WORDS:
            return QuickReply(_PAUSED[language], language, "game")
        if not said or said in NO_WORDS:
            return self._question(_PAUSED_ASK[language], self._pause_answer)
        assert self._context is not None
        self._resume_at = self._services.clock() + END_QUESTION_RESUME_S

        async def end_for(answer: str) -> QuickReply:
            return self._end_for(words(answer), text)

        return self._question(_ending_for(self._context.info, language), end_for)

    def _question(self, text: str, answer: Callable[[str], Awaitable[object]]) -> QuickReply:
        async def listen() -> str | None:
            self._services.expect_answer(answer, self._language)
            return None

        return QuickReply(text, self._language, "game", after=listen)

    async def _pause_answer(self, text: str) -> QuickReply:
        """Take the answer to "¿Seguimos o terminamos?"; anything else leaves the game paused."""
        said, language = words(text), self._language
        if self._state is not GameState.PAUSED:
            return QuickReply(None, language, "game")
        if said in RESUME_WORDS or said in YES_WORDS:
            self.resume()
            return QuickReply(_RESUMED[language], language, "game")
        if said in QUIT_WORDS or said in _STOP_ANSWERS:
            ended = self._ended_line()
            self.end("asked", say=False)
            return QuickReply(ended, language, "game")
        return QuickReply(None, language, "game")

    def _end_for(self, said: str, request: str) -> QuickReply:
        """Take the answer to "¿Lo terminamos?": yes ends the game and carries out ``request``; no plays on."""
        language = self._language
        self._resume_at = None
        if self._state is not GameState.PAUSED:
            return QuickReply(None, language, "game")
        if said in YES_WORDS or said in QUIT_WORDS:
            self.end("another request", say=False)
            self._services.hand_over(request)
            return QuickReply(None, language, "game")
        self.resume()
        return QuickReply(_RESUMED[language], language, "game")

    def pause(self) -> None:
        """Pause the game: its sound stops, the screen says so, timers stop, the head waits for a pat."""
        if self._state is not GameState.PLAYING or self._context is None or self._game is None:
            return
        self._paused_at = self._services.clock()
        self._set_state(GameState.PAUSED)
        self._game.paused(self._context)
        self._services.restore_lights()
        self._services.show(render_game_paused(self._context.info.title[self._language], self._language))
        logger.info("Game paused: %s", self._context.info.key)

    def resume(self, *, say: bool = False) -> None:
        """Play on from where the game was paused."""
        if self._state is not GameState.PAUSED or self._context is None:
            return
        self._resume_at = None
        self._context.played()
        self._set_state(GameState.PLAYING)
        if self._game is not None and self._game.ambience is not None:
            self._services.room(self._game.ambience)
        if self._context.screen:
            self._services.show(self._context.screen)
        if say:
            self._say(_RESUMED[self._language])
        logger.info("Game resumed: %s", self._context.info.key)

    def end(self, reason: str, *, say: bool = True) -> None:
        """End the game now; the screen goes back to what it was, and Reachy listens as usual."""
        if not self.active or self._context is None:
            if self._state is GameState.ASKING:
                self._set_state(GameState.IDLE)
            return
        logger.info("Game ended: %s (%s)", self._context.info.key, reason)
        task, self._task = self._task, None
        if task is not None and task is not asyncio.current_task():
            task.cancel()
        ended = self._ended_line()
        self._finish()
        if say:
            self._say(ended)

    def _finish(self) -> None:
        """Put back what the game took and go idle."""
        restore, self._restore_screen = self._restore_screen, None
        stamp, self._stamp = self._stamp, None
        context = self._context
        if stamp is not None and self._stories is not None and context is not None:
            if context.played_s < COUNTS_AFTER_S:
                self._stories.uncount(stamp)
        self._set_state(GameState.IDLE)
        self._game = None
        self._services.restore_lights()
        if restore is not None:
            try:
                restore()
            except Exception as error:
                logger.warning("Screen not restored after the game: %s", type(error).__name__)

    # Plumbing ------------------------------------------------------------------------------------

    def _ended_line(self) -> str:
        """Return "Listo, se acabó el juego." (or "el cuento") in the game's language."""
        context = self._context
        story = context is not None and context.info.kind == "story"
        return (_ENDED_STORY if story else _ENDED)[self._language]

    def _set_state(self, state: GameState) -> None:
        self._state = state
        self._card_out = False
        if state is GameState.IDLE:
            self._services.hint_answers([])
        context = self._context
        if context is not None:
            if state is GameState.PLAYING:
                context.running.set()
            else:
                context.running.clear()
        # The head is held still (no breathing, no speech wobble) only while a pat means something.
        patting = state is GameState.PLAYING and self._game is not None and self._game.holds_head
        self._hold_head(patting or state in (GameState.ASKING, GameState.PAUSED))
        if state is not GameState.IDLE and (self._watch is None or self._watch.done()):
            self._watch = asyncio.get_running_loop().create_task(self._watch_loop(), name="game-watch")

    def _hold_head(self, hold: bool) -> None:
        if hold != self._head_held:
            self._head_held = hold
            self._services.quiet_head(hold)

    def _say(self, text: str) -> None:
        self._spawn(self._services.speak(text, self._language), "game-say")

    def _spawn(self, work: Awaitable[Any], name: str) -> None:
        async def run() -> None:
            try:
                await work
            except Exception as error:
                logger.warning("%s failed: %s", name, type(error).__name__)

        task = asyncio.get_running_loop().create_task(run(), name=name)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _watch_loop(self) -> None:
        """Pats, playing time, a ringing call, and the quiet that ends a game, every tick until idle."""
        services = self._services
        seen = services.touches()
        held_at = services.clock()
        last = services.clock()
        while self._state is not GameState.IDLE:
            await asyncio.sleep(_TICK_S)
            now = services.clock()
            context = self._context
            if self._state is GameState.PLAYING and context is not None:
                context.played_s += now - last
            last = now
            touches = services.touches()
            patted = touches > seen
            seen = touches
            if self._head_held and now - held_at >= HOLD_RENEW_S:
                services.quiet_head(True)
                held_at = now
            if self._state is GameState.ASKING:
                if patted and self._offered is not None:
                    logger.info("Game started by a pat")
                    self._start_asked(self._offered.key, self._language)
                elif now - self._asked_at >= ASK_TIMEOUT_S:
                    logger.info("Game not started: no answer")
                    self._set_state(GameState.IDLE)
                continue
            if context is None:
                continue
            if self._state is GameState.PLAYING:
                if services.call_busy():
                    self.pause()
                elif now - context.active_at >= IDLE_END_S:
                    self.end("nobody playing")
            elif self._state is GameState.PAUSED:
                # With its card out, a touch is someone at the card slot, not a pat.
                if patted and not self._card_out and not services.call_busy():
                    self.resume(say=True)
                elif self._resume_at is not None and now >= self._resume_at:
                    self.resume()
                elif now - self._paused_at >= PAUSED_END_S:
                    self.end("paused too long", say=False)
