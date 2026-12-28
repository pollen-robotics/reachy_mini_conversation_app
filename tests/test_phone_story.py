"""Stories on a phone: lines played there, the children heard through its mic, the next story picked, pauses."""

import io
import json
import asyncio
from typing import Any
from collections.abc import Sequence

import numpy as np
import pytest
from PIL import Image

from reachy_mini_conversation_app import phone_story
from reachy_mini_conversation_app.games.base import Game, GameContext
from reachy_mini_conversation_app.phone_story import (
    JOINED,
    PhoneStory,
    AudioStream,
    PhoneStories,
    joined_in,
    answered_by,
)
from reachy_mini_conversation_app.games.catalog import GameInfo
from reachy_mini_conversation_app.games.big_brain_audio import RATE


def _noise(seconds: float, db: float, seed: int = 0) -> np.ndarray[Any, np.dtype[np.int16]]:
    """Return white noise at ``db`` RMS below full scale."""
    level = 10 ** (db / 20) * 32768
    samples = np.random.default_rng(seed).normal(0, level, int(RATE * seconds))
    return np.clip(samples, -32768, 32767).astype(np.int16)


def _car(roar: bool) -> np.ndarray[Any, np.dtype[np.int16]]:
    """Five seconds of a car's hum at -35 dB, with a one-second roar at -12 dB in the middle when ``roar``."""
    samples = _noise(5.0, -35.0)
    if roar:
        samples[2 * RATE : 3 * RATE] += _noise(1.0, -12.0, seed=1)
    return samples


def test_a_roar_counts_over_the_cars_hum_and_the_hum_alone_does_not() -> None:
    """Joining in is a noise clearly over the window's own hum; a loud car alone, or a faint blip, is not."""
    assert joined_in(_car(roar=True), RATE)
    assert not joined_in(_car(roar=False), RATE)
    quiet = _noise(5.0, -70.0)
    quiet[RATE : RATE + RATE // 2] += _noise(0.5, -55.0, seed=2)  # well over a silent room, but under the floor
    assert not joined_in(quiet, RATE)
    assert not joined_in(np.zeros(0, dtype=np.int16), RATE)


def _info(key: str) -> GameInfo:
    return GameInfo(
        key=key,
        names=frozenset({key}),
        title={"es": f"Cuento {key}", "it": f"Storia {key}", "en": key},
        pitch={},
        rules="",
        kind="story",
        languages=("es", "it"),
    )


class _Story(Game):
    """A story with one line, one noise, one choice (with hints), and maybe a next story."""

    def __init__(self, key: str, following: str | None = None) -> None:
        self.info = _info(key)
        self.following = following
        self.answers: list[str | None] = []

    async def play(self, context: GameContext) -> None:
        services = context.services
        assert services.say_audio is not None and not services.can_pat
        tone = np.full(RATE // 10, 1000, dtype=np.int16)
        await services.say_audio(RATE, tone, "Había una vez", context.language, None)
        for cloud in (False, True):
            services.hint_answers(["roja", "azul"] if cloud else [])
            answered: asyncio.Future[str] = asyncio.get_running_loop().create_future()

            async def answer(text: str, answered: asyncio.Future[str] = answered) -> None:
                answered.set_result(text)

            await services.say_audio(RATE, tone, "¿?", context.language, answer, listen_s=1.0, cloud=cloud)
            self.answers.append(await asyncio.wait_for(answered, 5.0))
        services.show(_png())
        context.next_game = self.following


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("L", (1536, 1024), 128).save(buffer, "PNG")
    return buffer.getvalue()


class _Phone:
    """The phone's end: plays each mark at once, then answers a question with ``heard`` and says it is done."""

    def __init__(self, heard: np.ndarray[Any, np.dtype[np.int16]]) -> None:
        self.heard = heard
        self.messages: list[dict[str, Any]] = []
        self.audio = 0
        self.story: PhoneStory | None = None

    async def send(self, message: str | bytes) -> None:
        if isinstance(message, bytes):
            self.audio += len(message)
            return
        payload = json.loads(message)
        self.messages.append(payload)
        if "clip" in payload:
            assert self.story is not None
            self.story.received(json.dumps({"played": payload["clip"]}))
            if payload["listen"]:
                assert payload["listen"] == pytest.approx(1.0 + phone_story.LISTEN_TAIL_S)
                for at in range(0, len(self.heard), RATE // 10):
                    self.story.received(self.heard[at : at + RATE // 10].astype("<i2").tobytes())
                self.story.received(json.dumps({"heard": payload["clip"]}))


def _session(
    encoder: tuple[str, ...], stories: dict[str, Game], heard: np.ndarray[Any, np.dtype[np.int16]], **hearing: Any
) -> tuple[PhoneStory, _Phone]:
    phone = _Phone(heard)
    factories = {key: (lambda game=game: game) for key, game in stories.items()}
    session = PhoneStories(factories, encoder=encoder, **hearing).session(phone.send)
    phone.story = session
    return session, phone


@pytest.mark.asyncio
async def test_a_story_plays_on_the_phone_and_hears_the_children(passthrough_encoder: tuple[str, ...]) -> None:
    """Every line plays there; the roar counts without a speech model; the choice goes to Scribe with its hints."""
    heard_by_scribe: list[tuple[int, Sequence[str]]] = []

    async def scribe(audio: Any, hints: Sequence[str]) -> str:
        heard_by_scribe.append((audio[0], tuple(hints)))
        return "¡la roja!"

    async def local(audio: Any, *, language: str = "") -> str:
        raise AssertionError("Scribe heard it")

    game = _Story("a")
    session, phone = _session(passthrough_encoder, {"a": game}, _car(roar=True), cloud=scribe, local=local)
    await asyncio.wait_for(session.tell("a", "it"), 10.0)
    assert game.answers == [JOINED, "¡la roja!"]
    assert heard_by_scribe == [(RATE, ("roja", "azul"))]
    assert phone.messages[0] == {"ready": True, "audio": "audio/mpeg"}
    assert phone.messages[1] == {"story": "a", "title": "Storia a"}
    assert [m["clip"] for m in phone.messages if "clip" in m] == [1, 2, 3]
    assert phone.messages[-2]["picture"].startswith("data:image/jpeg;base64,")
    assert phone.messages[-1] == {"end": True}


@pytest.mark.asyncio
async def test_silence_is_heard_as_nothing_and_a_failed_scribe_falls_back_to_the_local_model(
    passthrough_encoder: tuple[str, ...],
) -> None:
    """The hum alone does not join in; Scribe failing hands the choice to the local speech model, in the language."""

    async def scribe(audio: Any, hints: Sequence[str]) -> str:
        raise TimeoutError

    languages: list[str] = []

    async def local(audio: Any, *, language: str = "") -> str:
        languages.append(language)
        return ""

    game = _Story("a")
    session, _ = _session(passthrough_encoder, {"a": game}, _car(roar=False), cloud=scribe, local=local)
    await asyncio.wait_for(session.tell("a", "es"), 10.0)
    assert game.answers == ["", ""]
    assert languages == ["es"]


@pytest.mark.asyncio
async def test_the_story_picked_at_the_end_is_told_next(passthrough_encoder: tuple[str, ...]) -> None:
    """Another story picked at "¿Otro cuento?" is told on the same phone, then the stories end."""
    first, second = _Story("a", following="b"), _Story("b")
    session, phone = _session(passthrough_encoder, {"a": first, "b": second}, _car(roar=False))
    await asyncio.wait_for(session.tell("a", "es"), 10.0)
    assert [m["story"] for m in phone.messages if "story" in m] == ["a", "b"]
    assert second.answers == ["", ""]
    assert phone.messages[-1] == {"end": True}


@pytest.mark.asyncio
async def test_a_pause_on_the_phone_holds_the_story(passthrough_encoder: tuple[str, ...]) -> None:
    """Pausing stops the story's clock and its waits; resuming lets it go on."""

    class Waiting(Game):
        info = _info("w")

        async def play(self, context: GameContext) -> None:
            await context.sleep(0.2)

    phones: list[str | bytes] = []

    async def send(message: str | bytes) -> None:
        phones.append(message)

    session = PhoneStories({"w": Waiting}, encoder=passthrough_encoder).session(send)
    telling = asyncio.create_task(session.tell("w", "es"))
    await asyncio.sleep(0.05)
    session.received('{"pause": true}')
    await asyncio.sleep(0.4)
    assert not telling.done()
    session.received('{"pause": false}')
    await asyncio.wait_for(telling, 2.0)
    assert json.loads([m for m in phones if isinstance(m, str)][-1]) == {"end": True}


@pytest.mark.asyncio
async def test_lines_follow_each_other_however_late_the_phone_is(passthrough_encoder: tuple[str, ...]) -> None:
    """A phone seconds behind opens no gap between lines, skips the silence after a question, and hears the end."""

    class Talking(Game):
        info = _info("t")

        async def play(self, context: GameContext) -> None:
            say = context.services.say_audio
            assert say is not None
            tone = np.full(RATE // 2, 1000, dtype=np.int16)
            await say(RATE, tone, "uno", "es", None)
            await say(RATE, tone, "dos", "es", None)
            answered = asyncio.Event()

            async def answer(text: str) -> None:
                answered.set()

            await say(RATE, tone, "¿?", "es", answer, listen_s=1.0, cloud=False)
            await answered.wait()
            await say(RATE, tone, "tres", "es", None)
            await say(RATE, tone, "cuatro", "es", None)

    delay = 1.5
    messages: list[dict[str, Any]] = []
    reported: list[int] = []

    async def send(message: str | bytes) -> None:
        if isinstance(message, bytes):
            return
        payload = json.loads(message)
        messages.append(payload)
        if "clip" in payload:

            def late(clip: int = payload["clip"], listen: float = payload["listen"]) -> None:
                reported.append(clip)
                session.received(json.dumps({"played": clip}))
                if listen:
                    asyncio.get_running_loop().call_later(0.1, session.received, json.dumps({"heard": clip}))

            asyncio.get_running_loop().call_later(delay, late)

    session = PhoneStories({"t": Talking}, encoder=passthrough_encoder).session(send)
    await asyncio.wait_for(session.tell("t", "es"), 15.0)
    ends = [m["at"] for m in messages if "clip" in m]
    step = 0.5 + phone_story.LINE_GAP_S
    assert np.diff(ends)[[0, 1, 3]] == pytest.approx([step] * 3, abs=0.01)
    skips = [m["skip"] for m in messages if "skip" in m]
    assert len(skips) == 1
    assert skips[0] == pytest.approx(ends[3] - 0.5 - phone_story.MARK_DELAY_S, abs=0.01)
    assert reported == [1, 2, 3, 4, 5]  # the end waited for the last line
    assert messages[-1] == {"end": True}


def test_only_known_stories_and_one_phone_at_a_time() -> None:
    """A story that isn't here, or a second phone, is refused with a reason."""
    stories = PhoneStories({"a": lambda: _Story("a")})
    assert stories.refusal("a") == ""
    assert stories.refusal("nope") == "That story isn't here."
    stories.busy = True
    assert stories.refusal("a") == "A story is already playing on a phone."


@pytest.mark.asyncio
async def test_the_stream_places_lines_in_order_with_silence_between_and_stops_while_paused(
    passthrough_encoder: tuple[str, ...],
) -> None:
    """Lines follow each other where queued; the stream keeps flowing (silence) ahead of its clock, not while paused."""
    pieces: list[bytes] = []
    stream = AudioStream(pieces.append, passthrough_encoder)
    running = asyncio.create_task(stream.run())
    await asyncio.sleep(0.3)
    first = stream.queue(np.full(RATE // 2, 1000, dtype=np.int16))
    second = stream.queue(np.full(RATE // 4, 2000, dtype=np.int16))
    assert second == pytest.approx(first + 0.25)
    assert first >= phone_story.STREAM_LEAD_S  # after the silence already written ahead
    deadline = asyncio.get_running_loop().time() + 5.0
    while sum(map(len, pieces)) < second * RATE * 2:
        assert asyncio.get_running_loop().time() < deadline, "the stream did not reach the second line"
        await asyncio.sleep(0.05)
    samples = np.frombuffer(b"".join(pieces), dtype="<i2")
    start = round((first - 0.5) * RATE)
    assert np.all(samples[:start] == 0)
    assert np.all(samples[start : start + RATE // 2] == 1000)
    assert np.all(samples[start + RATE // 2 : round(second * RATE)] == 2000)
    stream.paused = True
    await asyncio.sleep(0.3)  # what was written before the pause comes through
    held = sum(map(len, pieces))
    await asyncio.sleep(0.4)
    assert sum(map(len, pieces)) == held
    running.cancel()


@pytest.mark.asyncio
async def test_without_an_encoder_the_phone_is_told_why() -> None:
    """No ffmpeg on the Mac mini: the phone gets a reason instead of silence."""
    messages: list[str | bytes] = []

    async def send(message: str | bytes) -> None:
        messages.append(message)

    session = PhoneStories({"a": lambda: _Story("a")}, encoder=("/no/such/encoder",)).session(send)
    await asyncio.wait_for(session.tell("a", "es"), 5.0)
    assert json.loads(messages[-1]) == {"error": "Stories on the phone need ffmpeg on the Mac mini."}


def test_the_kids_are_done_only_after_a_noise_and_then_quiet() -> None:
    """Hum, a noise still going, a pause too short, or the question's own echo at the start do not end listening."""
    car = _car(roar=True)  # the roar is from 2 s to 3 s
    assert answered_by(_car(roar=False), RATE) is None
    assert answered_by(car[: int(2.8 * RATE)], RATE) is None
    assert answered_by(car[: int(3.7 * RATE)], RATE) is None
    assert answered_by(car[: int(4.1 * RATE)], RATE) is not None
    echo = _noise(3.0, -35.0)
    echo[: int(0.4 * RATE)] += _noise(0.4, -12.0, seed=3)
    assert answered_by(echo, RATE) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cloud", "said", "early"), [(False, "", True), (True, "la roja", True), (True, "mmm", False)]
)
async def test_listening_ends_once_the_kids_have_answered(
    passthrough_encoder: tuple[str, ...], cloud: bool, said: str, early: bool
) -> None:
    """A roar, or a choice Scribe hears clearly, stops the phone early; a muddle is heard to the end of the window."""
    answers: list[str] = []
    messages: list[dict[str, Any]] = []

    class Asking(Game):
        info = _info("q")

        async def play(self, context: GameContext) -> None:
            services = context.services
            assert services.say_audio is not None
            services.clear_answers((lambda text: "roja" in text) if cloud else None)
            done = asyncio.Event()

            async def answer(text: str) -> None:
                answers.append(text)
                done.set()

            tone = np.full(RATE // 10, 1000, dtype=np.int16)
            await services.say_audio(RATE, tone, "¿?", "es", answer, listen_s=1.0, cloud=cloud)
            await done.wait()

    async def scribe(audio: Any, hints: Sequence[str]) -> str:
        return said

    async def send(message: str | bytes) -> None:
        if isinstance(message, bytes):
            return
        payload = json.loads(message)
        messages.append(payload)
        if "clip" in payload:
            session.received(json.dumps({"played": payload["clip"]}))
            session.received(_car(roar=True)[: int(4.5 * RATE)].astype("<i2").tobytes())
            if not early:
                asyncio.get_running_loop().call_later(0.6, session.received, json.dumps({"heard": payload["clip"]}))

    session = PhoneStories({"q": Asking}, encoder=passthrough_encoder, cloud=scribe).session(send)
    await asyncio.wait_for(session.tell("q", "es"), 5.0)
    assert answers == [said if cloud else JOINED]
    assert any("enough" in message for message in messages) is early
