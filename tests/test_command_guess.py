"""Tests for the second opinion on requests no quick command took."""

import json
import asyncio
from typing import Any

import httpx
import pytest

from reachy_mini_conversation_app.home_devices import Routine
from reachy_mini_conversation_app.command_guess import COMMANDS, CommandGuesser
from reachy_mini_conversation_app.quick_commands import parse


ROUTINES = (Routine(say=("movie mode", "modo película")), Routine(say=("good night",), sleep=True))


def _answering(choice: str, probability: float, asked: list[dict[str, Any]] | None = None) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if asked is not None:
            asked.append(json.loads(request.content))
        answer = {"type": "choice", "choice": choice, "probabilities": {choice: probability}}
        return httpx.Response(200, json={"answers": {"command": answer}, "usage": {"total_input_tokens": 300}})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_every_command_is_one_the_quick_commands_know() -> None:
    """A guess nobody can run would only add a wait."""
    for name, (_meaning, said) in COMMANDS.items():
        for language, text in said.items():
            command = parse(text)
            assert command is not None and command.language == language, (name, language)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text", "choice", "probability", "expected"),
    [
        ("Spengi la luz.", "lights_off", 0.95, "apaga las luces"),
        ("Turn of the lice.", "lights_off", 0.95, "turn off the lights"),
        ("Turn off the lice.", "lights_off", 0.95, "turn off the lights"),
        ("Movie World.", "routine_0", 0.97, "movie mode"),
        ("Spengi la luz.", "lights_off", 0.89, None),
        ("Paga la cuenta.", "other", 0.99, None),
        ("Spengi la luz.", "made_up", 0.99, None),
    ],
)
async def test_a_sure_guess_comes_back_as_a_quick_command(
    text: str, choice: str, probability: float, expected: str | None
) -> None:
    """Only a listed command with a high probability is acted on, in the language spoken."""
    guess = CommandGuesser(
        api_key="key", routines=lambda: ROUTINES, act=True, client=_answering(choice, probability), timeout_s=5.0
    )
    assert await guess(text) == expected


@pytest.mark.asyncio
async def test_a_guess_never_runs_a_sleep_routine_that_goes_by_the_same_words() -> None:
    """Routines come before ordinary commands, so "turn off the lights" could put him to sleep."""
    routine = Routine(say=("Turn off the lights",), sleep=True)
    guess = CommandGuesser(
        api_key="key", routines=lambda: (routine,), act=True, client=_answering("lights_off", 0.99), timeout_s=5.0
    )
    assert await guess("Turn of the lice.") is None


@pytest.mark.asyncio
async def test_only_logging_asks_in_the_background_and_changes_nothing() -> None:
    """The trial mode: the conversation opens as before while the guess is written down."""
    asked: list[dict[str, Any]] = []
    guess = CommandGuesser(api_key="key", routines=lambda: ROUTINES, client=_answering("lights_off", 0.99, asked))
    assert await guess("Spengi la luz.") is None
    await asyncio.gather(*guess._background)
    [request] = asked
    criteria = request["questions"]["command"]["criteria"]
    assert "routine_0" in criteria and "routine_1" not in criteria  # falling asleep is never guessed


@pytest.mark.asyncio
async def test_long_requests_and_known_commands_are_not_asked_about() -> None:
    """A known command was left to the conversation on purpose; a long one says more than a guess keeps."""
    asked: list[dict[str, Any]] = []
    guess = CommandGuesser(api_key="key", act=True, client=_answering("lights_off", 0.99, asked))
    assert await guess("next song") is None
    assert await guess("can you tell me why the lights were off this morning") is None
    assert asked == []


@pytest.mark.asyncio
async def test_a_slow_or_failing_model_leaves_it_to_the_conversation() -> None:
    """The request is held up no longer than the timeout."""

    async def slow(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5.0)
        return httpx.Response(200)

    for transport in (httpx.MockTransport(slow), httpx.MockTransport(lambda _request: httpx.Response(503))):
        guess = CommandGuesser(api_key="key", act=True, client=httpx.AsyncClient(transport=transport), timeout_s=0.05)
        assert await asyncio.wait_for(guess("Spengi la luz."), timeout=1.0) is None
