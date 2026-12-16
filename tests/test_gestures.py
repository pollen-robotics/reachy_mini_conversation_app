import re
import sys
import json
import errno
import logging
import textwrap
import threading
import subprocess
from types import SimpleNamespace
from typing import Any
from pathlib import Path
from unittest.mock import MagicMock
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError

import reachy_mini_conversation_app.gestures as gestures_mod
import reachy_mini_conversation_app.dance_emotion_moves as dance_emotion_moves_mod
from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.gestures import GestureLibrary


_DIMENSIONS = 64
_WORD_IDS = {"accomplished": 10, "died": 11, "hello": 12, "weather": 13}
_LABELS = {"say": ["success1", "downcast1", "welcoming2", "none"], "react": ["success1", "downcast1", "none"]}
# Which word each label's output row responds to; an unknown sentence scores the same for every label.
_LABEL_WORDS = {"success1": "accomplished", "downcast1": "died", "welcoming2": "hello", "none": "weather"}


class _OneHotEncoder:
    """Stand in for SentencePiece and the ONNX session: each known word lights up its own dimension."""

    def encode(self, sentences: list[str]) -> list[list[int]]:
        return [[_WORD_IDS.get(word, 40) for word in re.findall(r"\w+", sentence.lower())] for sentence in sentences]

    def run(self, _outputs: None, inputs: dict[str, Any]) -> list[Any]:
        return [np.eye(_DIMENSIONS, dtype=np.float32)[inputs["input_ids"]]]


@pytest.fixture
def model_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Replace the downloaded model with the fake encoder and output layers that read it."""
    heads = {}
    for kind, labels in _LABELS.items():
        weight = np.zeros((len(labels), _DIMENSIONS), dtype=np.float32)
        for row, label in enumerate(labels):
            weight[row, _WORD_IDS[_LABEL_WORDS[label]] + 1] = 2.0  # +1: the model shifts SentencePiece ids
        heads[f"{kind}_weight"], heads[f"{kind}_bias"] = weight, np.zeros(len(labels), dtype=np.float32)
    np.savez(tmp_path / "gesture_heads.npz", **heads)
    (tmp_path / "gesture_labels.json").write_text(json.dumps(_LABELS))
    encoder = _OneHotEncoder()
    monkeypatch.setattr(gestures_mod, "hf_hub_download", lambda _repo, filename, **_kwargs: str(tmp_path / filename))
    monkeypatch.setattr(gestures_mod, "SentencePieceProcessor", lambda model_file: encoder)
    monkeypatch.setattr(gestures_mod.ort, "InferenceSession", lambda *_args, **_kwargs: encoder)
    monkeypatch.setattr(gestures_mod, "_session", None)


@pytest.fixture
def recorded_move_names(monkeypatch: pytest.MonkeyPatch, model_files: None) -> list[str]:
    """Replace the emotions library; the returned list is what the library offers."""
    move_names = ["success1", "downcast1", "welcoming2"]
    durations = {"success1": 2.5, "downcast1": 6.0, "welcoming2": 4.3}
    recorded_moves = SimpleNamespace(
        list_moves=lambda: move_names,
        get=lambda name: SimpleNamespace(duration=durations.get(name, 2.0), evaluate=lambda t: (t, None, None)),
    )
    monkeypatch.setattr(gestures_mod, "emotions_library", lambda: recorded_moves)
    return move_names


class _OldOnnxRuntimeError(Exception):
    """ONNX Runtime's own errors derive from Exception alone."""


def _record_sessions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failing: str | None
) -> list[tuple[str, str, Any]]:
    """Record which file and revision each session is created from; ``failing`` names a step that raises."""
    downloads: dict[str, str] = {}
    sessions: list[tuple[str, str, Any]] = []

    def download(
        _repo: str,
        filename: str,
        revision: str,
        local_dir: Path | None = None,
        local_files_only: bool = False,
        token: bool = True,
    ) -> str:
        if failing == "download" and "extended" in filename:
            raise FileNotFoundError("offline and not cached")
        downloads[filename] = revision
        return str(tmp_path / filename)

    def create(path: str, sess_options: Any, providers: list[str]) -> str:
        if failing == "session" and "extended" in path:
            raise _OldOnnxRuntimeError("unknown contrib op")
        name = Path(path).name
        sessions.append((name, downloads[name], sess_options.graph_optimization_level))
        return "session"

    monkeypatch.setattr(gestures_mod, "hf_hub_download", download)
    monkeypatch.setattr(gestures_mod.ort, "InferenceSession", create)
    monkeypatch.setattr(gestures_mod, "_session", None)
    return sessions


def test_the_session_loads_the_model_optimized_ahead_of_time(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Its graph is not optimized again: that is most of what creating the session costs."""
    sessions = _record_sessions(monkeypatch, tmp_path, failing=None)

    assert gestures_mod.gesture_session() == "session"

    optimized = gestures_mod._OPTIMIZED_MODEL_REVISION
    assert sessions == [
        ("model_qint8_extended.onnx", optimized, gestures_mod.ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
    ]


def test_the_optimized_model_and_its_weights_are_plain_files_in_one_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """ONNX Runtime refuses weights that resolve outside the model's folder, as the Hugging Face cache's symlinks do."""
    folders: dict[str, Path | None] = {}

    def download(
        _repo: str,
        filename: str,
        revision: str,
        local_dir: Path | None = None,
        local_files_only: bool = False,
        token: bool = True,
    ) -> str:
        folders[filename] = local_dir
        return str(tmp_path / filename)

    monkeypatch.setattr(gestures_mod, "hf_hub_download", download)
    monkeypatch.setattr(gestures_mod.ort, "InferenceSession", lambda *_args, **_kwargs: "session")
    monkeypatch.setattr(gestures_mod, "_session", None)

    gestures_mod.gesture_session()

    model_dir = folders["model_qint8_extended.onnx"]
    assert model_dir is not None and folders["model_qint8_extended.onnx.data"] == model_dir
    # Offline, a folder holding another revision's file would hand that file back.
    assert model_dir.name == gestures_mod._OPTIMIZED_MODEL_REVISION


_OPTIMIZED = gestures_mod._OPTIMIZED_MODEL_FILES
_ORIGINAL = gestures_mod._ORIGINAL_MODEL_FILE


def _startup_with(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, optimized_files: tuple[str, ...], original_cached: bool
) -> tuple[list[str], list[str]]:
    """Put some of the optimized model's finished files on disk, and maybe the original in the Hub cache.

    Returns the files sessions were created from and the downloads attempted, which startup must never make.
    """
    model_dir = gestures_mod._optimized_model_dir()
    model_dir.mkdir(parents=True)
    for filename in optimized_files:
        (model_dir / filename).write_bytes(b"onnx")
    created: list[str] = []
    downloads: list[str] = []

    def cached(repo: str, filename: str, revision: str) -> str | None:
        assert (repo, filename, revision) == (gestures_mod._MODEL_REPO, _ORIGINAL, gestures_mod._MODEL_REVISION)
        return str(tmp_path / "hub" / filename) if original_cached else None

    monkeypatch.setattr(gestures_mod, "try_to_load_from_cache", cached)
    monkeypatch.setattr(
        gestures_mod, "hf_hub_download", lambda _repo, filename, **_kwargs: downloads.append(filename) or filename
    )
    monkeypatch.setattr(
        gestures_mod.ort, "InferenceSession", lambda path, **_kwargs: created.append(Path(path).name) or "session"
    )
    return created, downloads


@pytest.mark.parametrize(
    "optimized_files, original_cached, loaded",
    [
        pytest.param(_OPTIMIZED, True, _OPTIMIZED[0], id="optimized model on disk"),
        pytest.param(_OPTIMIZED[:1], True, _ORIGINAL, id="its weights still downloading, maybe in another app"),
        pytest.param((), True, _ORIGINAL, id="updated from a version with only the original"),
        pytest.param((), False, None, id="first start"),
    ],
)
def test_startup_loads_the_best_model_already_on_disk_and_never_downloads(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    optimized_files: tuple[str, ...],
    original_cached: bool,
    loaded: str | None,
) -> None:
    """Startup looks only at finished files, so it never waits for a download, in this app or another one."""
    created, downloads = _startup_with(monkeypatch, tmp_path, optimized_files, original_cached)

    gestures_mod.prepare_gesture_session()

    assert created == ([] if loaded is None else [loaded])
    assert downloads == []


def _optimized_model_never_loads(monkeypatch: pytest.MonkeyPatch, created: list[str]) -> None:
    def create(path: str, **_kwargs: Any) -> str:
        if "extended" in path:
            raise _OldOnnxRuntimeError("unknown contrib op")
        created.append(Path(path).name)
        return "session"

    monkeypatch.setattr(gestures_mod.ort, "InferenceSession", create)


def test_startup_falls_back_to_the_cached_original_when_the_optimized_model_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A damaged optimized file still leaves gestures ready from the greeting, and is downloaded again after it."""
    created, downloads = _startup_with(monkeypatch, tmp_path, _OPTIMIZED, original_cached=True)
    _optimized_model_never_loads(monkeypatch, created)
    caplog.set_level(logging.WARNING, logger=gestures_mod.__name__)

    gestures_mod.prepare_gesture_session()

    assert created == [_ORIGINAL]
    assert "Optimized gesture model failed to load, trying the original" in caplog.text

    gestures_mod.fetch_optimized_model()

    assert downloads == list(_OPTIMIZED)


def test_a_model_that_fails_again_after_downloading_it_again_is_kept(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A model this ONNX Runtime cannot load is downloaded once more, not at every start."""
    created, downloads = _startup_with(monkeypatch, tmp_path, _OPTIMIZED, original_cached=True)
    _optimized_model_never_loads(monkeypatch, created)

    def download(_repo: str, filename: str, local_dir: Path, **_kwargs: Any) -> str:
        downloads.append(filename)
        (local_dir / filename).write_bytes(b"onnx")
        return str(local_dir / filename)

    monkeypatch.setattr(gestures_mod, "hf_hub_download", download)
    caplog.set_level(logging.WARNING, logger=gestures_mod.__name__)

    for _start in range(3):
        monkeypatch.setattr(gestures_mod, "_session", None)
        gestures_mod.prepare_gesture_session()
        gestures_mod.fetch_optimized_model()

    assert created == [_ORIGINAL] * 3
    assert downloads == list(_OPTIMIZED)
    assert "Optimized gesture model failed to load again, using the original" in caplog.text


def test_a_model_that_loads_clears_the_failed_load_marker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Once the model loads, a later failure, such as another damaged download, is downloaded again."""
    created, _downloads = _startup_with(monkeypatch, tmp_path, _OPTIMIZED, original_cached=True)
    marker = gestures_mod._optimized_model_dir() / gestures_mod._LOAD_FAILED_MARKER
    marker.touch()

    gestures_mod.prepare_gesture_session()

    assert created == [_OPTIMIZED[0]]
    assert not marker.exists()


def test_startup_loads_the_original_when_the_damaged_model_cannot_be_removed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A file another process has open on Windows cannot be removed: the fallback loads, and the next start retries."""
    created, downloads = _startup_with(monkeypatch, tmp_path, _OPTIMIZED, original_cached=True)
    _optimized_model_never_loads(monkeypatch, created)
    remove = Path.unlink

    def refuse(path: Path, missing_ok: bool = False) -> None:
        if path.name in _OPTIMIZED:
            raise PermissionError("in use by another process")
        remove(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", refuse)
    caplog.set_level(logging.WARNING, logger=gestures_mod.__name__)

    gestures_mod.prepare_gesture_session()

    assert created == [_ORIGINAL]
    assert "could not be removed, trying again at the next start: in use by another process" in caplog.text

    monkeypatch.setattr(Path, "unlink", remove)  # the other process has closed the file
    monkeypatch.setattr(gestures_mod, "_session", None)
    gestures_mod.prepare_gesture_session()
    gestures_mod.fetch_optimized_model()

    assert downloads == list(_OPTIMIZED)


@pytest.mark.parametrize(
    "optimized_files, loaded",
    [
        pytest.param(_OPTIMIZED, _OPTIMIZED[0], id="optimized model on disk"),
        pytest.param((), _ORIGINAL, id="updated from a version with only the original"),
    ],
)
def test_gestures_turned_on_mid_conversation_use_the_model_on_disk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, optimized_files: tuple[str, ...], loaded: str
) -> None:
    """With gestures off at startup, no session was created then: turning them on uses a model already on disk.

    Waiting for the optimized model's download instead left gestures unavailable for as long as it took.
    """
    created, downloads = _startup_with(monkeypatch, tmp_path, optimized_files, original_cached=True)

    gestures_mod.gesture_session()

    assert created == [loaded]
    assert downloads == []


def test_the_optimized_model_is_fetched_for_the_next_start_without_creating_a_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After an update the original runs this time; the optimized model downloads quietly for the next start."""
    model_dir = gestures_mod._optimized_model_dir()
    downloads: list[tuple[str, str, Path, object]] = []

    def download(_repo: str, filename: str, revision: str, local_dir: Path, token: object) -> str:
        downloads.append((filename, revision, local_dir, token))
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / filename).write_bytes(b"onnx")
        return str(local_dir / filename)

    monkeypatch.setattr(gestures_mod, "hf_hub_download", download)
    monkeypatch.setattr(gestures_mod.ort, "InferenceSession", MagicMock(side_effect=AssertionError("no session")))

    gestures_mod.fetch_optimized_model()
    gestures_mod.fetch_optimized_model()  # already on disk: nothing to do

    revision = gestures_mod._OPTIMIZED_MODEL_REVISION
    assert downloads == [(filename, revision, model_dir, False) for filename in _OPTIMIZED]
    assert gestures_mod._session is None


def _download_dir() -> Path:
    return gestures_mod._optimized_model_dir() / ".cache" / "huggingface" / "download"


def _finish_download(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Make the fetch's downloads complete at once, writing the model's final files."""
    downloads: list[str] = []

    def download(_repo: str, filename: str, local_dir: Path, **_kwargs: Any) -> str:
        downloads.append(filename)
        (local_dir / filename).write_bytes(b"onnx")
        return str(local_dir / filename)

    monkeypatch.setattr(gestures_mod, "hf_hub_download", download)
    return downloads


# Run in another process: start the fetch like the app does, with a download that, like Hugging Face Hub's, writes a
# partial file under the file's lock and is still running when the app stops normally.
_APP_STOPPED_MID_DOWNLOAD = textwrap.dedent(
    """
    import sys, time, threading
    from pathlib import Path
    import filelock
    import reachy_mini_conversation_app.gestures as gestures

    gestures.user_cache_dir = lambda *_args, **_kwargs: sys.argv[1]

    def stalled_download(_repo, filename, local_dir, **_kwargs):
        download_dir = Path(local_dir) / ".cache" / "huggingface" / "download"
        download_dir.mkdir(parents=True, exist_ok=True)
        with filelock.FileLock(download_dir / f"{filename}.lock"):
            (download_dir / f"hash.etag.{filename[-4:]}1234.incomplete").write_bytes(b"partial")
            threading.Event().wait()

    gestures.hf_hub_download = stalled_download
    gestures.fetch_optimized_model_in_background()
    while not any(Path(sys.argv[1]).rglob("*.incomplete")):
        time.sleep(0.01)
    """
)

# Run in another process: another app holding a file's download lock, until the test closes its input.
_ANOTHER_APP_DOWNLOADING = textwrap.dedent(
    """
    import sys
    import filelock

    with filelock.FileLock(sys.argv[1]):
        print("downloading", flush=True)
        sys.stdin.read()
    """
)


def test_the_next_fetch_removes_partial_downloads_a_stopped_app_left(monkeypatch: pytest.MonkeyPatch) -> None:
    """A partial file the app left when it stopped mid-download is removed by the next start's fetch.

    The app does not wait for the optional download when it stops, and the file is never resumed: each one could
    otherwise take up to 96 MB of the robot's storage.
    """
    app_cache = str(gestures_mod._optimized_model_dir().parents[1])
    stopped = subprocess.run(
        [sys.executable, "-c", _APP_STOPPED_MID_DOWNLOAD, app_cache], capture_output=True, text=True, timeout=120
    )
    assert stopped.returncode == 0, stopped.stderr
    assert len(list(_download_dir().glob("*.incomplete"))) == 1

    downloads = _finish_download(monkeypatch)
    gestures_mod.fetch_optimized_model()

    assert list(_download_dir().glob("*.incomplete")) == []
    assert downloads == list(_OPTIMIZED)


def test_a_first_start_on_a_full_disk_removes_an_interrupted_download_before_downloading(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Stopped during its first download, the app left a partial file: the next start removes it before downloading.

    On a robot short of storage the download, and the original model's after it, would otherwise fail at every start,
    leaving the robot without gestures.
    """
    created, _downloads = _startup_with(monkeypatch, tmp_path, (), original_cached=False)
    app_cache = str(gestures_mod._optimized_model_dir().parents[1])
    stopped = subprocess.run(
        [sys.executable, "-c", _APP_STOPPED_MID_DOWNLOAD, app_cache], capture_output=True, text=True, timeout=120
    )
    assert stopped.returncode == 0, stopped.stderr
    downloads: list[str] = []

    def download_on_a_full_disk(_repo: str, filename: str, local_dir: Path | None = None, **_kwargs: Any) -> str:
        if any(_download_dir().glob("*.incomplete")) or local_dir is None:
            raise OSError(errno.ENOSPC, "No space left on device")
        downloads.append(filename)
        (local_dir / filename).write_bytes(b"onnx")
        return str(local_dir / filename)

    monkeypatch.setattr(gestures_mod, "hf_hub_download", download_on_a_full_disk)

    gestures_mod.gesture_session()

    assert downloads == list(_OPTIMIZED)
    assert created == [_OPTIMIZED[0]]


def test_partial_files_of_a_download_in_another_app_are_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """Partial files are removed only when no app holds a download lock, then at the next fetch."""
    model_dir = gestures_mod._optimized_model_dir()
    _download_dir().mkdir(parents=True)
    for filename in _OPTIMIZED:
        (model_dir / filename).write_bytes(b"onnx")  # a finished model: the leftovers are all there is to do
    partial = _download_dir() / "hash.etag.5678abcd.incomplete"
    partial.write_bytes(b"partial")
    downloads = _finish_download(monkeypatch)

    other_app = subprocess.Popen(
        [sys.executable, "-c", _ANOTHER_APP_DOWNLOADING, str(_download_dir() / f"{_OPTIMIZED[1]}.lock")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert other_app.stdout is not None and other_app.stdout.readline() == "downloading\n"
        gestures_mod.fetch_optimized_model()
        assert partial.exists()
    finally:
        other_app.communicate(timeout=30)

    gestures_mod.fetch_optimized_model()

    assert not partial.exists()
    assert downloads == []


def test_a_failed_fetch_is_left_for_the_next_start(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Offline, the fetch gives up quietly; the conversation is not affected."""
    monkeypatch.setattr(gestures_mod, "hf_hub_download", MagicMock(side_effect=OSError("offline")))
    caplog.set_level(logging.INFO, logger=gestures_mod.__name__)

    gestures_mod.fetch_optimized_model()

    assert "trying again at the next start: offline" in caplog.text


def test_startup_does_not_wait_for_a_download_in_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    """A download after the greeting can stall; a conversation restarting meanwhile must still start."""
    monkeypatch.setattr(gestures_mod, "_session", None)
    monkeypatch.setattr(gestures_mod, "_session_lock", threading.Lock())
    created = MagicMock()
    monkeypatch.setattr(gestures_mod, "_optimized_session", created)
    gestures_mod._session_lock.acquire()  # gesture_session() is downloading in another thread
    try:
        finished = threading.Event()
        threading.Thread(target=lambda: (gestures_mod.prepare_gesture_session(), finished.set()), daemon=True).start()
        assert finished.wait(1.0)
    finally:
        gestures_mod._session_lock.release()
    created.assert_not_called()


def test_gesture_files_are_downloaded_without_a_token(
    recorded_move_names: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The repos are public, and a stored token that has expired makes the Hub refuse every download."""
    tokens: dict[str, object] = {}
    fake_download = gestures_mod.hf_hub_download

    def download(repo: str, filename: str, **kwargs: Any) -> str:
        tokens[filename] = kwargs.pop("token", "not given")
        kwargs.pop("local_dir", None)
        return str(fake_download(repo, filename, **kwargs))

    monkeypatch.setattr(gestures_mod, "hf_hub_download", download)

    GestureLibrary()

    assert tokens and all(token is False for token in tokens.values()), tokens


@pytest.mark.parametrize("failing", ["download", "session"])
def test_robots_that_cannot_use_the_optimized_model_load_the_original(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture, failing: str
) -> None:
    """Offline before its first download, or with an older ONNX Runtime, the cached original still gives gestures."""
    sessions = _record_sessions(monkeypatch, tmp_path, failing=failing)
    caplog.set_level(logging.WARNING, logger=gestures_mod.__name__)

    assert gestures_mod.gesture_session() == "session"

    original = gestures_mod._MODEL_REVISION
    assert sessions == [("model_qint8.onnx", original, gestures_mod.ort.GraphOptimizationLevel.ORT_ENABLE_ALL)]
    assert "Optimized gesture model unavailable, loading the original" in caplog.text


def test_match_picks_the_move_the_model_scores_highest(recorded_move_names: list[str]) -> None:
    """What the robot says and what it hears go through their own output layers."""
    gestures = GestureLibrary()

    said = gestures.match("Mission accomplished!", "say")
    heard = gestures.match("my dog died yesterday", "react")

    assert said is not None and said.emotion_name == "success1"
    assert said.duration == 2.5
    assert heard is not None and heard.emotion_name == "downcast1"


def test_match_returns_none_for_neutral_unsure_or_empty_sentences(recorded_move_names: list[str]) -> None:
    """The "none" label, a probability under the threshold and blank text all mean no gesture."""
    gestures = GestureLibrary()

    assert gestures.match("Nice weather today.", "say") is None
    assert gestures.match("Quantum chromodynamics describes gluons.", "say") is None
    assert gestures.match("   ", "react") is None


def test_match_logs_its_decision_and_duration(
    recorded_move_names: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    """Every sentence logs the chosen move, its probability and how long the model took."""
    caplog.set_level(logging.DEBUG, logger=gestures_mod.__name__)

    GestureLibrary().match("hello there", "say")

    assert re.search(
        r"Gesture model: welcoming2 for say sentence \(p=\d\.\d\d, p\(none\)=\d\.\d\d, 4 tokens, \d+ ms\)", caplog.text
    )


def test_long_turns_are_read_from_their_end(recorded_move_names: list[str]) -> None:
    """Past the model's 64 tokens, the start of a long turn is dropped and its ending decides the gesture."""
    rambling = " ".join(["so"] * 80)

    gesture = GestureLibrary().match(f"{rambling} and in the end my dog died", "react")

    assert gesture is not None and gesture.emotion_name == "downcast1"


def test_long_moves_are_cut_to_gesture_length_and_slow_to_a_stop(recorded_move_names: list[str]) -> None:
    """A six-second recording plays for three seconds, easing out over the last half second."""
    gesture = GestureLibrary().match("my dog died yesterday", "react")

    assert gesture is not None and gesture.duration == 3.0
    assert gesture.evaluate(1.0)[0] == 1.0
    assert gesture.evaluate(2.75)[0] == pytest.approx(2.6875)
    assert gesture.evaluate(3.0)[0] == pytest.approx(2.75)


@pytest.fixture(autouse=True)
def default_level(monkeypatch: pytest.MonkeyPatch) -> None:
    """Match at the shipped level unless a test sets its own."""
    monkeypatch.setattr(config, "GESTURES_LEVEL", "when_sure")


# "No gesture" leads with about 0.67 and welcoming2 follows with about 0.25.
_LEANING_NEUTRAL = "hello hello weather weather weather " + " ".join(["um"] * 20)


@pytest.mark.parametrize(
    "level, expected",
    [("every_sentence", "welcoming2"), ("when_unsure", "welcoming2"), ("when_sure", None), ("when_necessary", None)],
)
def test_livelier_levels_play_the_best_gesture_even_when_none_leads(
    recorded_move_names: list[str], monkeypatch: pytest.MonkeyPatch, level: str, expected: str | None
) -> None:
    """Each level is how sure the model must be of the gesture, so a livelier level plays more gestures."""
    monkeypatch.setattr(config, "GESTURES_LEVEL", level)

    gesture = GestureLibrary().match(_LEANING_NEUTRAL, "say")

    assert (gesture and gesture.emotion_name) == expected


def test_calm_moves_alternate_and_skip_missing_ones(recorded_move_names: list[str]) -> None:
    """The filler for plain sentences alternates a nod and a thinking look, from whatever the library has."""
    recorded_move_names.extend(["understanding2", "thoughtful2"])
    gestures = GestureLibrary()
    assert [gestures.calm_move().emotion_name for _ in range(3)] == ["understanding2", "thoughtful2", "understanding2"]

    recorded_move_names.remove("thoughtful2")
    gestures = GestureLibrary()
    assert [gestures.calm_move().emotion_name for _ in range(2)] == ["understanding2", "understanding2"]

    recorded_move_names.remove("understanding2")
    assert GestureLibrary().calm_move() is None


@pytest.mark.parametrize("level", ["when_unsure", "when_sure"])
def test_gestures_whose_move_is_unavailable_are_skipped(
    recorded_move_names: list[str], caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch, level: str
) -> None:
    """A move missing from the emotions library is reported and never returned, nor swapped for a worse one."""
    monkeypatch.setattr(config, "GESTURES_LEVEL", level)
    recorded_move_names.remove("success1")
    caplog.set_level(logging.WARNING, logger=gestures_mod.__name__)

    gestures = GestureLibrary()

    assert gestures.match("Mission accomplished.", "say") is None
    assert "success1" in caplog.text


def test_play_emotion_and_gestures_share_one_emotions_library(monkeypatch: pytest.MonkeyPatch) -> None:
    """The emotions dataset is loaded once, however many callers and threads ask for it."""
    loads: list[str] = []
    monkeypatch.setattr(dance_emotion_moves_mod, "_emotions_library", None)
    monkeypatch.setattr(dance_emotion_moves_mod, "RecordedMoves", lambda dataset: loads.append(dataset) or object())
    monkeypatch.setattr(dance_emotion_moves_mod, "snapshot_download", lambda *_args, **_kwargs: "cached")

    with ThreadPoolExecutor(max_workers=4) as pool:
        libraries = list(pool.map(lambda _: dance_emotion_moves_mod.emotions_library(), range(8)))

    assert loads == ["pollen-robotics/reachy-mini-emotions-library"]
    assert all(library is libraries[0] for library in libraries)


@pytest.mark.parametrize("cached", [True, False])
def test_the_emotions_dataset_is_downloaded_without_a_token(monkeypatch: pytest.MonkeyPatch, cached: bool) -> None:
    """It is public, and a stored token that has expired makes the Hub refuse every download."""
    downloads: list[dict[str, Any]] = []

    def download(_dataset: str, **kwargs: Any) -> str:
        if kwargs.get("local_files_only") and not cached:
            raise LocalEntryNotFoundError("not cached")
        downloads.append(kwargs)
        return "cached"

    monkeypatch.setattr(dance_emotion_moves_mod, "_emotions_library", None)
    monkeypatch.setattr(dance_emotion_moves_mod, "snapshot_download", download)
    monkeypatch.setattr(dance_emotion_moves_mod, "RecordedMoves", lambda _dataset: "library")

    assert dance_emotion_moves_mod.emotions_library() == "library"

    network = [kwargs for kwargs in downloads if not kwargs.get("local_files_only")]
    assert network == ([] if cached else [{"repo_type": "dataset", "token": False}])
