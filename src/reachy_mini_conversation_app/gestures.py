import json
import time
import logging
import itertools
import threading
import contextlib
from typing import Literal
from pathlib import Path

import numpy as np
import filelock
import onnxruntime as ort
from numpy.typing import NDArray
from platformdirs import user_cache_dir
from sentencepiece import SentencePieceProcessor
from huggingface_hub import hf_hub_download, try_to_load_from_cache

from reachy_mini_conversation_app.config import config
from reachy_mini_conversation_app.dance_emotion_moves import EmotionQueueMove, emotions_library


logger = logging.getLogger(__name__)
# MiniLM fine-tuned to pick a gesture, with one output layer for what the robot says and one for what it hears.
_MODEL_REPO = "HuggingFaceM4/reachy-gestures"
_MODEL_REVISION = "027bfbeb49656ecb623f89d329c32c190e712c68"
# The same model optimized ahead of time, its weights in a file ONNX Runtime memory-maps: its session is created in
# about 0.4 s on the robot instead of 1.3 s, with the same outputs. The rest stays on the revision robots have cached.
_OPTIMIZED_MODEL_REVISION = "2fc53edfd5a7be4fa2c11d13d1a79ac3e20a6109"
_OPTIMIZED_MODEL_FILES = ("model_qint8_extended.onnx", "model_qint8_extended.onnx.data")
_ORIGINAL_MODEL_FILE = "model_qint8.onnx"
# Left in the optimized model's folder when startup removed files it could not load, so they are downloaded once more,
# not at every start.
_LOAD_FAILED_MARKER = ".load-failed"
# The fine-tuned model keeps the base model's tokenizer, published there as a SentencePiece file.
_TOKENIZER_REPO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_TOKENIZER_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
# These repos are public: downloads send no token, since one that has expired makes the Hub refuse them.
_MAX_TOKENS = 64  # the length the model was trained on
_EMBEDDING_SCALE = 10.0  # the output layers read the normalized sentence embedding at this scale
_MAX_GESTURE_SECONDS = 3.0
# How sure the model must be of a gesture at each level, chosen on the public test sets. "when_sure" scored best on
# held-out sentences. Below 0.05 the model's pick is close to random: forced onto neutral sentences it picks a
# negative gesture such as fear for about 30% of them. So "every_sentence" trusts the model no further than
# "when_unsure" and fills the rest of the robot's sentences with calm moves instead.
LEVEL_THRESHOLDS = {"when_necessary": 0.8, "when_sure": 0.4, "when_unsure": 0.05, "every_sentence": 0.05}
_CALM_MOVES = ("understanding2", "thoughtful2")  # a nod, and looking up as if thinking
_SLOWDOWN_SECONDS = 0.5

GestureKind = Literal["say", "react"]
_session: ort.InferenceSession | None = None
_session_lock = threading.Lock()
_fetch_thread: threading.Thread | None = None


class GestureMove(EmotionQueueMove):
    """A recorded emotion cut to gesture length, slowing to a stop instead of freezing mid-motion."""

    @property
    def duration(self) -> float:
        """Length of the gesture in seconds."""
        return min(super().duration, _MAX_GESTURE_SECONDS)

    def evaluate(self, t: float) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None, float | None]:
        """Evaluate the gesture at time t."""
        slowdown_starts_at = self.duration - _SLOWDOWN_SECONDS
        if self.duration < super().duration and t > slowdown_starts_at:
            progress = min(1.0, (t - slowdown_starts_at) / _SLOWDOWN_SECONDS)
            t = slowdown_starts_at + _SLOWDOWN_SECONDS * (progress - progress**2 / 2)
        return super().evaluate(t)


def _session_options() -> ort.SessionOptions:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return options


def _optimized_model_dir() -> Path:
    # Plain files in one folder: ONNX Runtime refuses weights that resolve outside the model's folder, which the
    # Hugging Face cache's symlinks do. One folder per revision: offline, a download into a folder holding another
    # revision's file returns that file instead of failing.
    return Path(user_cache_dir("reachy_mini_conversation_app")) / "gesture-model" / _OPTIMIZED_MODEL_REVISION


def _optimized_model_on_disk() -> Path | None:
    """Return the optimized model if both of its files are on disk, without waiting for any download in progress.

    A download writes to a temporary file and moves it in place when complete, so a file here is a finished one.
    """
    model_dir = _optimized_model_dir()
    if all((model_dir / filename).is_file() for filename in _OPTIMIZED_MODEL_FILES):
        return model_dir / _OPTIMIZED_MODEL_FILES[0]
    return None


def _remove_abandoned_downloads() -> None:
    """Remove the partial files of optimized model downloads that a stopped app left behind.

    A download the app stops during, in the background or on a first start, ends before Hugging Face Hub can remove
    its partial file. Such files are never resumed, and each can take up to 96 MB: on a robot short of storage, they
    can make the next download fail. They are removed only while holding the locks Hugging Face Hub downloads under,
    so a download running in another app is left alone.
    """
    download_dir = _optimized_model_dir() / ".cache" / "huggingface" / "download"
    if not any(download_dir.glob("*.incomplete")):
        return
    try:
        with contextlib.ExitStack() as locks:
            for filename in _OPTIMIZED_MODEL_FILES:
                locks.enter_context(filelock.FileLock(download_dir / f"{filename}.lock", timeout=0))
            for partial in download_dir.glob("*.incomplete"):
                partial.unlink(missing_ok=True)
    except filelock.Timeout:
        pass  # another app is downloading: its files are left for a later start
    except OSError as exc:
        logger.info("Partial gesture model downloads not removed; trying again at the next start: %s", exc)


def _download_optimized_model() -> Path:
    _remove_abandoned_downloads()
    model_dir = _optimized_model_dir()
    model, _weights = (
        hf_hub_download(_MODEL_REPO, filename, revision=_OPTIMIZED_MODEL_REVISION, local_dir=model_dir, token=False)
        for filename in _OPTIMIZED_MODEL_FILES
    )
    return Path(model)


def _optimized_session(model_path: Path) -> ort.InferenceSession:
    options = _session_options()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])


def _original_session(model_path: str) -> ort.InferenceSession:
    return ort.InferenceSession(model_path, sess_options=_session_options(), providers=["CPUExecutionProvider"])


def _session_from_disk() -> ort.InferenceSession | None:
    """Create the gesture model's session from a model already on disk, the optimized one if it is there.

    Only looks for finished files: it never downloads, and never waits for a download, in this process or another
    one. Returns None when neither model is on disk.
    """
    optimized = _optimized_model_on_disk()
    if optimized is not None:
        marker = optimized.parent / _LOAD_FAILED_MARKER
        try:
            session = _optimized_session(optimized)
        except Exception as exc:  # ONNX Runtime's errors share no narrower base class
            if marker.exists():
                # Downloaded again and still failing: this ONNX Runtime cannot load it. Kept, so it is not
                # downloaded at every start.
                logger.warning("Optimized gesture model failed to load again, using the original: %s", exc)
            else:
                logger.warning("Optimized gesture model failed to load, trying the original: %s", exc)
                # Most likely a download a power cut left damaged: removed, it is downloaded again after the
                # greeting. Nothing is removed unless the marker could be written first, and the marker only stays
                # once the files are gone: a file that could not be removed is tried again at the next start.
                try:
                    marker.touch()
                    try:
                        for filename in _OPTIMIZED_MODEL_FILES:
                            (optimized.parent / filename).unlink(missing_ok=True)
                    except OSError:
                        marker.unlink(missing_ok=True)
                        raise
                except OSError as removal_error:
                    logger.warning(
                        "Optimized gesture model could not be removed, trying again at the next start: %s",
                        removal_error,
                    )
        else:
            try:
                marker.unlink(missing_ok=True)
            except OSError as marker_error:
                logger.warning("Optimized gesture model's failed-load marker could not be removed: %s", marker_error)
            return session
    # An app updated from a version without the optimized model has the original cached: loading it keeps gestures
    # ready without waiting for a download. The optimized model then downloads in the background for the next start.
    original = try_to_load_from_cache(_MODEL_REPO, _ORIGINAL_MODEL_FILE, revision=_MODEL_REVISION)
    return _original_session(original) if isinstance(original, str) else None


def prepare_gesture_session() -> None:
    """Create the gesture model's session now if a model is already on disk.

    Creating it holds Python's interpreter lock for a moment on the robot, freezing every other Python thread, the
    microphone and the speaker included, so the app does it before the conversation starts. Startup never waits for a
    download: with neither model on disk, the session is created when the gestures load after the greeting.
    """
    global _session
    # Held by gesture_session() while it downloads, which can take minutes or stall: a conversation restarting
    # meanwhile must not wait for it.
    if not _session_lock.acquire(blocking=False):
        return
    try:
        if _session is None:
            _session = _session_from_disk()
            if _session is None:
                logger.info("Gesture model not on disk yet; it downloads and loads after the greeting")
    except Exception as exc:  # ONNX Runtime's errors share no narrower base class
        logger.warning("Gesture model failed to load at startup; it loads after the greeting: %s", exc)
    finally:
        _session_lock.release()


def gesture_session() -> ort.InferenceSession:
    """Return the gesture model's session, created once and shared by every conversation."""
    global _session
    with _session_lock:
        if _session is None:
            # Not created at startup, for example when gestures are turned on mid-conversation: a model already on
            # disk is used rather than waiting for a download, and the optimized one is fetched afterwards.
            try:
                _session = _session_from_disk()
            except Exception as exc:  # ONNX Runtime's errors share no narrower base class
                logger.warning("Gesture model on disk failed to load, downloading it: %s", exc)
        if _session is None:
            try:
                _session = _optimized_session(_download_optimized_model())
            except Exception as exc:  # ONNX Runtime's errors share no narrower base class
                # Offline before its first download, or an ONNX Runtime older than the one that optimized it.
                logger.warning("Optimized gesture model unavailable, loading the original: %s", exc)
                _session = _original_session(
                    hf_hub_download(_MODEL_REPO, _ORIGINAL_MODEL_FILE, revision=_MODEL_REVISION, token=False)
                )
        return _session


def fetch_optimized_model() -> None:
    """Download the optimized model for the next start, if it is not on disk yet. It creates no session.

    An app updated from a version without it loads the original at startup, then fetches this in the background.
    """
    if _optimized_model_on_disk() is not None:
        _remove_abandoned_downloads()  # those of earlier attempts, once one has completed
        return
    try:
        _download_optimized_model()
    except Exception as exc:  # network errors from several libraries
        logger.info("Optimized gesture model not downloaded; trying again at the next start: %s", exc)


def fetch_optimized_model_in_background() -> None:
    """Fetch the optimized model for the next start in a thread the app does not wait for when it stops.

    The download is optional and can take minutes or stall: stopping the app mid-download leaves it for the next start.
    """
    global _fetch_thread
    if _fetch_thread is None or not _fetch_thread.is_alive():
        _fetch_thread = threading.Thread(target=fetch_optimized_model, name="gesture-model-fetch", daemon=True)
        _fetch_thread.start()


class GestureLibrary:
    """Pick the recorded move that fits something the robot says or hears, using a small trained classifier."""

    def __init__(self) -> None:
        """Download or reuse the cached gesture model and moves."""
        started = time.perf_counter()
        self._session = gesture_session()
        self._tokenizer = SentencePieceProcessor(
            model_file=hf_hub_download(
                _TOKENIZER_REPO, "sentencepiece.bpe.model", revision=_TOKENIZER_REVISION, token=False
            )
        )
        with np.load(
            hf_hub_download(_MODEL_REPO, "gesture_heads.npz", revision=_MODEL_REVISION, token=False)
        ) as heads:
            self._heads: dict[GestureKind, tuple[NDArray[np.float32], NDArray[np.float32]]] = {
                kind: (heads[f"{kind}_weight"], heads[f"{kind}_bias"]) for kind in ("say", "react")
            }
        labels_path = Path(hf_hub_download(_MODEL_REPO, "gesture_labels.json", revision=_MODEL_REVISION, token=False))
        labels = json.loads(labels_path.read_text(encoding="utf-8"))
        self._recorded_moves = emotions_library()
        available_moves = set(self._recorded_moves.list_moves())
        # "none" and moves missing from the library map to None: the sentence gets no gesture.
        self._labels: dict[GestureKind, list[str | None]] = {}
        self._none_index: dict[GestureKind, int] = {}
        for kind in ("say", "react"):
            self._none_index[kind] = labels[kind].index("none")
            for move_name in labels[kind]:
                if move_name != "none" and move_name not in available_moves:
                    logger.warning("Gesture move %s is missing from the emotions library", move_name)
            self._labels[kind] = [name if name in available_moves else None for name in labels[kind]]
        self._calm_moves = itertools.cycle([name for name in _CALM_MOVES if name in available_moves] or [None])
        logger.info("Gesture model loaded in %.1f s", time.perf_counter() - started)

    def _embed(self, text: str) -> tuple[NDArray[np.float32], int]:
        # XLM-R ids are the SentencePiece ids shifted by one, between <s> (0) and </s> (2); 3 is unknown.
        # A long turn keeps its end: the robot reacts to how the person finished, the feeling they landed on.
        pieces = self._tokenizer.encode([text])[0][-(_MAX_TOKENS - 2) :]
        input_ids = np.array([[0, *(piece + 1 if piece else 3 for piece in pieces), 2]], dtype=np.int64)
        token_embeddings = self._session.run(
            None,
            {
                "input_ids": input_ids,
                "attention_mask": np.ones_like(input_ids),
                "token_type_ids": np.zeros_like(input_ids),
            },
        )[0][0]
        sentence_embedding = token_embeddings.mean(axis=0)
        normalized: NDArray[np.float32] = sentence_embedding / np.linalg.norm(sentence_embedding)
        return normalized, input_ids.shape[1]

    def match(self, text: str, kind: GestureKind) -> GestureMove | None:
        """Return the move for something the robot says or hears, or None when it calls for no gesture.

        The most likely gesture plays when the model gives it at least the threshold of ``config.GESTURES_LEVEL``,
        even if "no gesture" is likelier: that is how the livelier levels play more gestures.
        """
        if not text.strip():
            return None
        started = time.perf_counter()
        embedding, token_count = self._embed(text)
        weight, bias = self._heads[kind]
        logits = weight @ (embedding * _EMBEDDING_SCALE) + bias
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        gesture_probabilities = probabilities.copy()
        gesture_probabilities[self._none_index[kind]] = -1.0
        best = int(gesture_probabilities.argmax())
        threshold = LEVEL_THRESHOLDS.get(config.GESTURES_LEVEL, LEVEL_THRESHOLDS["when_sure"])
        move_name = self._labels[kind][best] if probabilities[best] >= threshold else None
        logger.debug(
            "Gesture model: %s for %s sentence (p=%.2f, p(none)=%.2f, %d tokens, %.0f ms): %s",
            move_name or "none",
            kind,
            probabilities[best],
            probabilities[self._none_index[kind]],
            token_count,
            (time.perf_counter() - started) * 1000,
            text,
        )
        if move_name is None:
            return None
        return GestureMove(move_name, self._recorded_moves)

    def calm_move(self) -> GestureMove | None:
        """Return a calm move for a sentence the model gives no gesture, alternating between a nod and a thinking look."""
        move_name = next(self._calm_moves)
        return None if move_name is None else GestureMove(move_name, self._recorded_moves)
