"""Tests for the optional local acoustic wake-word detector."""

import json
import logging
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

import reachy_mini_conversation_app.acoustic_wake_word as acoustic_wake_word
from reachy_mini_conversation_app.wake_clips import EVENTS_FILE, WakeClipRecorder


SAMPLE_RATE = 16_000
FRAME_SAMPLES = 1_280


def _pcm16(samples: NDArray[np.int16]) -> bytes:
    """Encode deterministic little-endian mono PCM16 samples."""
    return samples.astype("<i2", copy=False).tobytes()


class FakeWakeModel:
    """Record model frames and return deterministic scores."""

    def __init__(self, *, default_score: float = 0.0, scores: list[float] | None = None) -> None:
        """Initialize a score script."""
        self.default_score = default_score
        self._scores = list(scores or [])
        self.frames: list[NDArray[np.int16]] = []
        self.reset_count = 0

    def predict(self, audio: NDArray[np.int16]) -> dict[str, float]:
        """Record one frame and return its scripted score."""
        self.frames.append(audio.copy())
        score = self._scores.pop(0) if self._scores else self.default_score
        return {"reachy": score}

    def reset(self) -> None:
        """Record an upstream stream reset."""
        self.reset_count += 1


def test_buffers_partial_frame_and_passes_exact_pcm_values_to_model() -> None:
    """Two 40 ms inputs become one model frame without changing sample values."""
    model = FakeWakeModel(default_score=0.75)
    detector = acoustic_wake_word.OpenWakeWordDetector(model)
    samples = np.arange(FRAME_SAMPLES, dtype=np.int16)

    assert detector.process_audio(_pcm16(samples[:640]), SAMPLE_RATE, observed_at=12.5) is None
    assert model.frames == []

    detection = detector.process_audio(_pcm16(samples[640:]), SAMPLE_RATE, observed_at=12.5)

    assert detection is not None
    assert detection.wake_word == "Reachy"
    assert detection.remaining_text == ""
    assert detection.source == "acoustic"
    assert detection.detected_at == 12.5
    np.testing.assert_array_equal(model.frames, [samples])


@pytest.mark.parametrize(
    ("score", "detected"),
    [(0.499999, False), (0.5, True)],
)
def test_frozen_score_threshold_is_inclusive(score: float, detected: bool) -> None:
    """Only scores at least 0.5 activate the frozen detector."""
    model = FakeWakeModel(default_score=score)
    detector = acoustic_wake_word.OpenWakeWordDetector(model)
    frame = _pcm16(np.zeros(FRAME_SAMPLES, dtype=np.int16))

    assert (detector.process_audio(frame, SAMPLE_RATE, observed_at=1.0) is not None) is detected


def test_three_second_cooldown_suppresses_early_frames_then_allows_next_event() -> None:
    """Repeated positive frames inside three seconds are suppressed."""
    model = FakeWakeModel(default_score=0.5)
    detector = acoustic_wake_word.OpenWakeWordDetector(model)
    frame = _pcm16(np.zeros(FRAME_SAMPLES, dtype=np.int16))

    assert detector.process_audio(frame, SAMPLE_RATE) is not None
    suppressed = [detector.process_audio(frame, SAMPLE_RATE) for _ in range(37)]
    next_detection = detector.process_audio(frame, SAMPLE_RATE)

    assert all(result is None for result in suppressed)
    assert next_detection is not None
    metrics = detector.metrics_snapshot()
    assert metrics.detection_count == 2
    assert metrics.cooldown_suppressed_count == 37


def test_reset_discards_partial_frame_and_resets_upstream_model() -> None:
    """Audio captured before reset cannot combine with audio from the next generation."""
    model = FakeWakeModel(default_score=0.75)
    detector = acoustic_wake_word.OpenWakeWordDetector(model)
    before_reset = np.full(640, 111, dtype=np.int16)
    after_reset = np.full(640, 222, dtype=np.int16)

    assert detector.process_audio(_pcm16(before_reset), SAMPLE_RATE) is None
    detector.reset()

    assert model.reset_count == 1
    assert detector.process_audio(_pcm16(after_reset), SAMPLE_RATE) is None
    detection = detector.process_audio(_pcm16(after_reset), SAMPLE_RATE)

    assert detection is not None
    np.testing.assert_array_equal(model.frames, [np.concatenate((after_reset, after_reset))])


@pytest.mark.parametrize("sample_rate", [0, -1])
def test_rejects_non_positive_sample_rates(sample_rate: int) -> None:
    """A device rate must be positive before audio enters detector state."""
    model = FakeWakeModel(default_score=1.0)
    detector = acoustic_wake_word.OpenWakeWordDetector(model)

    with pytest.raises(ValueError, match="positive sample rate"):
        detector.process_audio(b"\x00\x00", sample_rate)

    assert model.frames == []


def test_rejects_odd_length_pcm16() -> None:
    """A partial PCM16 sample cannot be sent to the model."""
    model = FakeWakeModel(default_score=1.0)
    detector = acoustic_wake_word.OpenWakeWordDetector(model)

    with pytest.raises(ValueError, match="PCM16"):
        detector.process_audio(b"\x00", SAMPLE_RATE)

    assert model.frames == []


def test_rejects_audio_longer_than_five_seconds() -> None:
    """A caller cannot enqueue an unbounded audio payload in one call."""
    model = FakeWakeModel(default_score=1.0)
    detector = acoustic_wake_word.OpenWakeWordDetector(model)

    with pytest.raises(ValueError, match="at most five seconds"):
        detector.process_audio(bytes(SAMPLE_RATE * 10 + 2), SAMPLE_RATE)

    assert model.frames == []


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.01, 1.01])
def test_rejects_non_finite_or_out_of_range_model_scores(score: float) -> None:
    """Invalid model output cannot become an acoustic activation."""
    model = FakeWakeModel(default_score=score)
    detector = acoustic_wake_word.OpenWakeWordDetector(model)
    frame = _pcm16(np.zeros(FRAME_SAMPLES, dtype=np.int16))

    with pytest.raises(ValueError, match="Invalid wake-word model score"):
        detector.process_audio(frame, SAMPLE_RATE)

    assert detector.metrics_snapshot().detection_count == 0


def test_resamples_eight_kilohertz_pcm_to_one_six_kilohertz_model_frame() -> None:
    """An 80 ms 8 kHz frame reaches the model as 1,280 16 kHz samples."""
    model = FakeWakeModel(default_score=0.75)
    detector = acoustic_wake_word.OpenWakeWordDetector(model)
    source = np.arange(640, dtype=np.int16)

    detection = detector.process_audio(_pcm16(source), 8_000)

    assert detection is not None
    assert len(model.frames) == 1
    np.testing.assert_array_equal(model.frames[0], np.repeat(source, 2))


def test_48khz_chunking_keeps_model_frames_identical_and_flushes_pending_audio() -> None:
    """Whole, 1,024-sample, and single-sample inputs produce the same 80 ms frames."""
    source = ((np.arange(48_000, dtype=np.int32) % 30_000) - 15_000).astype(np.int16)
    padding = np.zeros(1_920, dtype=np.int16)
    frames_by_chunk_size: dict[int, list[NDArray[np.int16]]] = {}

    for chunk_size in (len(source), 1_024, 1):
        model = FakeWakeModel()
        detector = acoustic_wake_word.OpenWakeWordDetector(model)
        for start in range(0, len(source), chunk_size):
            detector.process_audio(_pcm16(source[start : start + chunk_size]), 48_000)

        assert len(model.frames) == 12
        detector.process_audio(_pcm16(padding), 48_000)

        assert len(model.frames) == 13
        assert all(frame.shape == (FRAME_SAMPLES,) for frame in model.frames)
        frames_by_chunk_size[chunk_size] = model.frames

    baseline_frames = frames_by_chunk_size[len(source)]
    for frames in frames_by_chunk_size.values():
        np.testing.assert_array_equal(np.stack(frames), np.stack(baseline_frames))


def test_processing_continues_after_first_detection_without_dropping_caller_audio() -> None:
    """Frames after a hit in one caller chunk still reach the model and later calls."""
    model = FakeWakeModel(default_score=0.0, scores=[0.75])
    detector = acoustic_wake_word.OpenWakeWordDetector(model)
    first_frame = np.full(FRAME_SAMPLES, -1_000, dtype=np.int16)
    second_frame = np.full(FRAME_SAMPLES, 2_000, dtype=np.int16)
    third_frame = np.full(FRAME_SAMPLES, 3_000, dtype=np.int16)

    detection = detector.process_audio(_pcm16(np.concatenate((first_frame, second_frame))), SAMPLE_RATE)
    assert detection is not None
    assert detector.process_audio(_pcm16(third_frame), SAMPLE_RATE) is None

    np.testing.assert_array_equal(np.stack(model.frames), np.stack((first_frame, second_frame, third_frame)))


def test_missing_asset_fails_before_optional_model_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing local weights cannot trigger an optional dependency import."""
    import_calls: list[str] = []

    def record_import(module_name: str) -> object:
        """Record unexpected optional imports."""
        import_calls.append(module_name)
        return object()

    monkeypatch.setattr(acoustic_wake_word.importlib, "import_module", record_import)

    with pytest.raises(ValueError, match="reachy-official33.onnx"):
        acoustic_wake_word.OpenWakeWordDetector.from_directory(tmp_path)

    assert import_calls == []


def test_mismatched_asset_fails_before_optional_model_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Hash mismatches cannot trigger optional model construction."""
    for name in acoustic_wake_word.OFFICIAL33_ASSETS:
        (tmp_path / name).write_bytes(b"fixture asset")
    import_calls: list[str] = []

    def record_import(module_name: str) -> object:
        """Record unexpected optional imports."""
        import_calls.append(module_name)
        return object()

    monkeypatch.setattr(acoustic_wake_word.importlib, "import_module", record_import)

    with pytest.raises(ValueError, match="official33 asset"):
        acoustic_wake_word.OpenWakeWordDetector.from_directory(tmp_path)

    assert import_calls == []


def test_loads_verified_assets_with_frozen_model_kwargs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verified assets construct the optional model with the pinned settings."""
    asset_payloads = {name.encode(): name for name in acoustic_wake_word.OFFICIAL33_ASSETS}
    for name in acoustic_wake_word.OFFICIAL33_ASSETS:
        (tmp_path / name).write_bytes(name.encode())

    class FakeDigest:
        """Return the expected digest for one fixture asset."""

        def __init__(self, asset_name: str) -> None:
            self.asset_name = asset_name

        def hexdigest(self) -> str:
            """Return the digest configured by the test fixture."""
            return acoustic_wake_word.OFFICIAL33_ASSETS[self.asset_name]

    def fake_sha256(payload: bytes) -> FakeDigest:
        """Map each fixture payload to its expected frozen asset digest."""
        return FakeDigest(asset_payloads[payload])

    model = FakeWakeModel(default_score=0.75)
    model_kwargs: list[dict[str, object]] = []

    def construct_model(**kwargs: object) -> FakeWakeModel:
        """Capture model construction arguments."""
        model_kwargs.append(kwargs)
        return model

    imported_modules: list[str] = []

    def fake_import(module_name: str) -> SimpleNamespace:
        """Provide the optional model module without importing it."""
        imported_modules.append(module_name)
        return SimpleNamespace(Model=construct_model)

    monkeypatch.setattr(acoustic_wake_word.hashlib, "sha256", fake_sha256)
    monkeypatch.setattr(acoustic_wake_word.importlib, "import_module", fake_import)

    detector = acoustic_wake_word.OpenWakeWordDetector.from_directory(tmp_path)

    assert imported_modules == ["openwakeword.model"]
    assert model_kwargs == [
        {
            "wakeword_models": [str(tmp_path / "reachy-official33.onnx")],
            "inference_framework": "onnx",
            "melspec_model_path": str(tmp_path / "melspectrogram.onnx"),
            "embedding_model_path": str(tmp_path / "embedding_model.onnx"),
            "ncpu": 1,
        }
    ]
    assert detector.process_audio(_pcm16(np.zeros(FRAME_SAMPLES, dtype=np.int16)), SAMPLE_RATE) is not None


@pytest.mark.parametrize(("score", "detected"), [(0.69, False), (0.7, True)])
def test_configured_threshold_replaces_the_default(score: float, detected: bool) -> None:
    """A calibrated threshold is applied inclusively instead of the frozen 0.5."""
    detector = acoustic_wake_word.OpenWakeWordDetector(FakeWakeModel(default_score=score), threshold=0.7)
    frame = _pcm16(np.zeros(FRAME_SAMPLES, dtype=np.int16))

    assert (detector.process_audio(frame, SAMPLE_RATE, observed_at=1.0) is not None) is detected


@pytest.mark.parametrize("threshold", [0.0, -0.1, 1.5, float("nan")])
def test_rejects_invalid_thresholds(threshold: float) -> None:
    """Thresholds outside (0, 1] are rejected before any inference."""
    with pytest.raises(ValueError):
        acoustic_wake_word.OpenWakeWordDetector(FakeWakeModel(), threshold=threshold)


def test_logs_detection_scores_and_near_miss_peaks(caplog: pytest.LogCaptureFixture) -> None:
    """Each score event logs its peak once: as a detection, or as a near miss when it stays under threshold."""
    scores = [0.1, 0.3, 0.45, 0.25, 0.05, 0.4, 0.8, 0.6, 0.1, 0.1]
    detector = acoustic_wake_word.OpenWakeWordDetector(FakeWakeModel(scores=scores))
    frame = _pcm16(np.zeros(FRAME_SAMPLES, dtype=np.int16))

    with caplog.at_level(logging.INFO, logger=acoustic_wake_word.__name__):
        for _ in scores:
            detector.process_audio(frame, SAMPLE_RATE, observed_at=1.0)

    messages = [record.getMessage() for record in caplog.records]
    assert messages == [
        "Acoustic wake near miss peak=0.45 threshold=0.50",
        "Acoustic wake detected score=0.80 threshold=0.50",
    ]


def test_event_observer_gets_each_near_miss_when_it_ends_and_detections_return() -> None:
    """The observer sees each near miss's peak once it falls back; a wake comes back as the detection."""
    scores = [0.1, 0.3, 0.45, 0.25, 0.05, 0.4, 0.8, 0.6]
    events: list[acoustic_wake_word.WakeScoreEvent] = []
    detector = acoustic_wake_word.OpenWakeWordDetector(FakeWakeModel(scores=scores), event_observer=events.append)
    frame = _pcm16(np.zeros(FRAME_SAMPLES, dtype=np.int16))

    detections = [detector.process_audio(frame, SAMPLE_RATE, observed_at=1.0) for _ in scores]

    assert [(event.kind, event.score, event.head) for event in events] == [("near_miss", 0.45, "reachy")]
    assert events[0].scores == {"reachy": 0.45}
    [detection] = [found for found in detections if found is not None]
    assert (detection.score, detection.head, detection.head_scores) == (0.8, "reachy", (("reachy", 0.8),))


class Float32WakeModel(FakeWakeModel):
    """Return numpy float32 scores, as openWakeWord does."""

    def predict(self, audio: NDArray[np.int16]) -> dict[str, float]:
        """Return the scripted score as float32."""
        return {name: np.float32(raw) for name, raw in super().predict(audio).items()}  # type: ignore[misc]


def test_float32_scores_reach_the_wake_records_as_plain_numbers(tmp_path: Path) -> None:
    """A near miss and a wake from the real model's float32 scores are written to the events log."""
    clips = WakeClipRecorder(tmp_path, keep_days=14)
    detector = acoustic_wake_word.OpenWakeWordDetector(
        Float32WakeModel(scores=[0.45, 0.05, 0.8]), event_observer=clips.save_score_event
    )
    frame = _pcm16(np.zeros(FRAME_SAMPLES, dtype=np.int16))

    detections = [detector.process_audio(frame, SAMPLE_RATE, observed_at=1.0) for _ in range(3)]
    [detection] = [found for found in detections if found is not None]
    clips.record("wake", score=round(detection.score or 0.0, 4), scores=dict(detection.head_scores))

    [events_file] = tmp_path.glob(f"*/{EVENTS_FILE}")
    events = [json.loads(line) for line in events_file.read_text().splitlines()]
    assert [(event["kind"], event["score"]) for event in events] == [("near_miss", 0.45), ("wake", 0.8)]
    assert type(detection.score) is float


def test_rearming_does_not_repeat_the_same_sustained_wake() -> None:
    """A single sustained sound should cause just one name check."""
    detector = acoustic_wake_word.OpenWakeWordDetector(FakeWakeModel(scores=[0.6, 0.6, 0.6, 0.1, 0.8]))
    frame = bytes(FRAME_SAMPLES * 2)
    assert detector.process_audio(frame, SAMPLE_RATE) is not None
    detector.rearm()
    assert detector.process_audio(frame * 3, SAMPLE_RATE) is None
    assert detector.process_audio(frame, SAMPLE_RATE) is not None


def test_rearming_lets_a_repeated_call_wake_inside_the_cooldown() -> None:
    """After a rejected wake the next fire counts at once, without waiting out the 3 s or a fresh stream."""
    detector = acoustic_wake_word.OpenWakeWordDetector(FakeWakeModel(scores=[0.9, 0.1, 0.9, 0.1, 0.9]))
    frame = _pcm16(np.zeros(FRAME_SAMPLES, dtype=np.int16))

    assert detector.process_audio(frame, SAMPLE_RATE, observed_at=1.0) is not None
    detector.process_audio(frame, SAMPLE_RATE, observed_at=1.1)
    assert detector.process_audio(frame, SAMPLE_RATE, observed_at=1.2) is None  # still cooling down
    detector.process_audio(frame, SAMPLE_RATE, observed_at=1.3)
    detector.rearm()
    assert detector.process_audio(frame, SAMPLE_RATE, observed_at=1.4) is not None


def test_frames_of_features_reach_the_observer_every_80_ms() -> None:
    """Each scored chunk hands the model's newest input features to the feature log."""
    frames: list[NDArray[np.float32]] = []
    newest = np.arange(96, dtype=np.float32)
    detector = acoustic_wake_word.OpenWakeWordDetector(
        FakeWakeModel(), frame_source=lambda: newest, frame_observer=frames.append
    )

    detector.process_audio(_pcm16(np.zeros(FRAME_SAMPLES * 3, dtype=np.int16)), SAMPLE_RATE)

    assert len(frames) == 3 and frames[0] is newest


class TwoHeadWakeModel:
    """Two heads on one feature stream, as openWakeWord returns them."""

    def __init__(self, scores: list[tuple[float, float]]) -> None:
        """Script one (main, extra) score pair per frame."""
        self._scores = list(scores)

    def predict(self, audio: NDArray[np.int16]) -> dict[str, float]:
        """Return both heads' scores for one frame."""
        main, extra = self._scores.pop(0) if self._scores else (0.0, 0.0)
        return {"reachy-official33": main, "reachy-richi": extra}

    def reset(self) -> None:
        """Nothing to clear."""


@pytest.mark.parametrize(
    ("scores", "detected", "head"),
    [
        ((0.0, 0.79), False, None),  # the extra head under its own threshold
        ((0.0, 0.8), True, "reachy-richi"),  # at its threshold it counts as the main threshold
        ((0.35, 0.0), True, "reachy-official33"),
    ],
)
def test_an_extra_head_wakes_at_its_own_threshold(
    scores: tuple[float, float], detected: bool, head: str | None, caplog: pytest.LogCaptureFixture
) -> None:
    """The strongest head, on the main head's scale, decides; the log names it."""
    detector = acoustic_wake_word.OpenWakeWordDetector(
        TwoHeadWakeModel([scores]), threshold=0.3, head_scales={"reachy-richi": 0.3 / 0.8}
    )
    with caplog.at_level(logging.INFO, logger=acoustic_wake_word.__name__):
        detection = detector.process_audio(_pcm16(np.zeros(FRAME_SAMPLES, dtype=np.int16)), SAMPLE_RATE)
    assert (detection is not None) is detected
    if head is not None:
        assert f"head={head}" in caplog.text


def test_muted_extra_heads_do_not_wake_but_the_main_head_still_does() -> None:
    """With the TV on only the main head counts; unmuted, the extra head wakes again."""
    muted = True
    detector = acoustic_wake_word.OpenWakeWordDetector(
        TwoHeadWakeModel([(0.0, 0.9), (0.35, 0.0)]), threshold=0.3, head_scales={"reachy-richi": 0.3 / 0.8}
    )
    detector.set_extra_heads_muted(lambda: muted)
    frame = _pcm16(np.zeros(FRAME_SAMPLES, dtype=np.int16))

    assert detector.process_audio(frame, SAMPLE_RATE, observed_at=1.0) is None
    assert detector.process_audio(frame, SAMPLE_RATE, observed_at=2.0) is not None

    muted = False
    detector = acoustic_wake_word.OpenWakeWordDetector(
        TwoHeadWakeModel([(0.0, 0.9)]), threshold=0.3, head_scales={"reachy-richi": 0.3 / 0.8}
    )
    detector.set_extra_heads_muted(lambda: muted)
    assert detector.process_audio(frame, SAMPLE_RATE, observed_at=1.0) is not None


def test_a_second_output_without_a_configured_head_is_rejected() -> None:
    """One head unless an extra one was configured."""
    detector = acoustic_wake_word.OpenWakeWordDetector(TwoHeadWakeModel([(0.1, 0.1)]))
    with pytest.raises(ValueError, match="one wake-word score per head"):
        detector.process_audio(_pcm16(np.zeros(FRAME_SAMPLES, dtype=np.int16)), SAMPLE_RATE)


def test_a_shadow_head_reports_its_fires_but_never_wakes() -> None:
    """A shadow head over its own threshold is logged once per cooldown; only the waking heads wake."""
    events: list[acoustic_wake_word.WakeScoreEvent] = []
    detector = acoustic_wake_word.OpenWakeWordDetector(
        TwoHeadWakeModel([(0.0, 0.95), (0.0, 0.97), (0.0, 0.1)]),
        threshold=0.3,
        shadow_heads={"reachy-richi": 0.9},
        event_observer=events.append,
    )
    frame = _pcm16(np.zeros(FRAME_SAMPLES, dtype=np.int16))

    assert [detector.process_audio(frame, SAMPLE_RATE, observed_at=1.0) for _ in range(3)] == [None, None, None]
    assert [(event.kind, event.score, event.head) for event in events] == [("shadow", 0.95, "reachy-richi")]
    assert events[0].scores == {"reachy-official33": 0.0, "reachy-richi": 0.95}


class ThreeHeadWakeModel:
    """The main, live and shadow heads on one frame each."""

    def __init__(self, scores: tuple[float, float, float]) -> None:
        """Script one score per head."""
        self._scores = scores

    def predict(self, audio: NDArray[np.int16]) -> dict[str, float]:
        """Return the scripted scores."""
        return dict(zip(("reachy-official33", "live", "shadow"), self._scores, strict=True))

    def reset(self) -> None:
        """Nothing to clear."""


@pytest.mark.parametrize(
    ("live", "shadow", "muted", "wakes", "agreement"),
    [
        (0.8996, 0.88, False, True, "weak"),  # the call of 2027-01-01, just under the live head's 0.9
        (0.5, 0.85, False, True, "weak"),
        (0.49, 0.95, False, False, ""),  # the shadow head alone still never wakes
        (0.8996, 0.84, False, False, ""),
        (0.92, 0.87, False, True, "sure"),
        (0.92, 0.5, False, True, ""),
        (0.92, 0.87, True, False, ""),  # the TV is on
    ],
)
def test_the_live_and_shadow_heads_wake_him_together(
    live: float, shadow: float, muted: bool, wakes: bool, agreement: str
) -> None:
    """A shadow head over its threshold carries a live head that is nearly there; both over theirs is "sure"."""
    detector = acoustic_wake_word.OpenWakeWordDetector(
        ThreeHeadWakeModel((0.0, live, shadow)),
        threshold=0.3,
        head_scales={"live": 0.3 / 0.9},
        shadow_heads={"shadow": 0.85},
    )
    detector.set_extra_heads_muted(lambda: muted)
    detection = detector.process_audio(_pcm16(np.zeros(FRAME_SAMPLES, dtype=np.int16)), SAMPLE_RATE, observed_at=1.0)
    assert (detection is not None) is wakes
    if detection is not None:
        assert detection.head == "live"
        assert detection.agreement == agreement
        assert detection.score is not None and detection.score < 0.8, "never sure enough to skip the name check"


def test_a_missing_extra_head_fails_before_loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A configured extra head that is not there stops startup with a clear error, before any import."""
    for name in acoustic_wake_word.OFFICIAL33_ASSETS:
        (tmp_path / name).write_bytes(b"x")
    monkeypatch.setattr(acoustic_wake_word, "OFFICIAL33_ASSETS", {"reachy-official33.onnx": "same"})
    monkeypatch.setattr(
        acoustic_wake_word.hashlib, "sha256", lambda payload: SimpleNamespace(hexdigest=lambda: "same")
    )
    imported: list[str] = []
    monkeypatch.setattr(acoustic_wake_word.importlib, "import_module", lambda name: imported.append(name))

    with pytest.raises(ValueError, match="Missing extra wake head"):
        acoustic_wake_word.OpenWakeWordDetector.from_directory(tmp_path, extra_head=tmp_path / "reachy-richi.onnx")
    assert imported == []


def test_a_shadow_head_loads_after_the_extra_head_and_a_reused_head_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shadow head is one more model on the stream; the same file cannot be both live and shadow."""
    for name in acoustic_wake_word.OFFICIAL33_ASSETS:
        (tmp_path / name).write_bytes(b"x")
    for name in ("live.onnx", "shadow.onnx"):
        (tmp_path / name).write_bytes(b"head")
    monkeypatch.setattr(acoustic_wake_word, "OFFICIAL33_ASSETS", {"reachy-official33.onnx": "same"})
    monkeypatch.setattr(
        acoustic_wake_word.hashlib, "sha256", lambda payload: SimpleNamespace(hexdigest=lambda: "same")
    )
    loaded: list[object] = []

    def construct_model(**kwargs: object) -> TwoHeadWakeModel:
        loaded.append(kwargs["wakeword_models"])
        return TwoHeadWakeModel([])

    monkeypatch.setattr(
        acoustic_wake_word.importlib, "import_module", lambda name: SimpleNamespace(Model=construct_model)
    )

    acoustic_wake_word.OpenWakeWordDetector.from_directory(
        tmp_path, extra_head=tmp_path / "live.onnx", shadow_head=tmp_path / "shadow.onnx"
    )
    assert loaded == [[str(tmp_path / name) for name in ("reachy-official33.onnx", "live.onnx", "shadow.onnx")]]

    with pytest.raises(ValueError, match="already loaded"):
        acoustic_wake_word.OpenWakeWordDetector.from_directory(
            tmp_path, extra_head=tmp_path / "live.onnx", shadow_head=tmp_path / "live.onnx"
        )
