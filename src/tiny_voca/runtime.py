"""Small, stable interface for embedding tiny-voca in another program.

The training and command-line modules expose useful lower-level functions, but
callers should not have to know about phoneme tensors, checkpoint dictionaries,
or the model's sentence splitting rules. :class:`InferenceEngine` is the seam
for those callers. It loads one checkpoint once and turns text into a NumPy
waveform or a self-contained WAV byte string.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import struct
import sys
from typing import Any

import numpy as np
import torch

DEFAULT_PEAK = 0.99


def checkpoint_language(path: str | os.PathLike[str]) -> str:
    """Return the language recorded in a checkpoint's front-end identity.

    Old English checkpoints do not carry a language field, so the absence of
    that field means English. This function reads only metadata and is useful
    to launchers that need to select ``TINY_VOCA_LANG`` before importing the
    text front end.
    """
    state = torch.load(path, map_location="cpu", weights_only=True)
    identity = state.get("frontend", {})
    return "zh" if identity.get("language") in {"zh", "cmn", "mandarin"} else "en"


def _select_language(path: Path, frontend: str | None) -> str | None:
    """Select a front end before importing modules that freeze its inventory."""
    if frontend is not None:
        if frontend in {"pinyin", "zh", "zh-cn", "cmn", "mandarin"}:
            language, canonical = "zh", "pinyin"
        elif frontend in {"espeak", "own"}:
            language, canonical = "en", frontend
        else:
            raise ValueError("frontend must be pinyin, espeak, or own")
    else:
        language, canonical = checkpoint_language(path), None
    loaded = sys.modules.get("tiny_voca.text")
    if loaded is not None and getattr(loaded, "LANGUAGE", language) != language:
        raise RuntimeError("the text front end was already imported for another language; start a fresh process")
    if frontend is not None:
        os.environ["TINY_VOCA_LANG"] = language
    else:
        os.environ.setdefault("TINY_VOCA_LANG", language)
    return canonical


def _float_wav(samples: np.ndarray, sample_rate: int) -> bytes:
    """Encode mono float32 samples as an IEEE-float WAV without extra imports."""
    data = np.ascontiguousarray(samples, dtype="<f4").tobytes()
    channels, bits = 1, 32
    block_align = channels * bits // 8
    byte_rate = sample_rate * block_align
    # WAVE_FORMAT_IEEE_FLOAT (3) is understood by soundfile, ffmpeg, and the
    # browser. The 18-byte fmt chunk includes the zero-sized extension field.
    fmt = struct.pack("<HHIIHHH", 3, channels, sample_rate, byte_rate, block_align, bits, 0)
    return b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(data)) + b"WAVE" + \
        b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data


@dataclass(frozen=True)
class AudioResult:
    """The result of one text synthesis.

    ``audio`` is a contiguous, detached ``float32`` NumPy array. With the
    default peak limit its absolute value is at most ``0.99``, matching the
    existing infer CLI.
    ``phonemes`` contains one human-readable phoneme string per generated
    utterance, which is useful for logging and debugging but is not needed to
    play the result.
    """

    audio: np.ndarray
    sample_rate: int
    phonemes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        array = np.asarray(self.audio)
        if array.ndim != 1 or array.dtype != np.float32 or not array.flags.c_contiguous:
            raise ValueError("audio must be a contiguous one-dimensional float32 array")
        if not np.isfinite(array).all():
            raise ValueError("audio contains non-finite samples")
        if self.sample_rate < 1:
            raise ValueError("sample_rate must be positive")

    @property
    def duration(self) -> float:
        """Duration in seconds."""
        return len(self.audio) / self.sample_rate

    def wav_bytes(self) -> bytes:
        """Return the audio as a mono IEEE-float WAV byte string."""
        return _float_wav(self.audio, self.sample_rate)

    def write(self, path: str | os.PathLike[str]) -> Path:
        """Write a WAV file and return its path."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.wav_bytes())
        return target


class InferenceEngine:
    """Load one checkpoint and provide a small text-to-audio interface.

    Construction is intentionally the expensive operation. Reuse one engine
    for a process or daemon and call :meth:`speak` for each turn. Calls are
    independent utterances. The model does not carry linguistic conversation
    state, while a long text is split and joined by the same rules as the
    existing ``tiny-voca-speak`` command.
    """

    def __init__(self, checkpoint: str | os.PathLike[str], *, device: str = "cpu",
                 frontend: str | None = None, allow_frontend_mismatch: bool = False):
        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(path)
        frontend = _select_language(path, frontend)
        # Import only after the language environment is selected. Importing
        # tiny_voca.config freezes the symbol inventory for this process.
        from . import infer
        if frontend is not None:
            infer.set_frontend(frontend)
        self._infer = infer
        self.model = infer.load_model(path, device=device,
                                      check_frontend=not allow_frontend_mismatch)
        self.checkpoint = path
        self.device = device

    @property
    def voices(self) -> tuple[str, ...]:
        """Voice names accepted by :meth:`speak`."""
        return tuple(self.model.config.speakers)

    @property
    def sample_rate(self) -> int:
        """Output sample rate in Hertz."""
        return int(self.model.config.sample_rate)

    @property
    def max_tokens(self) -> int:
        """Maximum model token capacity before the text splitter takes over."""
        return int(self.model.config.max_tokens)

    def speak(self, text: str, *, voice: str | None = None, speed: float = 1.0,
              pitch_shift: float = 0.0, pitch_range: float = 1.0, seed: int = 0,
              peak: float | None = DEFAULT_PEAK) -> AudioResult:
        """Synthesize ``text`` and return a detached NumPy waveform.

        ``voice`` defaults to the first voice in the checkpoint. ``peak`` uses
        the safe ``0.99`` default from the CLI. Pass ``None`` to retain raw
        model amplitude. ``NothingToPronounce`` and invalid model parameters
        are propagated so integrations can distinguish them from transport
        failures.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        selected = self.voices[0] if voice is None else voice
        if selected not in self.voices:
            raise ValueError(f"unknown voice {selected!r}; choose one of {list(self.voices)}")
        wave, spoken = self._infer.speak_text(
            self.model, text, selected, speed=speed, pitch_shift=pitch_shift,
            seed=seed, pitch_range=pitch_range, peak=peak,
        )
        array = np.ascontiguousarray(wave.detach().cpu().numpy(), dtype=np.float32).copy()
        return AudioResult(array, self.sample_rate,
                           tuple(" ".join(item.symbols) for item in spoken))

    def info(self) -> dict[str, Any]:
        """Return serializable model metadata for a health check or UI."""
        return {"voices": list(self.voices), "sample_rate": self.sample_rate,
                "max_tokens": self.max_tokens, "checkpoint": str(self.checkpoint)}

