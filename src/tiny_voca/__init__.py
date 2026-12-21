"""tiny-voca: a small two-voice TTS trained from scratch.

The speech model loads no pretrained weights. A pretrained phoneme recogniser
is used only by the annotation step, and an ASR model only by evaluation.

The package keeps its heavier modules lazy. This lets an integration load the
checkpoint metadata and select its Mandarin or English front end before the
text inventory is imported.
"""

__all__ = ["Config", "TinyVoca", "InferenceEngine", "AudioResult"]


def __getattr__(name):
    """Import public modules lazily so front-end selection stays deterministic."""
    if name == "Config":
        from .config import Config
        return Config
    if name == "TinyVoca":
        from .model import TinyVoca
        return TinyVoca
    if name in {"InferenceEngine", "AudioResult"}:
        from .runtime import AudioResult, InferenceEngine
        return {"InferenceEngine": InferenceEngine, "AudioResult": AudioResult}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
