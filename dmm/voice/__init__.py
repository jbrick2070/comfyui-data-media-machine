"""Local Kokoro narration (kokoro-onnx). Importing this package costs the
standard library only; the ONNX runtime loads on the first ``speak``."""
from .kokoro import DEFAULT_VOICE, ENGLISH_VOICES, KokoroFilesMissing, speak, unload

__all__ = ["speak", "unload", "KokoroFilesMissing", "ENGLISH_VOICES", "DEFAULT_VOICE"]
