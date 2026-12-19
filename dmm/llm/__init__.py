"""Optional local LLM polish for DMM narration (Qwen3.5-4B, Apache-2.0).

Importing this package costs the standard library only; torch and
transformers load inside :func:`rewrite_narration` when the model is
provisioned.
"""
from .number_check import extract_numbers, number_problems, numbers_preserved
from .rewrite import rewrite_narration, template_narration

__all__ = ["rewrite_narration", "template_narration", "numbers_preserved",
           "number_problems", "extract_numbers"]
