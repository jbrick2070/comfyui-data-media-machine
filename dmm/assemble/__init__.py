"""Terminal assembly of a DMM report (silent clips + narration + optional
music -> one MP4 in output/). Standard library at import; ffmpeg runs only
inside :func:`mux_report`."""
from .mux import AssembleError, mux_report

__all__ = ["mux_report", "AssembleError"]
