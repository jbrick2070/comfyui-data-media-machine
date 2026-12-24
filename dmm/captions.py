"""Captions for a report: its narration, sentence by sentence, as a .srt file.

The voice comes as one sound file, so the pauses in it are matched to the ends of the
sentences: every sentence should take about as long as its number of letters says, and
a pause between sentences is a long one.  Standard library and numpy only.
"""
from __future__ import annotations

import os
import re

STEP_S = 0.01                  # the sound is looked at in steps of this length
QUIET = 0.012                  # quieter than this part of the loudest step is a pause
PAUSE_S = 0.14                 # shorter ones are breaths and stops inside words
LINE = 42                      # letters on a line, as subtitles usually have; two lines at a time
_END = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"')\]]))\s+(?=[\"'(\[]?[A-Z0-9\u00c0-\u024f])")
_LEADS_ON = frozenset("a an and at by for from in into is of on or over past the to with".split())       # no caption ends on these
_TOGETHER = re.compile(r"(?<=\d) (?=[AP]M\b)")
_SHORT = re.compile(r"(?:\b(?:St|Ste|Mt|Mr|Mrs|Dr|No|Ft|vs|im|ul|al)|\b[A-Z])\.$")      # "St. Moritz" is no end


def sentences(text: str) -> list[str]:
    out: list[str] = []
    for part in _END.split(" ".join(str(text).split())):
        if out and _SHORT.search(out[-1]):
            out[-1] += " " + part
        elif part:
            out.append(part)
    return out


def _size(sentence: str) -> int:
    """How long it is to say, in letters: digits and "PM" are spoken as words."""
    return len(sentence) + 4 + 4 * sum(c.isdigit() for c in sentence) + 3 * len(re.findall(r"\b[A-Z]{2,}\b", sentence))


def pauses(samples, rate: int) -> tuple[list, float, float]:
    """([(start, end)] of the pauses, where the voice begins, where it ends), in seconds."""
    import numpy as np

    step = max(1, int(rate * STEP_S))
    n = len(samples) // step
    loud = np.sqrt((np.asarray(samples[:n * step], dtype=np.float64).reshape(n, step) ** 2).mean(axis=1)) if n else np.zeros(0)
    voiced = np.flatnonzero(loud > QUIET * loud.max()) if n and loud.max() > 0 else np.zeros(0, int)
    if not len(voiced):
        return [], 0.0, len(samples) / float(rate)
    long = step / float(rate)
    out = [(float(a + 1) * long, float(b) * long) for a, b in zip(voiced[:-1], voiced[1:]) if (b - a - 1) * long >= PAUSE_S]
    return out, float(voiced[0]) * long, float(voiced[-1] + 1) * long


def timed(text: str, samples, rate: int) -> list[tuple[float, float, str]]:
    """[(start, end, sentence)] in seconds."""
    import math

    said = sentences(text)
    if not said:
        return []
    gaps, first, last = pauses(samples, rate)
    sizes = [_size(s) for s in said]
    pace = max(last - first, 0.1) / sum(sizes)               # seconds a letter
    if len(gaps) < len(said) - 1:                            # too few pauses heard: by length alone
        edges, at = [], first
        for size in sizes[:-1]:
            at += size * pace
            edges.append((at, at))
    else:
        # The best choice of pauses for sentence 1, 2, 3 ...: cost so far -> pause before it.
        best = [{-1: (0.0, None)}]
        for size in sizes[:-1]:
            now = {}
            for g, (start, end) in enumerate(gaps):
                for before, (cost, _) in best[-1].items():
                    if before < g:
                        took = start - (gaps[before][1] if before >= 0 else first)
                        off = math.log(max(took, 0.05) / (size * pace))
                        total = cost + off * off - 0.5 * min(end - start, 0.6)
                        if g not in now or total < now[g][0]:
                            now[g] = (total, before)
            best.append(now)

        def with_last(g):
            took = last - (gaps[g][1] if g >= 0 else first)
            return best[-1][g][0] + math.log(max(took, 0.05) / (sizes[-1] * pace)) ** 2
        if not best[-1]:
            return []
        g, chosen = min(best[-1], key=with_last), []
        for step in reversed(best[1:]):
            chosen.append(gaps[g])
            g = step[g][1]
        edges = chosen[::-1]
    starts = [first] + [end for _start, end in edges]
    ends = [start for start, _end in edges] + [last]
    return list(zip(starts, ends, said))


def _bad_cut(before: str, after: str) -> float:
    """How much a reader minds a new caption between these two words."""
    if before[-1] in ",;:.!?":
        return 0.0
    if before[0].isupper() and after[0].isupper():           # inside a name
        return 1.5
    return 1.0 if before.lower() in _LEADS_ON else 0.5


def _two_lines(text: str) -> list[list[str]]:
    """``text`` in as few pieces of two lines as it takes, cut where a reader would pause."""
    import textwrap

    words = _TOGETHER.sub("\u00a0", text).split(" ")            # "8:16 AM" stays on one line
    best: dict = {0: (0.0, [])}                                # words so far -> cost, rows of the pieces
    for upto in range(1, len(words) + 1):
        for begin in range(upto - 1, -1, -1):
            rows = textwrap.wrap(" ".join(words[begin:upto]), LINE, break_long_words=False, break_on_hyphens=False)
            if len(rows) > 2 and begin < upto - 1:
                break
            cut = _bad_cut(words[upto - 1], words[upto]) if upto < len(words) else 0.0
            empty = max(0.0, 1.0 - len(" ".join(rows)) / LINE)            # hardly anything to read
            cost, pieces = best[begin]
            option = (cost + 10.0 + cut + 2 * empty, [*pieces, rows])
            if upto not in best or option[0] < best[upto][0]:
                best[upto] = option
    return [[row.replace("\u00a0", " ") for row in rows] for rows in best[len(words)][1]]


def cards(lines: list[tuple[float, float, str]]) -> list[tuple[float, float, str]]:
    """Long sentences cut into pieces of two lines, each on screen for its share of the time."""
    out = []
    for start, end, text in lines:
        pieces = _two_lines(text)
        total, at = float(sum(len(" ".join(p)) for p in pieces)), start
        for piece in pieces:
            until = at + (end - start) * len(" ".join(piece)) / total
            out.append((at, until, "\n".join(piece)))
            at = until
    return out


def _clock(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    return "%02d:%02d:%02d,%03d" % (ms // 3600000, ms // 60000 % 60, ms // 1000 % 60, ms % 1000)


def srt(items: list[tuple[float, float, str]]) -> str:
    """The text of a .srt file. A caption stays a moment longer where the next one leaves room."""
    out = []
    for n, (start, end, text) in enumerate(items):
        after = items[n + 1][0] if n + 1 < len(items) else end + 0.4
        out.append("%d\n%s --> %s\n%s\n" % (n + 1, _clock(start), _clock(max(end, min(end + 0.4, after))), text))
    return "\n".join(out)


def write_for(report, text: str, wav) -> bool:
    """Write the captions next to ``report``. False when there is nothing to write."""
    from pathlib import Path

    from .voice.wav import read_float_wav

    items = cards(timed(text, *read_float_wav(wav)))
    if not items:
        return False
    target = Path(report).with_suffix(".srt")
    part = target.with_suffix(".srt.part")
    with open(part, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(srt(items))
    os.replace(part, target)
    return True
