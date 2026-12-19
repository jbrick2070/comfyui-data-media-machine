# Copied from ComfyUI-OldTimeRadio nodes/_otr_video_engines/motion_common.py at OTR commit b6d272690984006dfaf44fa4ed09083434b81ee1 (2026-12-19).
# Changes for DMM: kept only what eng_ltx25/eng_ltx_8gb/wan_shared import (Sage gate, aspect plan, VRAM probes, copy_conditioning, MotionEngineBase); dropped the frame-cost model, unified-memory guard and prompt composers; imports point at dmm._shared.
"""Shared in-process motion-engine helpers for the DMM LTX lanes.

The LTX lanes run IN-PROCESS inside ComfyUI: they call the installed ComfyUI
node classes directly. This module holds the pieces those adapters share, so
every guard is tested once:

* MotionEngineBase -- the single-heavy-engine GPU residency lease on
  ``prepare`` plus a patcher-detach ``teardown``;
* the BUG-070 SageAttention contamination gate -- int8-PV SageAttention
  process-aborts LTX with NO traceback, so the lanes fail CLOSED before their
  first forward (``assert_sage_not_patched``);
* ``init_image`` aspect handling with a SINGLE uniform scale
  (``resolve_aspect_transform`` / ``assert_no_silent_stretch``), so a portrait
  still never silently stretches into a landscape canvas;
* VRAM telemetry (``vram_used_mb`` / ``VramPeakProbe`` / ``free_vram_mb``) and
  ``copy_conditioning`` for the encoder caches.

Cold-import clean: module scope imports only the stdlib + the dep-free shared
GPU lease + the dep-free error types. torch and ComfyUI are imported LAZILY
inside functions. UTF-8, no BOM, ASCII-only source.
"""
from __future__ import annotations

import logging
import sys

from .._shared import env as otr_env
from .._shared import gpu_residency as _GR
from .errors import EngineUnusable, EngineUsabilityReason

_LOG = logging.getLogger("DMM.motion")


#: Aspect policies an init image may be fit into the canvas with (mirrors
#: schemas.Canvas.aspect_policy). Each uses ONE uniform scale, so the aspect ratio
#: is preserved; the forbidden behavior -- an implicit non-uniform stretch -- is
#: never emitted.
ASPECT_POLICIES = ("pad", "crop", "fit")
DEFAULT_ASPECT_POLICY = "pad"

#: Engine isolation tier. Every registered lane runs in-process; there is no
#: video sidecar runner (a lane that needs one must build it, not declare it).
ISOLATION_IN_PROCESS = "in_process"


# --------------------------------------------------------------------------- #
# BUG-070 SageAttention contamination gate
# --------------------------------------------------------------------------- #
def sageattention_patched(modules=None, env=None):
    """True if SageAttention is ACTIVE / forced on (not merely installed).

    2026-06-09 (capstone soak catch): current ComfyUI core imports
    ``sageattention`` UNCONDITIONALLY at ``comfy.ldm.modules.attention``
    import -- an availability probe that leaves the module in ``sys.modules``
    on EVERY boot when the pip package is installed, regardless of
    ``--use-sage-attention``. Module residency therefore no longer implies
    activation. Inside a live ComfyUI process the REAL activation switch is
    ``comfy.model_management.sage_attention_enabled()`` -- consult it.

    Precedence: the explicit operator override ``OTR_SAGEATTENTION_PATCHED=1``
    (a wrapper that monkeypatched comfy attention invisibly) -> the live
    comfy activation switch -> the ``sys.modules`` heuristic (non-comfy
    contexts, e.g. CPU tests, which inject ``modules``/``env``). Pure +
    side-effect free; never imports sageattention itself.
    """
    # snapshot() is a COPY; the single `.get` below happens immediately, so it
    # cannot disagree with the live mapping. `environ` stays a plain local bound
    # to a caller-supplied mapping when one is passed -- that is the contract of
    # this function and it does not change.
    environ = otr_env.snapshot() if env is None else env
    if environ.get("OTR_SAGEATTENTION_PATCHED", "0") == "1":
        return True
    if modules is None and env is None:
        try:
            from comfy import model_management as _mm
            return bool(_mm.sage_attention_enabled())
        except Exception:  # noqa: BLE001 -- not inside ComfyUI; heuristic below
            pass
    mods = sys.modules if modules is None else modules
    return "sageattention" in mods


def assert_sage_not_patched(engine_name, family, *, modules=None, env=None):
    """Fail CLOSED (BUG-070) if SageAttention is patched/resident.

    int8-PV SageAttention process-aborts LTX-Video with NO traceback, so a motion
    engine that cannot tolerate it must refuse to run BEFORE the first forward.
    Raises :class:`EngineUnusable` (INCOMPATIBLE_PROFILE) when patched; returns
    ``engine_name`` when clear.
    """
    if sageattention_patched(modules=modules, env=env):
        raise EngineUnusable(
            engine_name, family, EngineUsabilityReason.INCOMPATIBLE_PROFILE,
            "SageAttention is patched/resident; %s refuses to run in-process "
            "(BUG-070: int8-PV SageAttention process-aborts with no traceback). "
            "Disable SageAttention (e.g. KJNodes)." % engine_name,
            kind="video")
    return engine_name


# --------------------------------------------------------------------------- #
# init_image aspect handling -- no silent stretch (pre-mortem N9)
# --------------------------------------------------------------------------- #
def assert_aspect_policy(policy):
    """Validate an aspect policy; an unknown policy (which could imply an
    implicit stretch) is rejected fail-closed."""
    if policy not in ASPECT_POLICIES:
        raise ValueError(
            "aspect_policy %r not in %r (an implicit stretch is forbidden)"
            % (policy, ASPECT_POLICIES))
    return policy


def _even(value):
    """Round to the nearest even int (model-stride / yuv420p mod-2 safe)."""
    n = int(round(value))
    return n - (n % 2)


def resolve_aspect_transform(src_w, src_h, dst_w, dst_h,
                             policy=DEFAULT_ASPECT_POLICY):
    """Map a source init image into the dst canvas with ONE uniform scale.

    ``pad`` / ``fit`` scale to FIT inside the canvas (letterbox / pillarbox bars);
    ``crop`` scales to COVER the canvas (center-crop the overflow). Either way a
    single scalar ``scale`` is applied to both axes, so the aspect ratio is
    preserved and the result is NEVER an implicit stretch. Returns a plan dict
    (even ``scaled_w`` / ``scaled_h``, ``pad_x`` / ``pad_y`` or ``crop_x`` /
    ``crop_y``, ``scale``, ``policy``). Raises on a non-positive dimension or an
    unknown policy.
    """
    assert_aspect_policy(policy)
    for label, value in (("src_w", src_w), ("src_h", src_h),
                         ("dst_w", dst_w), ("dst_h", dst_h)):
        if int(value) <= 0:
            raise ValueError("%s must be positive, got %r" % (label, value))
    sw, sh, dw, dh = int(src_w), int(src_h), int(dst_w), int(dst_h)
    if policy == "crop":
        scale = max(dw / sw, dh / sh)
    else:                                   # pad | fit -> fit inside the canvas
        scale = min(dw / sw, dh / sh)
    scaled_w, scaled_h = _even(sw * scale), _even(sh * scale)
    plan = {
        "policy": policy, "scale": scale,
        "src_w": sw, "src_h": sh, "dst_w": dw, "dst_h": dh,
        "scaled_w": scaled_w, "scaled_h": scaled_h,
        "pad_x": max(0, dw - scaled_w) // 2, "pad_y": max(0, dh - scaled_h) // 2,
        "crop_x": max(0, scaled_w - dw) // 2, "crop_y": max(0, scaled_h - dh) // 2,
    }
    assert_no_silent_stretch(plan)
    return plan


def assert_no_silent_stretch(plan, tol=0.02):
    """Guard: ``plan`` scaled both axes by the SAME factor (aspect preserved).

    Recovers the effective per-axis scale from the plan; if they differ by more
    than ``tol`` (a non-uniform / implicit stretch) it raises. Even-rounding
    introduces a sub-pixel delta, hence the small tolerance.
    """
    sx = plan["scaled_w"] / plan["src_w"]
    sy = plan["scaled_h"] / plan["src_h"]
    if abs(sx - sy) > tol * max(sx, sy):
        raise ValueError(
            "aspect plan stretches (sx=%.4f sy=%.4f); a uniform scale is "
            "required: %r" % (sx, sy, plan))
    return True


# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# Mid-sampling NVML telemetry (PASS-PM: peak during render, not just pre/post --
# an additively-resident LoRA delta shows up mid-sample). TELEMETRY ONLY: the
# OOM budget is owned by the operator's tier JSON now, so there is no ceiling
# assert -- the peak is sampled + logged, never enforced.
# --------------------------------------------------------------------------- #
def vram_used_mb():
    """Machine-wide VRAM used (MB) via the shared NVML probe, or ``None`` when
    NVML is unavailable (e.g. the CPU box). Never ComfyUI ``get_free_memory()``
    (this-process view only -- it cannot see a sidecar's allocation).

    APPLE SILICON (2026-11-20). NVML does not exist there, so the peak sampler
    recorded nothing and every Mac episode's credits read "VRAM: (unknown)".
    When NVML answers nothing and Metal is available, this returns what
    Metal's driver holds for this process (``driver_allocated_memory``). That
    is a per-process figure, not machine-wide, which on a Mac -- one GPU
    process, no sidecars -- is the closest honest reading. CUDA boxes never
    reach it: NVML answers first."""
    used = _GR.sample_used_mb()
    if used is not None:
        return used
    try:
        import torch  # type: ignore
        if torch.cuda.is_available() or not torch.backends.mps.is_available():
            return None
        return float(torch.mps.driver_allocated_memory()) / (1024.0 * 1024.0)
    except Exception:  # noqa: BLE001 -- no torch / older torch: unknown
        return None


class VramPeakProbe:
    """Background NVML sampler: the PEAK machine-wide VRAM (MB) observed across a
    render window (first heavy model load through VAEDecode), not just the
    instantaneous pre/post boundary.

    A post-render single read (the pattern this replaces) fires AFTER the GPU work
    and misses the sampler / text-encode peak; this thread samples every
    ``interval_s`` for the duration of the window so an additively-resident encoder
    or LoRA delta can be observed mid-render. ``None`` means no successful sample;
    zero is a valid reading. Failed samples do not erase an observed maximum, but
    this sampled maximum is not proof of complete coverage or the true peak.
    ``threading`` is stdlib so the cold-import invariant (V-12) holds. Use
    ``start()`` before the render call and ``stop()`` in its ``finally`` block.
    A probe is single-use; stopping freezes its result even if an in-flight
    query outlasts the bounded join. No post-render replacement sample is taken.
    """

    def __init__(self, interval_s=1.0):
        import threading
        self._interval = float(interval_s)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = None
        self.peak_mb = None

    def _sample(self):
        # Query outside the lock: even a stuck NVML call cannot block stop().
        used = vram_used_mb()
        with self._lock:
            if not self._stop.is_set() and used is not None:
                if self.peak_mb is None or used > self.peak_mb:
                    self.peak_mb = used

    def _loop(self):
        while not self._stop.wait(self._interval):
            self._sample()

    def start(self):
        import threading
        if self._thread is not None or self._stop.is_set():
            return self
        # Retain the synchronous boundary sample, including measured zero.
        # Continue sampling after initial failure so transient NVML loss can heal.
        self._sample()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        with self._lock:
            return self.peak_mb


# --------------------------------------------------------------------------- #
# Dynamic-VRAM frame budget (2026-06-18 clip-fill roundtable: ChatGPT + Gemini +
# DeepSeek, Claude judged + grounded). PREDICT how many real frames an engine can
# render within the live VRAM budget from a ZERO-COST mem_get_info read + a cost
# model -- NEVER react-to-OOM (a CUDA OOM inside ComfyUI's long-lived process

def free_vram_mb():
    """FREE accelerator memory (MB), or ``None`` when nothing can be probed
    (the CPU box / unit tests).

    This is the "probe" the dynamic frame budget uses: 0 bytes allocated, 0 GPU
    time, no render. NEVER a render-probe (try-then-OOM corrupts the allocator).
    Pure telemetry; never raises.

    TWO BACKENDS, AND THEY DO NOT MEAN THE SAME THING (2026-09-08, Apple
    Silicon). CUDA is checked FIRST and its path is byte-for-byte what it always
    was, so nothing on an NVIDIA box changes.

    * CUDA -- ``torch.cuda.mem_get_info()`` free bytes. MACHINE-WIDE: it already
      excludes memory other processes hold on the card.
    * METAL -- ``recommended_max_memory()`` (Metal's per-process working-set
      ceiling, about 75% of physical RAM) minus ``driver_allocated_memory()``
      (what THIS process holds). That is a PER-PROCESS headroom figure, not a
      machine-wide one: it does not know about the browser, Xcode, or a second
      ComfyUI competing for the same unified RAM, so on a busy desktop it reads
      OPTIMISTIC where the CUDA number would not. ``_BUDGET_MARGIN`` absorbs
      some of that; a Mac that OOMs anyway should lower
      ``OTR_VIDEO_BUDGET_MARGIN`` rather than have this function lie.

    WHY THIS MATTERS MORE THAN IT LOOKS. Returning ``None`` is not neutral --
    :func:`compute_real_frame_budget` treats ``None`` as "no budget known" and
    stops predicting. So before this, the dynamic frame budget was silently and
    ENTIRELY disabled on every Mac: every motion engine flew blind and reacted
    to OOM instead of avoiding it, which is exactly the failure mode the probe
    exists to prevent. The `free=nan MB` in a Mac render log is that.
    """
    try:
        import torch  # type: ignore
        if torch.cuda.is_available():
            free_b, _total_b = torch.cuda.mem_get_info()
            return float(free_b) / (1024.0 * 1024.0)
    except Exception:  # noqa: BLE001 -- no torch/CUDA -> try Metal, then give up
        return None
    try:
        if not torch.backends.mps.is_available():
            return None
        ceiling_b = float(torch.mps.recommended_max_memory())
        held_b = float(torch.mps.driver_allocated_memory())
        if ceiling_b <= 0:
            return None
        return max(0.0, ceiling_b - held_b) / (1024.0 * 1024.0)
    except Exception:  # noqa: BLE001 -- older torch, no torch.mps -> unknown
        return None


def copy_conditioning(out):
    """Hand out a PRIVATE outer list and metadata dicts; share the tensor.

    For a lane that reuses a CONDITIONING output across renders (the LTX 2.5
    episode encoder cache; the 8 GB LTX lane's conditioning cache). Shared so
    both hand out the same copy.

    Verified during the 2026-08-20 arc: nothing on the LTX graphs mutates a
    conditioning in place -- ``LTXVConditioning`` goes through
    ``node_helpers.conditioning_set_values`` (``node_helpers.py:9-23``,
    ``n = [t[0], t[1].copy()]``), ``LTXVImgToVideo`` passes both through
    untouched, ``process_conds`` re-lists with ``conds[k][:]``
    (``samplers.py:1040``), and both ``calculate_start_end_timesteps`` and
    ``resolve_areas_and_cond_masks_multidim`` are copy-on-write.

    So this is INSURANCE, not a fix, and it is taken anyway: the guarantee
    depends on upstream ComfyUI internals nobody here controls, the copy is a
    handful of dicts, and the failure it insures against is a silently wrong
    render on every beat after the first rather than a crash.
    """
    if not (isinstance(out, (tuple, list)) and out):
        return out
    cond = out[0]
    # ACCEPT A TUPLE HERE, NOT JUST A LIST. ComfyUI hands back a list today, but
    # a narrower check would SILENTLY SKIP THE COPY if any upstream wrapper ever
    # returned a tuple -- and a guard that quietly stops guarding is worse than
    # no guard, because the receipts still say it is on.
    if not isinstance(cond, (list, tuple)):
        return out
    cloned = [[e[0], dict(e[1])]
              if isinstance(e, (list, tuple)) and len(e) >= 2
              and isinstance(e[1], dict) else e
              for e in cond]
    return (type(cond)(cloned),) + tuple(out[1:])


# --------------------------------------------------------------------------- #
# In-process motion-engine base (single-heavy-engine lease + patcher teardown)
# --------------------------------------------------------------------------- #
class MotionEngineBase:
    """Shared lifecycle for an IN-PROCESS motion engine (the LTX lanes).

    Subclasses set ``name`` / ``family`` and implement ``load`` /
    ``render_clip`` / ``canonicalize`` / ``assert_usable``. This base provides
    the single-heavy-engine lease on ``prepare`` and the patcher-detach
    ``teardown``, so every adapter serialises behind one lease.
    ``__init__`` is cheap (no weights).
    """

    declared_isolation = ISOLATION_IN_PROCESS
    binds_seed = True
    invocable = True
    invocability_reason = ""

    #: Free VRAM via :func:`free_vram_mb` (zero-cost mem_get_info), exposed on
    #: the base so an adapter can read it without importing torch itself.
    free_vram_mb = staticmethod(free_vram_mb)

    #: Every LTX lane here is image-to-video: it takes the shot's still.
    accepts_still = True

    #: The render profile captured on ``prepare``. Class-level default so an
    #: engine used without ``prepare`` (unit fixtures) reads an empty policy.
    _active_profile: dict = {}

    def __init__(self):
        self._loaded = False
        self._patchers = []
        self._active_profile = {}

    # load / unload bracket residency; the heavy import + wrapper load is the
    # CW-6 GPU-smoke slice, added per engine (lazy, never at module scope).
    def load(self):  # pragma: no cover - overridden by each engine
        raise NotImplementedError

    def unload(self):
        self._patchers = []
        self._loaded = False

    def prepare(self, host_caps, profile, session_ctx):
        """Take the SHARED single-heavy-engine lease (AS-3) BEFORE loading
        weights, then load. FAIL CLOSED: a held lease or a failed load raises and
        the lease is never stranded.

        ``session_ctx`` is returned in ``prepared`` unchanged (``{}`` when
        none is given), so absent and empty stay indistinguishable to callers."""
        self._active_profile = dict(profile or {})
        lease = _GR.acquire(
            timeout_s=float(otr_env.get("OTR_GPU_LEASE_TIMEOUT_S", "120")))
        try:
            self.load()
        except BaseException:
            _GR.release(lease)              # never strand the lease on a failure
            raise
        return {"engine_id": self.name, "lease": lease,
                "patchers": self._patchers,
                "session_ctx": dict(session_ctx or {})}

    def teardown(self, prepared):
        """Detach every tracked patcher (V-4), drop residency, RELEASE the lease,
        then bounded stability-wait for machine-wide VRAM to settle (no ceiling --
        the reclaim already happened; this just absorbs teardown latency).
        Idempotent + never raises out of teardown. NEVER ``unload_all_models``
        (V-4 / V-5).

        THE LEASE RELEASE SITS IN A ``finally``. ``_detach_patchers`` is
        guarded per patcher, but ``unload()`` is OVERRIDDEN per engine, and an
        override that raises would otherwise leave this method before the
        release -- stranding the shared single-heavy-engine lease in global
        state. The NEXT episode then blocks on ``acquire`` for its full 120s
        timeout and fails for a reason that has nothing to do with it.
        Reclaim is best-effort; the lease is not."""
        lease = (prepared or {}).get("lease")
        had_lease = lease is not None
        try:
            self._detach_patchers(prepared)
            self.unload()
        finally:
            _GR.release(lease)
            if had_lease:
                _GR.wait_until_stable(attempts=3, sleep_s=2.0)

    @staticmethod
    def _detach_patchers(prepared):
        """V-4: detach EVERY tracked patcher (Wan experts + each LoRA) with
        ``patcher.detach(unpatch_all=True)`` and clear strong refs. Guarded +
        idempotent; a no-op on the CPU box where nothing was tracked.

        THE OPERATOR STRUCK THE "NEVER ``unload_all_models()``" CLAUSE
        (2026-09-22): *"we can unload because by the time we get to video we
        don't need tts etc anymore"*, and *"remove that constraint"*. The rule
        protected other stages' resident models from a video engine's
        teardown, and the pipeline order makes that protection empty -- story,
        voices and music have all finished before a single frame is rendered.

        Detaching tracked patchers is still the RIGHT default here, because it
        is precise: it releases what this engine loaded and leaves everything
        else alone. A lane that genuinely needs the whole card may use the
        bigger hammer -- the 16 GB LTX 2.5 decode does (measured 2026-09-22:
        30.0 s on a free card, unfinished at 412 s with 11 GB occupied)."""
        for patcher in list((prepared or {}).get("patchers") or []):
            try:
                detach = getattr(patcher, "detach", None)
                if callable(detach):
                    detach(unpatch_all=True)
            except Exception:              # noqa: BLE001 - teardown must not raise
                pass
        if isinstance(prepared, dict):
            prepared["patchers"] = []


__all__ = [
    "ASPECT_POLICIES", "DEFAULT_ASPECT_POLICY",
    "ISOLATION_IN_PROCESS", "sageattention_patched",
    "assert_sage_not_patched", "assert_aspect_policy",
    "resolve_aspect_transform", "assert_no_silent_stretch", "vram_used_mb",
    "VramPeakProbe", "free_vram_mb", "copy_conditioning",
    "MotionEngineBase",
]
