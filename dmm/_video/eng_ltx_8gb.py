# Copied from ComfyUI-OldTimeRadio nodes/_otr_video_engines/eng_ltx_8gb.py at OTR commit b6d272690984006dfaf44fa4ed09083434b81ee1 (2026-12-19).
# Changes for DMM: silent lane only; the prequalification consent act, env recipe/filename/dir overrides, session identity, still plan, roles, prompt composer and registry are removed (the frozen recipe always binds); recipe V6, its canvas and its closing guide are DMM's own; imports point at dmm._shared; missing-weight errors name scripts/dmm_provision.py.
"""LTX-Video 0.9.8 distilled 2B image->video lane (DMM's 8 GB LITE tier) -- in-process.

It animates a still on the OFFICIAL LTX-Video **0.9.8 distilled 2B** all-in-one
checkpoint (``ltxv-2b-0.9.8-distilled.safetensors``), NOT the original
``ltx-video-2b-v0.9.safetensors``.

The 0.9.8 all-in-one checkpoint carries MODEL + the video VAE **embedded** (no
separate VAE file); it has **no text encoder**, so the T5 is the shared
``t5xxl_fp16.safetensors`` loaded through a separate ``CLIPLoader`` (type
``ltxv``). It runs on the GPU (``device='default'``), which ComfyUI's dynamic
VRAM stages it onto; Apple Silicon keeps the CPU until the lane is proven there.
The graph (discovery-verified):

  CheckpointLoaderSimple(0.9.8) -> MODEL(+embedded VAE)
  CLIPLoader(t5xxl_fp16, type=ltxv, device=default; cpu on Apple) -> CLIPTextEncode x2 (pos/neg)
  ModelSamplingLTXV(max_shift, base_shift) -> MODEL
  LTXVImgToVideo(pos,neg,vae,image,w,h,length,strength) -> pos,neg,latent
  LTXVAddGuide(the same still on the last frame, end_guide) -> pos,neg,latent
  LTXVConditioning(frame_rate) -> pos,neg
  LTXVScheduler(steps,shift,stretch,terminal,latent) -> SIGMAS
  KSamplerSelect(euler) -> SAMPLER
  SamplerCustom(model,cfg,pos,neg,sampler,sigmas,latent) -> LATENT
  LTXVCropGuides -> LATENT without the guide's extra frames
  VAEDecodeTiled -> IMAGE

Single-pass, NO upscaler. SILENT output, proved by ffprobe. Length is LTX's
8n+1 rule (min 9, max 161): an ask off that grid renders the next legal rung UP
and the surplus is TRIMMED in real frames. An ask past 161 is REFUSED before
anything is staged; a short render is never padded back up.

The recipe is FROZEN in code as ``LTX8_RECIPE`` (a versioned, measured dict --
v6). No environment variable changes it. Models load by their fixed file names
through stock ComfyUI loaders; nodes never download -- a missing file is a
named refusal that points at ``python scripts/dmm_provision.py``.

Cold-import clean: module scope imports only the stdlib + the dep-free shared
helpers; torch / PIL / ffmpeg / the ComfyUI node registry are imported LAZILY
inside load / render_clip. UTF-8, no BOM.
"""

from __future__ import annotations

import logging
import os
import platform
import threading
from collections import OrderedDict

from .._shared import env as otr_env
from . import motion_common as _MC
from . import wan_shared as _WS
from .errors import PROVISION_HINT, EngineUnusable, EngineUsabilityReason
from .frame_contract import CONTINUITY_STRICT_FIRST_FRAME, FrameContract
from .wan_shared import ffprobe_clip_fields, validate_silent_clip_contract

_LOG = logging.getLogger("DMM.eng_ltx_8gb")

_LTX8_DEFAULT_CKPT = "ltxv-2b-0.9.8-distilled.safetensors"
_LTX8_DEFAULT_T5 = "t5xxl_fp16.safetensors"
#: Sanity floor: the real 2B all-in-one is 6.34 GB; anything under 4 GiB is a
#: truncated download or an LFS pointer, not the artifact.
_LTX8_CKPT_MIN_BYTES = 4 * 1024 * 1024 * 1024


#: LTX temporal length rule: 8n+1, floor 9 (the min the smoke decoded). Cap is a
#: STATIC config, never a live-VRAM adaptive resize
#: (S4 platform-portability: the render never resizes itself). A render that
#: cannot reach the ask is REFUSED, not padded (B4, 2026-07-27).
#:
#: This number is ALSO declared on ``Ltx8gbEngine.frame_contract`` as
#: ``min_frames``, and the contract is the authority every length decision goes
#: through; the class builds its contract from these two constants so they
#: cannot drift apart.
_LTX8_MIN_FRAMES = 9
_LTX8_MAX_FRAMES_DEFAULT = 161            # 8*20+1
_LTX8_DEFAULT_NEGATIVE = (
    "low quality, worst quality, blurry, distorted, watermark, text, static")

#: The defined recipe-receipt string threaded into the manifest (S-B/E5).
#:
#: THE VERSION LIVES IN THE STRING (B6, 2026-07-27), not in a separate constant.
#: This value rides `_clip_from_raw` -> the manifest row -> the render-batch
#: receipt -> `stamp_durable(meta.render_engines)`, so it is what a PUBLISHED
#: EPISODE's DURABLE LEDGER can be asked "which recipe rendered you". (It also
#: reaches `otr_credits_roll`, which builds a `video_suffix` from it -- but
#: `_draw_models` does not currently draw that field, so the recipe is in the
#: ledger, not yet on the burned-in card. Tracked in GO_FORWARD open bugs.)
#: A bare `LTX8_RECIPE_VERSION` constant that never reached that string would
#: leave the recipe invisible to every consumer that matters -- an unowned
#: ledger field in all but name. It is also `cfg.recipe` in `session_identity`,
#: so a version bump moves the identity for free.
RECIPE_LTX8_I2V = "ltx098_distilled_2b_i2v_single_pass_v6"

#: THE FROZEN ltx_8gb RECIPE (B6, 2026-07-27): one versioned dict per recipe,
#: and ``LTX8_RECIPE`` below names the active one.
#:
#: WHY IT EXISTS. The profile schema accepts only `device_policy`,
#: `dtype_policy` and `max_render_frames`, so this tier's real levers -- T5
#: device, tiled VAE decode, the sampling knobs -- have NO end-to-end channel.
#: They were read from `os.environ`, and per `PBUG-20260723-02` a production
#: episode is submitted to an ALREADY-BOOTED server, so a profile's
#: `launch.env` can never reach it and `otr_8gb_ltx.json`'s is empty. The
#: tier's recipe was therefore whatever the server happened to boot with.
#: Code binds on every leg regardless -- that is the whole point of that PBUG's
#: Bible rule, and these dicts are it.
#:
#: v1 was TODAY'S SHIPPED DEFAULTS, not a measured selection ("build mechanics
#: first, MEASURE second, freeze third"): v2's values with `tiled_vae` False.
#: Each value already had a recorded reason -- the T5 offloads to CPU because
#: `t5xxl_fp16` alone is ~9 GB (load-bearing, not an optimisation), and tiled
#: VAE was OFF because core `VAEDecode` handles the 8 GB peak at the smoke
#: canvas. Its dict is not carried: no code reads it, and the `..._v1` receipt
#: string on disk names it.
#:
#: `max_frames` IS DELIBERATELY NOT HERE. It is a render-length CEILING, not a
#: recipe knob: B3 gave the tier ceiling its own profile -> ledger channel and
#: B4's pre-render refusal reads the env cap to make a plan-vs-box
#: disagreement terminal. Folding it in would silence that refusal, and
#: `test_an_ask_ABOVE_the_cap_is_refused_before_anything_is_staged` is the
#: trip-wire that catches anyone trying.

#: THE ACTIVE ltx_8gb RECIPE, v2 -- MEASURED, 2026-07-27 (prequalification).
#:
#: v1 was today's shipped defaults, stated honestly as such. This is the
#: measured selection that replaces it, from a four-cell sweep at the
#: production canvas 512x288 -- the first time this tier ever rendered live at
#: its own declared canvas. Every cell was a full canonical leg
#: (`RESULT SUCCESS` + `obs_publish OK` + the asset on disk), and the peaks
#: below are the adapter's own render-phase `vram_peak_mb`:
#:
#:   cell  t5_device  tiled_vae   shots   min MB   max MB   SPREAD   wall
#:   A     cpu        False          11     8662    10859     2197    842s
#:   B     default    False          12    11163    16127     4964    744s
#:   C     cpu        True           10     8241     8278       37    824s  <-
#:   D     default    True           11    11062    16086     5024    765s
#:
#: WHAT CHANGED FROM v1, AND WHY -- `tiled_vae` False -> True.
#: v1 kept tiled decode off because core `VAEDecode` "handles the 8 GB peak at
#: the smoke canvas". It does; it just costs 2.6 GB more to do it. The
#: decisive column is not the minimum, it is the SPREAD: with tiled decode ON
#: the peak is flat at 8241-8278 MB across every clip length the sweep
#: produced (17 to 161 frames), while OFF it climbs with length -- 8662 MB at
#: len=33 up to 10859 MB at len=161. An 8 GB tier needs a ceiling a long beat
#: cannot grow through, and only tiled decode gives one. It costs no wall
#: clock (824s vs 842s, inside the noise of a different episode).
#:
#: WHAT DID NOT CHANGE -- `t5_device` stays "cpu", now with a number behind
#: the rationale rather than an argument. On GPU the peak lands at 16.0-16.1 GB
#: on a 16.3 GB card, so an 8 GB box does not render at all. v1 called this
#: load-bearing rather than an optimisation; the sweep agrees.
#:
#: HONEST LIMIT OF THIS MEASUREMENT: `VramPeakProbe` samples MACHINE-WIDE NVML
#: usage, and the sweep ran unclamped, so these absolutes include whatever else
#: was resident and are NOT a proof that the winner fits in 8 GB. What they
#: support is the RANKING, which is what selects a recipe. A clamped
#: confirmation of the winner is still owed -- see GO_FORWARD.
#:
#: THE VERSIONED DICTS ARE NOT EDITED IN PLACE. Receipts stamped `..._v2` are
#: on disk in this repo's own episode tree; a v2 dict that had been mutated
#: into a later version's values would make those receipts uninterpretable
#: and would quietly rewrite what the regression fixtures pin.
LTX8_RECIPE_V2 = {
    "steps": 8,
    "cfg": 1.0,
    "max_shift": 2.05,
    "base_shift": 0.95,
    "terminal": 0.1,
    "sampler": "euler",
    "t5_device": "cpu",
    "tiled_vae": True,
    #: The negative conditioning text. A RENDER INPUT, so it belongs here for
    #: the same reason the samplers do: read from `os.environ` it made two
    #: boxes produce visibly different clips that both stamped the same recipe
    #: receipt. A per-shot `negative_prompt` on the request still wins -- that
    #: is the director's channel, and it travels WITH the work rather than with
    #: the server's boot.
    "negative": _LTX8_DEFAULT_NEGATIVE,
    #: The tiled-decode geometry, frozen with the rest: four env-driven render
    #: inputs would otherwise come live again with no demotion notice and no
    #: receipt, quietly re-opening the hole this chunk closed.
    "vae_tile": 512,
    "vae_overlap": 64,
    "vae_temporal": 16,
    "vae_temporal_overlap": 8,
}

#: THE ACTIVE ltx_8gb RECIPE, v3 -- 2026-09-26, operator-approved ("get those
#: t5 ... on the GPU I approve", after comparing frames by eye).
#:
#: ONE CHANGE FROM v2: ``t5_device`` "cpu" -> "default", the accelerator.
#: v2's reason for the CPU was a 2026-07-27 sweep on a 16 GB card in which the
#: GPU T5 peaked at 16.0-16.1 GB. That was before ComfyUI's dynamic VRAM
#: loading, which stages the 9 GB T5 onto the card instead of placing it whole.
#: Measured 2026-09-26 on the 8 GB RTX 4060 (stock ComfyUI 0.34), a replay of
#: two beats of the same episode, each arm on a fresh server: no OOM; the T5
#: stage for a new prompt took ~3.6 s on the GPU against ~40 s on the CPU
#: (25 s loading 9 GB into RAM + ~16 s encoding; the GPU arm read the file from
#: a warm OS cache, so the load half is not a fair comparison, the encode half
#: is). Frames at 20 and 120 of both beats looked the same to the operator
#: (output/otr/ab_ltx8_t5/). About six encodes an episode, so minutes saved on
#: the 8 GB tier.
#:
#: APPLE KEEPS v2's PLACEMENT, AS PART OF v3. The recorded Mac proof of this
#: lane (2026-09-08, M4) ran the T5 on the CPU, and the operator's rule is that
#: the Mac changes only once it is confirmed there. ``_t5_device`` reads this
#: clause, so a ``_v3`` receipt says exactly where the T5 ran on either kind
#: of machine.
LTX8_RECIPE_V3 = dict(LTX8_RECIPE_V2, t5_device="default")

#: The T5 placement v3 keeps on Apple Silicon (see above).
_LTX8_V3_APPLE_T5_DEVICE = "cpu"

#: THE DISTILLED 0.9.8 SCHEDULE -- Lightricks' own, for this exact checkpoint.
#: `Lightricks/LTX-Video configs/ltxv-2b-0.9.8-distilled.yaml` runs the first
#: pass on timesteps 1.0000 .. 0.7250 and the second on 0.9094, 0.7250,
#: 0.4219; the canonical ComfyUI distilled I2V graph (ComfyUI-LTXVideo
#: `example_workflows/low_level/ltxvideo-i2v-distilled.json`) runs the same
#: values single-stage to 0.0, which is what this single-pass lane is. The model
#: was distilled ON these timesteps; `LTXVScheduler` builds a shifted schedule
#: for the full (non-distilled) model instead.
LTX8_DISTILLED_SIGMAS = (1.0, 0.9937, 0.9875, 0.9812, 0.975, 0.9094, 0.725,
                         0.4219, 0.0)

#: The two ways this lane can build its sigmas. `ltxv_scheduler` is v1-v3's
#: `LTXVScheduler(steps, shift, terminal)`; `distilled_0_9_8` is the fixed list
#: above, handed to the sampler as the SIGMAS it asks for.
_SCHEDULE_LTXV_SCHEDULER = "ltxv_scheduler"
_SCHEDULE_DISTILLED = "distilled_0_9_8"
_SCHEDULES = (_SCHEDULE_LTXV_SCHEDULER, _SCHEDULE_DISTILLED)

#: RECIPE v4 -- 2026-09-28, aligned with the canonical LTX-Video 0.9.8
#: distilled flow (operator: "be sure we are comparing to the canonical ltx
#: 0.9.8 graphs", after "much of it is blurry and you can feel it stepping").
#: SUPERSEDED THE SAME EVENING BY v5 (below): its two sampling changes were
#: measured on paired replays and reverted; its decode tile is kept.
#:
#: v1 called its sampling knobs "TODAY'S SHIPPED DEFAULTS, not a measured
#: selection"; v2's sweep varied only the T5 device and tiled decode, and v3
#: only moved the T5. The sampling itself was never compared with Lightricks'
#: until now, and two things differ from their distilled I2V graph:
#:
#:   * `schedule` -> the distilled list (above) instead of `LTXVScheduler`.
#:     `ModelSamplingLTXV` stays in the graph and is inert here: LTX samples
#:     through `ModelSamplingFlux`, whose `timestep(sigma)` returns sigma, so the
#:     shift it sets reaches only schedulers, and there is no scheduler.
#:   * `img_compression` 38 -> `LTXVPreprocess` between the still and
#:     `LTXVImgToVideo`, as the canonical graph does: it gives the still the
#:     compression of a video frame, the kind of frame the model learned to
#:     continue, instead of a clean PNG it re-settles away from.
#:
#: The sampler stays `euler`: the official config says
#: `stochastic_sampling: false`, and an ancestral sampler adds noise on the way
#: down. The official decoder noise (decode_timestep 0.05, decode_noise_scale
#: 0.025) is already what core ComfyUI applies to this VAE. The 512x288 canvas
#: stays; the 0.9.8 spatial upscaler and its refine pass are a separate call.
#:
#: AND `vae_temporal` 16 -> 64, ComfyUI's own default for VAEDecodeTiled.
#: Measured 2026-09-28 on this episode's latents: a 16-frame temporal tile is two
#: latent frames with one of overlap, so every 8th frame is a 50/50 blend of two
#: chunk decodes, and this checkpoint's decoder looks both ways in time
#: (`causal_decoder: false`) -- each chunk loses context. Every 8th frame kept
#: 0.54x the Laplacian variance of an untiled decode (0.75x of its neighbours in
#: the production clips): a visible ~3 Hz pulse of softness. At 64 the decode
#: measured 0.995-1.003x of untiled. v2 froze tiled decode for its FLAT VRAM
#: peak; the spatial tile and the overlap are unchanged, and the peak on an
#: 8 GB card is re-measured on the 4060 (a bigger temporal chunk decodes more
#: frames at once).
#:
#: v3 is reachable under the consent act with `OTR_LTX_8GB_VAE_TEMPORAL=16`
#: (v5's sampling is v3's).
LTX8_RECIPE_V4 = dict(LTX8_RECIPE_V3, schedule=_SCHEDULE_DISTILLED,
                      img_compression=38, vae_temporal=64)

#: RECIPE v5 -- 2026-09-28: v3's sampling with v4's
#: decode tile. v4's two canonical sampling changes were MEASURED, and both
#: hurt this lane.
#:
#: Paired replays (the same stills, prompts and seeds; only the recipe moved)
#: of two episodes, scored on how far each beat's opening frames sit from the
#: still they were conditioned on (mean abs RGB at 512x288):
#:
#:   * THE DISTILLED SCHEDULE LEAVES THE STILL. By frame 24, v4 sat further from
#:     the still than v3 in 62 of 68 beats of costume_masquerade (5080) and 8 of
#:     8 of clink_against_bone (4060); 58 of the 68 costume beats had left the
#:     still's composition entirely, many as a hard cut to a different scene
#:     inside half a second -- the "skips" the operator reported. The 2x2 on
#:     clink, distance at frame 24: v3 17.0; compression alone 20.5; distilled
#:     schedule alone 31.2; v4 (both) 30.1. The schedule is the cause.
#:   * LTXVPreprocess(38) SOFTENS THE FRAMES. Detail (variance of the Laplacian)
#:     at frames 12/24/48: with the distilled schedule 261/257/291 -> 174/184/184,
#:     about a third; with LTXVScheduler 282/239/255 -> 215/228/222 -- and on
#:     that schedule it also nudged the picture off its still (17.0 -> 20.5).
#:
#: Lightricks' canonical graph pairs those settings with a prompt that
#: CAPTIONS the still. This lane's prompt narrates the beat instead, so the
#: looser the still's grip on the sampler, the more the text wins and the
#: picture cuts away to what the words describe.
#:
#: What v5 keeps from v4 is the 64-frame temporal decode tile: it removed the
#: 3 Hz softness pulse (every 8th frame's detail against its neighbours
#: 0.72 -> 1.05 on the costume replay) and cannot move composition -- it acts
#: after sampling. Its 8 GB proof: the clink replay on the 4060 peaked at
#: 7,476 of 8,188 MiB through five 161-frame segments.
#:
#: v4 stays reachable under the consent act for another A/B
#: (`OTR_LTX_8GB_SCHEDULE=distilled_0_9_8`, `OTR_LTX_8GB_IMG_COMPRESSION=38`);
#: those clips stamp their departures from v5.
LTX8_RECIPE_V5 = dict(LTX8_RECIPE_V4, schedule=_SCHEDULE_LTXV_SCHEDULER,
                      img_compression=0)

#: THE ACTIVE ltx_8gb RECIPE, v6 -- 2026-12-22, for DMM's live camera stills.
#:
#: At 512x288 cars had too few pixels and melted into streaks. Measured on the
#: 8 GB RTX 4060 with stills from Helsinki, London and Los Angeles, 97 frames:
#:
#:   * CANVAS 768x448 and a prompt that asks for a few slow, solid cars
#:     (``CAMERA_MOTION``): the cars keep their shape. 1024x576 also does, but
#:     adds buildings to the skyline that the camera never saw.
#:   * ``end_guide`` 0.3: the same still lightly guides the last frame too.
#:     Without it 28% and 40% of two Helsinki skylines had clearly changed by
#:     the end; with it 5% or less of every one. At 0.5 a busy Los Angeles
#:     freeway froze, and at 1.0 every shot did.
#:
#: 20 to 30 s a shot; the card peaked at 7,327 of 8,188 MiB.
LTX8_RECIPE_V6 = dict(LTX8_RECIPE_V5, end_guide=0.3)

#: THE ONE NAME EVERY CONSUMER READS. Bumping a recipe is repointing this and
#: the version inside `RECIPE_LTX8_I2V` -- never editing a versioned dict in
#: place. Kept as a separate binding so the older versioned dicts stay
#: readable as history.
LTX8_RECIPE = LTX8_RECIPE_V6

#: Added to the prompt of a live camera still, never to that of a painted one.
CAMERA_MOTION = ("A few cars drive slowly along the road at a steady speed, and each car keeps its solid shape. "
                 "Everything else in the picture stays exactly as it is. Sharp, realistic, natural footage.")


_FALSY = ("0", "false", "no", "off")

#: Kill switch for the conditioning cache (see the section above
#: ``render_clip``). Opt-OUT: unset or empty keeps it on, and only an explicit
#: ``_FALSY`` spelling turns it off.
_CONDITIONING_CACHE_ENV = "DMM_LTX_8GB_CONDITIONING_CACHE"
#: Encoded texts one engine keeps. A shot needs two (its positive and its
#: negative); the headroom lets a negative shared across shots outlive the next
#: shot's new positive. One entry is one T5 conditioning -- a few MB on the CPU
#: -- so the bound is about staleness, not memory.
_CONDITIONING_CACHE_MAX = 4


def _conditioning_cache_enabled():
    """ON unless explicitly disabled. Unset and empty both keep the default."""
    return (otr_env.get(_CONDITIONING_CACHE_ENV, "") or "").strip().lower() \
        not in _FALSY


def _host_is_apple_silicon():
    """True on an Apple Silicon Mac, where CPU memory IS the GPU's (v3 keeps the
    T5 on the CPU there). Stdlib only: no ComfyUI core needed to ask."""
    try:
        return (platform.system() == "Darwin"
                and platform.machine().lower() in ("arm64", "aarch64"))
    except Exception:  # noqa: BLE001 -- unknown host: not Apple as far as we know
        return False


class Ltx8gbEngine(_WS.WanInitImageMixin, _MC.MotionEngineBase):
    """The LTX-Video 0.9.8 distilled 2B image->video lane (8 GB LITE tier)."""

    name = "ltx_8gb"
    family = "image_to_video"
    render_aspect = "wide"
    render_canvas = (768, 448)
    #: Compare every clip with its still (:mod:`dmm._video.faithful`). A clip that
    #: fails is not made again: on a full daytime freeway a guide of 0.4 split a
    #: truck in two, and 0.5 froze the traffic around one car driving backwards.
    check_scene = True
    frame_contract = FrameContract(
        min_frames=_LTX8_MIN_FRAMES,
        max_frames=_LTX8_MAX_FRAMES_DEFAULT,
        quantum=8,
        native_fps=25,
        allow_tail_trim=True,
        continuity=CONTINUITY_STRICT_FIRST_FRAME,
    )
    declared_isolation = _MC.ISOLATION_IN_PROCESS
    target_fps = 25

    _TERMINAL = "decode"

    # ---- weight tokens (fixed names; dmm._video.weights lists them) ----
    def _ckpt_name(self):
        return _LTX8_DEFAULT_CKPT

    def _t5_name(self):
        return _LTX8_DEFAULT_T5

    def _ckpt_path(self):
        """Resolved checkpoint path by the LOADER'S token, or ``None`` when it is
        absent everywhere (offline invariant -- no runtime fetch)."""
        return self._resolve_model_file_by_token(("checkpoints",),
                                                 self._ckpt_name())

    def _t5_path(self):
        return self._resolve_model_file_by_token(("text_encoders", "clip"),
                                                 self._t5_name())

    def _installed(self):
        return self._ckpt_path() is not None

    # ---- the frozen recipe, read in one place ----
    def _tiled_vae(self):
        return bool(LTX8_RECIPE["tiled_vae"])

    def _t5_device(self):
        """v3+ put the T5 on the GPU (``default``); Apple Silicon keeps the CPU
        until the lane is proven there."""
        frozen = str(LTX8_RECIPE["t5_device"])
        if frozen == "default" and _host_is_apple_silicon():
            return _LTX8_V3_APPLE_T5_DEVICE
        return frozen

    def _negative_prompt(self):
        return str(LTX8_RECIPE["negative"])

    def _compose_positive(self, request) -> str:
        get = request.get if isinstance(request, dict) else (
            lambda k, d=None: getattr(request, k, d))
        if not get("camera", True):
            return get("text_prompt")
        return "%s %s" % (get("text_prompt") or "A live view from a fixed public camera.", CAMERA_MOTION)

    def _negative_for(self, shot_negative):
        return shot_negative or self._negative_prompt()

    def _img_compression(self):
        return int(LTX8_RECIPE["img_compression"])

    def _tile_geometry(self, key):
        return int(LTX8_RECIPE[key])

    def _resolve_render_config(self):
        """The frozen recipe as the graph consumes it. No environment channel:
        a production render is submitted to an already-booted server, so a knob
        exported at launch cannot be what binds the work."""
        return {
            "steps": LTX8_RECIPE["steps"],
            "cfg": LTX8_RECIPE["cfg"],
            "max_shift": LTX8_RECIPE["max_shift"],
            "base_shift": LTX8_RECIPE["base_shift"],
            "terminal": LTX8_RECIPE["terminal"],
            "max_frames": _LTX8_MAX_FRAMES_DEFAULT,
            "sampler": LTX8_RECIPE["sampler"],
            "schedule": LTX8_RECIPE["schedule"],
            "img_compression": self._img_compression(),
            "end_guide": LTX8_RECIPE["end_guide"],
        }

    def _missing(self, what, token, sub):
        return EngineUnusable(
            self.name, self.family, EngineUsabilityReason.MISSING_MODEL,
            "%s %s %r not found in models/%s -- %s, or register the folder that "
            "holds it in extra_model_paths.yaml" % (self.name, what, token, sub,
                                                   PROVISION_HINT),
            kind="video")

    def _assert_checkpoint_integrity(self, ckpt):
        """Refuse a checkpoint under the 4 GiB floor: the only thing that tells
        the real 2B all-in-one apart from a truncated download."""
        try:
            size = os.path.getsize(ckpt)
        except OSError:
            size = 0
        if size < _LTX8_CKPT_MIN_BYTES:
            raise EngineUnusable(
                self.name, self.family, EngineUsabilityReason.MISSING_MODEL,
                "ltx_8gb checkpoint %r is only %d bytes (< %d floor) -- this is "
                "not the 0.9.8 distilled 2B all-in-one weight; %s"
                % (os.path.basename(ckpt or ""), size, _LTX8_CKPT_MIN_BYTES,
                   PROVISION_HINT), kind="video")

    def assert_usable(self, host_caps, profile, request_template=None):
        """ORDINARY preflight only: sage not patched, checkpoint present and over
        its floor, T5 present, node classes resolve. No VRAM gate, no fallback."""
        _MC.assert_sage_not_patched(self.name, self.family)
        ckpt = self._ckpt_path()
        if ckpt is None:
            raise self._missing("checkpoint", self._ckpt_name(), "checkpoints")
        self._assert_checkpoint_integrity(ckpt)
        if self._t5_path() is None:
            raise self._missing("text encoder (the 0.9.8 checkpoint carries none)",
                                self._t5_name(), "text_encoders")
        from . import wrapper_bridge as _wb
        mapping = _wb.node_class_mappings()
        missing = []
        for _logical, candidates in self._node_candidates().items():
            try:
                _wb.resolve_node_class(candidates, mapping)
            except Exception:  # noqa: BLE001 -- collect every missing class
                missing.append("/".join(candidates))
        if missing:
            raise EngineUnusable(
                self.name, self.family, EngineUsabilityReason.MISSING_MODEL,
                "%s missing required ComfyUI node class(es): %s (these ship "
                "with ComfyUI itself -- update ComfyUI)"
                % (self.name, ", ".join(missing)), kind="video")
        return self.name

    def _node_candidates(self):
        decode_cls = (("VAEDecodeTiled",) if self._tiled_vae() else ("VAEDecode",))
        preprocess = ({"preprocess": ("LTXVPreprocess",)}
                      if self._img_compression() > 0 else {})
        return {
            "ckpt": ("CheckpointLoaderSimple",),
            "clip": ("CLIPLoader",),
            "pos": ("CLIPTextEncode",),
            "neg": ("CLIPTextEncode",),
            "loadimage": ("LoadImage",),
            **preprocess,
            "modelsampling": ("ModelSamplingLTXV",),
            "img2vid": ("LTXVImgToVideo",),
            "endguide": ("LTXVAddGuide",),
            "cond": ("LTXVConditioning",),
            "sched": ("LTXVScheduler",),
            "sampler": ("KSamplerSelect",),
            "sample": ("SamplerCustom",),
            "cropguide": ("LTXVCropGuides",),
            "decode": decode_cls,
        }

    def _decode_inputs(self, W):
        """VAEDecode inputs; the tiled path adds the schema-verified tile/temporal
        knobs from the frozen recipe. All grounded vs the discovery /object_info."""
        base = {"samples": W("cropguide", 2), "vae": W("ckpt", 2)}
        if not self._tiled_vae():
            return base
        # The frozen geometry, env-overridable ONLY under the consent act, and
        # range-checked through the SAME helper as every other knob so a
        # mistyped value stops a sweep instead of being quietly replaced by the
        # default it was meant to be measured against.
        #
        # ``_tile_geometry`` is the ONE implementation (LANE 2): both this
        # decode and ``_recipe_departures`` (which reports what a sweep cell
        # actually decoded with) go through it, so no second copy can grow a
        # range check with the opposite failure mode.
        _i = self._tile_geometry
        base.update({
            "tile_size": _i("vae_tile"),
            "overlap": _i("vae_overlap"),
            "temporal_size": _i("vae_temporal"),
            "temporal_overlap": _i("vae_temporal_overlap"),
        })
        return base

    def _build_graph(self, request, image_name, plan, length, width, height,
                     external_results=None):
        """The declarative LTX 0.9.8 distilled I2V graph (wrapper_bridge.run_graph
        format). The 0.9.8 all-in-one gives MODEL(0)+embedded VAE(2); the T5 is the
        separate CLIPLoader (device cpu on the 8GB tier).

        ``external_results`` names the ids the CALLER already produced and owns
        for the whole beat (B1b: ``prepare()`` loads the checkpoint once). Those
        node DEFINITIONS are omitted while every wire that reads them stays --
        the executor resolves them from the caller's handles instead. Omitting
        rather than leaving them is not an optimisation: ``run_graph`` REFUSES a
        graph that also defines an id the caller supplied, because then two
        parties claim to produce one output.

        Conditional on purpose. A caller that prepared nothing -- the
        single-clip path, which is what production runs today, and every
        sibling test that hand-builds ``prepared={"patchers": []}`` -- gets the
        loader nodes exactly as before."""
        from . import wrapper_bridge as _wb
        W = _wb.Wire
        get = request.get if isinstance(request, dict) else (
            lambda k, d=None: getattr(request, k, d))
        cfg = self._resolve_render_config()
        # MOTION BAKED IN (2026-08-27): no damping instruction (the 2026-08-17
        # kinetic amendment). This lane speaks the LTX prompt dialect, so: a
        # named action, and the light kept because this lane's prompt carries
        # its own look.
        # `_compose_positive` is the seam a sibling (razzle_ltx_8gb) overrides;
        # a local variable here would make that override impossible.
        positive = self._compose_positive(request)
        negative = self._negative_for(get("negative_prompt"))
        still = W("preprocess", 0) if cfg["img_compression"] > 0 else W("loadimage", 0)
        graph = {
            "ckpt": {"class": "ckpt", "inputs": {"ckpt_name": self._ckpt_name()}},
            "clip": {"class": "clip",
                     "inputs": {"clip_name": self._t5_name(), "type": "ltxv",
                                "device": self._t5_device()}},
            "pos": {"class": "pos",
                    "inputs": {"text": positive, "clip": W("clip", 0)}},
            "neg": {"class": "neg",
                    "inputs": {"text": negative, "clip": W("clip", 0)}},
            "loadimage": {"class": "loadimage", "inputs": {"image": image_name}},
            "modelsampling": {"class": "modelsampling",
                              "inputs": {"model": W("ckpt", 0),
                                         "max_shift": cfg["max_shift"],
                                         "base_shift": cfg["base_shift"]}},
            "img2vid": {"class": "img2vid",
                        "inputs": {"positive": W("pos", 0), "negative": W("neg", 0),
                                   "vae": W("ckpt", 2),
                                   "image": still,
                                   "width": int(width), "height": int(height),
                                   "length": int(length), "batch_size": 1,
                                   "strength": 1.0}},
            "endguide": {"class": "endguide",
                         "inputs": {"positive": W("img2vid", 0), "negative": W("img2vid", 1),
                                    "vae": W("ckpt", 2), "latent": W("img2vid", 2), "image": still,
                                    "frame_idx": -1, "strength": cfg["end_guide"]}},
            "cond": {"class": "cond",
                     "inputs": {"positive": W("endguide", 0),
                                "negative": W("endguide", 1),
                                "frame_rate": float(self.target_fps)}},
            "sched": {"class": "sched",
                      "inputs": {"steps": cfg["steps"], "max_shift": cfg["max_shift"],
                                 "base_shift": cfg["base_shift"], "stretch": True,
                                 "terminal": cfg["terminal"],
                                 "latent": W("img2vid", 2)}},
            "sampler": {"class": "sampler",
                        "inputs": {"sampler_name": cfg["sampler"]}},
            "sample": {"class": "sample",
                       "inputs": {"model": W("modelsampling", 0), "add_noise": True,
                                  "noise_seed": int(plan.get("seed", 0)),
                                  "cfg": cfg["cfg"], "positive": W("cond", 0),
                                  "negative": W("cond", 1), "sampler": W("sampler", 0),
                                  "sigmas": W("sched", 0),
                                  "latent_image": W("endguide", 2)}},
            "cropguide": {"class": "cropguide",
                          "inputs": {"positive": W("endguide", 0), "negative": W("endguide", 1),
                                     "latent": W("sample", 0)}},
            "decode": {"class": "decode", "inputs": self._decode_inputs(W)},
        }
        # LTXVPreprocess gives the still a video frame's compression before it
        # pins frame 0, as the canonical graph does (v4). v5 sets 0, which
        # leaves the node out: measured, it softened every frame by about a
        # third (see LTX8_RECIPE_V5).
        if cfg["img_compression"] > 0:
            graph["preprocess"] = {
                "class": "preprocess",
                "inputs": {"image": W("loadimage", 0),
                           "img_compression": int(cfg["img_compression"])}}
        # The distilled schedule (v4; a measurement arm since v5) is not built
        # by a node -- the caller hands the sampler its SIGMAS as the ``sched``
        # result (``_schedule_results``), so ``LTXVScheduler`` leaves the graph
        # with the other supplied ids. Under v5 nothing is supplied and the
        # scheduler node builds them, as in v1-v3.
        for nid in set(external_results or ()):
            graph.pop(nid, None)
        return graph

    def _schedule_results(self, knobs):
        """The ``sched`` result for a fixed schedule, or ``{}`` when
        ``LTXVScheduler`` builds it. A SIGMAS tensor handed to the executor like
        the prepared checkpoint, so the lane needs no sigma-list node and runs on
        any ComfyUI that has the LTX core nodes."""
        if knobs["schedule"] != _SCHEDULE_DISTILLED:
            return {}
        import torch  # lazy: module scope stays cold-import clean (V-12)
        return {"sched": (torch.tensor(LTX8_DISTILLED_SIGMAS,
                                       dtype=torch.float32),)}

    # ---- residency ----
    def load(self):
        """Fail CLOSED until installed, then resolve the installed ComfyUI node
        classes (0.9.8 core LTX nodes). Resolves CLASSES only -- no weights. The
        checkpoint loads in :meth:`prepare` (once per run); the T5 loads when its
        ``CLIPLoader`` executes inside a clip's graph, which happens only when
        that clip's text is not already encoded (the conditioning cache above
        :meth:`render_clip`)."""
        if not self._installed():
            raise self._missing("checkpoint", self._ckpt_name(), "checkpoints")
        from . import wrapper_bridge as _wb
        self._classes = _wb.resolve_graph_classes(self._node_candidates())
        self._loaded = True

    def prepare(self, host_caps, profile, session_ctx):
        """Load the CHECKPOINT ONCE PER RUN instead of once per clip.

        A LOADER-ONLY mini-graph runs here and its results become
        ``prepared["external_results"]``, which ``render_clip`` forwards and
        ``_build_graph`` omits the definition for.

        THE CHECKPOINT ONLY. The T5 ``CLIPLoader`` stays in the clip graph:
        hoisting it would pin ~9 GB of ``t5xxl_fp16`` for the whole run. Its
        reload is answered by the conditioning cache instead.

        ORDER MATTERS:

        1. Check the checkpoint's presence and SIZE **before**
           ``super().prepare()``, so a bad checkpoint is refused BEFORE the
           cross-process GPU lease is taken (a raise after the lease strands it
           for the life of the server).
        2. ``super().prepare()`` takes the lease.
        3. Execute the mini-graph, registering each detachable handle through
           ``on_result`` as it lands, so a failure mid-hoist still has an owner
           for everything already loaded.
        4. On ANY failure, tear down what we took and re-raise.
        """
        from . import wrapper_bridge as _wb
        ckpt = self._ckpt_path()
        if ckpt is None:
            raise self._missing("checkpoint", self._ckpt_name(), "checkpoints")
        self._assert_checkpoint_integrity(ckpt)
        prepared = super().prepare(host_caps, profile, session_ctx)
        try:
            classes = getattr(self, "_classes", None) \
                or _wb.resolve_graph_classes(self._node_candidates())
            bucket = prepared.setdefault("patchers", self._patchers)
            seen = {id(p) for p in bucket}

            def _register(nid, out):
                """Take ownership the moment a handle exists. SLOT 0 ONLY: the
                MODEL is the ``ModelPatcher`` ``_detach_patchers`` can unwind."""
                model = out[0] if out else None
                if (model is not None and id(model) not in seen
                        and callable(getattr(model, "detach", None))):
                    bucket.append(model)
                    seen.add(id(model))

            results = _wb.run_graph(
                {"ckpt": {"class": "ckpt",
                          "inputs": {"ckpt_name": self._ckpt_name()}}},
                classes, on_result=_register)
            out = results.get("ckpt") or ()
            if len(out) < 3:
                raise _wb.GraphExecutionError(
                    "ltx_8gb hoisted checkpoint %r returned %d output(s); the "
                    "0.9.8 all-in-one must give MODEL(0), CLIP(1) and the "
                    "embedded VAE(2) -- the clip graph wires slot 2"
                    % (self._ckpt_name(), len(out)))
            prepared["external_results"] = results
        except BaseException:
            try:
                self.teardown(prepared)
            except BaseException:          # noqa: BLE001 -- never mask the cause
                pass
            raise
        return prepared

    def teardown(self, prepared):
        """Drop the beat-scoped handles BEFORE delegating, then the base runs.

        ``prepared["external_results"]`` holds strong references to the hoisted
        MODEL and to the checkpoint's embedded VAE. The base teardown detaches
        the patchers, unloads, releases the lease and then waits for
        machine-wide VRAM to settle -- and every one of those steps would run
        with this dict still pinning the very tensors it is trying to reclaim,
        so the stability wait would be watching its own referent. Clearing
        first costs nothing.

        Scope, so this is not read as more than it is: the DETACH covers the
        MODEL patcher, which is what the harvest registers. The embedded VAE at
        slot 2 has never been handed to ``_detach_patchers`` -- not here and
        not in any sibling adapter -- so clearing this dict drops its last
        reference from the beat rather than reclaiming it explicitly. That gap
        is family-wide and pre-dates the hoist (which, if anything, shrinks it:
        one VAE load per beat instead of one per segment). Separate ticket.

        Never raises out of teardown (it is a finally-path)."""
        if isinstance(prepared, dict):
            prepared.pop("external_results", None)
        return super().teardown(prepared)

    # ---- the conditioning cache (2026-09-26) ----
    #
    # THE DEFECT, MEASURED LIVE (TEST_WAVE B4, the 4060, 2026-09-26): the
    # segment graph loads ``t5xxl_fp16`` (~9.8 GB, CPU) through its own
    # ``CLIPLoader`` on EVERY segment, and ``free_after_use`` drops it once the
    # two encodes have run. Free RAM saw-toothed between ~0.4 and ~20 GB on a
    # 32 GB box, one tooth per segment; a 16 GB-RAM box would page.
    #
    # WHY THE ENCODES AND NOT THE ENCODER. Every segment of a beat is built
    # from the same shot, and nothing segment-specific enters either prompt
    # text (``render_driver``: ``segment_index`` moves the audio window, the
    # still, the frame count and the seed -- never the text). So the second
    # and later segments of a beat ask for conditioning this engine already
    # made. Keeping the T5 itself resident was the other answer and a design
    # contrarian refuted it: on a Mac the frozen ``cpu`` device IS the GPU's
    # memory, so the T5 would sit beside the checkpoint through every sampler
    # step, and on a CUDA box it is 9.8 GB the sampler's memory-mapped weights
    # then compete with. Cached conditioning is a few MB, and the T5 still
    # leaves before the sampler runs, exactly as before.
    #
    # WHAT IS STILL LOADED PER BEAT: a new beat is a new positive, so its first
    # segment loads the T5 once. The saw-tooth goes from one tooth per segment
    # to one per beat.
    #
    # NOT A RECIPE CHANGE: the same loader, text, device and encode produce
    # the conditioning; a HIT hands out the encode an earlier segment made
    # from the identical text with the identical T5 file.
    #: Per-instance ``OrderedDict`` of ``(t5 key, text) -> CLIPTextEncode
    #: output``, created on the first publish. Class-level ``None`` so the
    #: registry's zero-arg construction stays cheap; every write assigns on the
    #: INSTANCE, so the razzle subclass keeps a cache of its own.
    _conditioning_cache = None
    #: The shipped ``/otr/video_render_*`` routes run in daemon threads, so the
    #: read-modify-write below is locked. Class-level: one engine instance each.
    _conditioning_lock = threading.Lock()

    def _conditioning_cache_key(self):
        """Identity of the T5 that WOULD encode, or ``None`` to force a miss.

        The same shape as ``eng_ltx25._encoder_cache_key``: real path, device
        and inode, size and mtime, the loader token, the clip type and the T5
        device -- so a swapped symlink, a rebuilt file or a device flip is a
        miss. NEVER RAISES: the usability verdicts belong to
        ``assert_usable``. Here an
        unresolvable T5 is the absence of an identity, answered with a miss.
        """
        try:
            path = self._t5_path()
            device = self._t5_device()
        except Exception:  # noqa: BLE001 -- the usability checks own the refusal
            return None
        if not path:
            return None
        try:
            st = os.stat(path)
        except OSError:
            return None
        return (os.path.realpath(path), st.st_dev, st.st_ino, st.st_size,
                st.st_mtime_ns, self._t5_name(), "ltxv", device)

    def _apply_conditioning_cache(self, graph, external):
        """Swap cached encodes into ``graph``; return ``(external, key, texts)``.

        ``texts`` are read OFF THE GRAPH (the literal strings the encode nodes
        would receive), so the cache can never key on a text the graph did not
        ask for -- including the razzle subclass's own positive. A HIT removes
        that encode node and hands its output in as an external; when no node
        still reads the T5 loader, the loader node goes too, and that is the
        load this cache exists to skip. The caller's ``external`` dict (the
        beat-scoped checkpoint from :meth:`prepare`) is never mutated; the
        merged dict is new, and ``None`` when empty so an unprepared miss calls
        the executor exactly as before.
        """
        texts = {role: graph[role]["inputs"].get("text")
                 for role in ("pos", "neg") if role in graph}
        hits = set()
        key = None
        if not _conditioning_cache_enabled():
            # OFF MEANS THE MEMORY GOES, not that reads stop: a switch flipped
            # in a long-running server must not leave encodes held from before.
            with type(self)._conditioning_lock:
                self._conditioning_cache = None
        else:
            key = self._conditioning_cache_key()
        merged = dict(external or {})
        if key is not None:
            with type(self)._conditioning_lock:
                cache = self._conditioning_cache
                for role, text in texts.items():
                    hit = cache.get((key, text)) if cache else None
                    if hit is not None:
                        cache.move_to_end((key, text))
                        merged[role] = _MC.copy_conditioning(hit)
                        graph.pop(role, None)
                        hits.add(role)
        if hits:
            from . import wrapper_bridge as _wb
            # ``_iter_wires`` is the executor's own walk (it recurses into
            # list / dict inputs), so "nothing reads the loader" means what
            # the executor would mean by it.
            if not any(wire.src == "clip"
                       for node in graph.values()
                       for value in (node.get("inputs") or {}).values()
                       for wire in _wb._iter_wires(value)):
                graph.pop("clip", None)
        _LOG.info(
            "[DMM video] ltx_8gb conditioning cache: positive %s, negative %s; "
            "T5 %s", "HIT" if "pos" in hits else "MISS",
            "HIT" if "neg" in hits else "MISS",
            "loads this segment" if "clip" in graph else "NOT loaded")
        return (merged or None), key, texts

    def _publish_conditioning(self, key, texts, harvested):
        """Keep what this segment encoded. Called only after the graph RAN.

        Not from inside ``on_result``: that would commit encodes from a graph
        that then died. Entries made by a different T5 (the key moved) are
        dropped here rather than left to age out, and the cache is bounded by
        ``_CONDITIONING_CACHE_MAX``, least recently used first.
        """
        if key is None or not harvested:
            return
        with type(self)._conditioning_lock:
            cache = self._conditioning_cache
            if cache is None:
                cache = self._conditioning_cache = OrderedDict()
            for stale in [k for k in cache if k[0] != key]:
                del cache[stale]
            for role, out in harvested.items():
                text = texts.get(role)
                if text is None or out is None:
                    continue
                cache[(key, text)] = out
                cache.move_to_end((key, text))
            while len(cache) > _CONDITIONING_CACHE_MAX:
                cache.popitem(last=False)

    def render_clip(self, request, prepared):
        """Drive ONE image->video clip via the in-process LTX 0.9.8 graph: stage the
        init image (no silent stretch, N9), execute the graph, encode the decoded
        IMAGE batch to a SILENT bt709 clip (V-1), CLIP-FILL to the beat window,
        retain the MODEL patcher for V-4 teardown, and thread the measured VRAM peak
        into the recipe receipt. M7 ffprobe-proves the silent-clip contract.

        ``prepared["external_results"]`` (B1b) carries the beat-scoped handles
        :meth:`prepare` loaded. They are forwarded to the executor and their
        node definitions are omitted from the graph. A caller that prepared
        nothing renders exactly as before -- the single-clip path, which is
        what production runs today, and every sibling test that hand-builds
        ``prepared={"patchers": []}``.

        The per-render patcher harvest below deliberately still names ``ckpt``.
        It is a no-op on the hoisted path (``prepare`` already put that handle
        in the SAME bucket, so the id-dedupe skips it) and it is load-bearing
        on the unprepared one, where the checkpoint is still loaded here and
        nothing else would ever hand it to teardown."""
        from . import wrapper_bridge as _wb
        from ._tmp import otr_engine_tmp_mp4
        plan = self._build_render_request(request)            # pure, CPU-tested
        if not plan["init_image"]:
            raise _wb.GraphExecutionError(
                "ltx_8gb requires init_image (got %r)" % plan["init_image"])
        classes = getattr(self, "_classes", None) \
            or _wb.resolve_graph_classes(self._node_candidates())
        # THE LENGTH IS DECIDED BEFORE ANYTHING IS STAGED (B4). The refusal
        # below must not come after an init image has been written or a graph
        # built, and it must never come after the GPU work -- a request this
        # adapter cannot render is knowable from pure numbers.
        target_frames = int(plan.get("target_frame_count") or 0)
        # Resolved ONCE and reused by the receipt stamp at the end of this
        # method. Not an optimisation: on a measurement leg every resolve emits
        # the "honouring X from the environment" warning, and a sweep's log is
        # the evidence the sweep exists to produce -- the same line three times
        # per clip is a line the operator stops reading.
        knobs = self._resolve_render_config()
        cap = knobs["max_frames"]
        contract = self.frame_contract
        rung = contract.smallest_legal_at_least(target_frames)
        if rung is None or rung > cap:
            raise _wb.GraphExecutionError(
                "ltx_8gb was asked for %d frame(s); the shortest legal render "
                "that covers it is %s and this engine may render at most %d. "
                "NO FALLBACK -- a short render padded back up to the ask is not "
                "a render of the ask." % (target_frames, rung, cap))
        width, height = self._dims(request)
        image_name = self._materialize_init_image(
            request, plan["init_image"], width, height)
        length = rung
        ext = (prepared or {}).get("external_results") \
            if isinstance(prepared, dict) else None
        schedule = self._schedule_results(knobs)
        if schedule:
            # A NEW dict: ``prepared["external_results"]`` is beat-scoped and
            # shared by every segment, and must keep describing only what
            # ``prepare()`` loaded.
            ext = dict(ext or {}, **schedule)
        graph = self._build_graph(request, image_name, plan, length, width, height,
                                  external_results=ext)
        ext, cond_key, cond_texts = self._apply_conditioning_cache(graph, ext)
        #: The encodes this segment actually made, caught as they land:
        #: ``free_after_use`` drops ``pos``/``neg`` once ``img2vid`` has read
        #: them, so this is the only moment to hold them.
        harvested = {}

        def _harvest(node_id, out):
            if node_id in ("pos", "neg"):
                harvested[node_id] = out

        # free_after_use: the T5 text-encode frees before the sampler (and on a
        # conditioning HIT the T5 loader is not in the graph at all); the
        # checkpoint (MODEL + embedded VAE) + the model-sampling patch + the
        # terminal are kept. The NVML peak probe spans the whole render window
        # (telemetry only -- no ceiling enforcement; the operator's tier JSON
        # owns the OOM budget).
        probe = _MC.VramPeakProbe(interval_s=0.1).start()
        try:
            results = _wb.run_graph(
                graph, classes, free_after_use=True,
                external_results=ext, on_result=_harvest,
                keep={"ckpt", "modelsampling", self._TERMINAL})
            images = results[self._TERMINAL][0]               # VAEDecode IMAGE batch
        finally:
            render_peak = probe.stop()
        self._publish_conditioning(cond_key, cond_texts, harvested)
        bucket = prepared.setdefault("patchers", self._patchers) \
            if isinstance(prepared, dict) else self._patchers
        seen = {id(p) for p in bucket}
        for nid in ("modelsampling", "ckpt"):
            out = results.get(nid)
            if not out:
                continue
            model = out[0]
            if id(model) not in seen and callable(getattr(model, "detach", None)):
                bucket.append(model)
                seen.add(id(model))
        frames = _wb.images_to_uint8(images)
        # NO PING-PONG: a short render is never mirror-extended up to the ask.
        # That would let a render the engine could not actually deliver PASS the
        # plan-vs-output count gate (``render_driver``'s ``got !=
        # segment.render_frames``) wearing the right number: part real motion,
        # part mirrored frames, and on this lane -- which declares
        # ``strict_first_frame`` -- the next chained segment would begin on a
        # MIRRORED tail frame. So these two invariants stand.
        #
        # 1. THE PIPELINE INVARIANT. The graph was asked for exactly ``length``
        #    frames, so anything else is an under-delivery, whatever the reason
        #    (not just a cap disagreement). Padding it would send a short
        #    clip on to the composite, which loop-fills it with the warning
        #    suppressed -- trading a logged mirror for a silent jump-cut repeat.
        n_native = len(frames)
        if n_native != length:
            raise _wb.GraphExecutionError(
                "ltx_8gb asked its graph for %d frame(s) and decoded %d. NO "
                "FALLBACK -- padding the difference is how a render that did "
                "not happen gets counted as one." % (length, n_native))
        # 2. THE TAIL TRIM, in REAL frames. When the ask is off the 8n+1 grid
        #    the engine renders the next legal rung UP and drops the excess,
        #    which is what ``allow_tail_trim`` in its own contract declares.
        #    Every frame delivered is a rendered frame in order -- no mirror,
        #    no loop, no held frame. A target below the declared minimum is
        #    left alone: the contract says 9 is the shortest thing this adapter
        #    renders, and cutting below it would be inventing a length the
        #    declaration forbids.
        if length > target_frames >= int(contract.min_frames):
            frames = frames[:target_frames]
            _LOG.info(
                "[DMM video] ltx_8gb tail trim: rendered %d real frame(s) "
                "(nearest legal rung at or above the %d-frame ask) and kept "
                "%d @ %dx%d",
                length, target_frames, len(frames), width, height)
        out_path = otr_engine_tmp_mp4("dmm_ltx_8gb_")
        path, n = _wb.encode_frames_to_silent_mp4(frames, out_path, self.target_fps)
        # M7: PROVE the silent-clip color/stream contract on the emitted mp4.
        validate_silent_clip_contract(ffprobe_clip_fields(path), self.target_fps)
        _LOG.info("[DMM video] ltx_8gb VRAM render-phase peak %s MB @ %dx%d len=%d",
                  int(render_peak) if render_peak is not None else "unknown",
                  width, height, n)
        # `native_frame_count` / `extension_mode` (2026-08-06). This adapter is
        # in ``frame_contract.PLANNING_CAP_ENGINES`` -- it is listed there
        # SPECIFICALLY so its beats are split into real segments -- and it was
        # the one coverage planner that answered neither question, so every
        # multi-segment ltx_8gb beat tripped the W5 grader's "declares no
        # extension_mode" branch. The number was already computed above and
        # already LOGGED at the tail trim; it was simply never stamped, which is
        # the PBUG-20260805-04 shape (a consumer armed against a producer that
        # never fires).
        #
        # EMITTED scope, not decoded scope: the count is ``n``, what this clip
        # actually carries, NOT the pre-trim ``n_native``. The whole point of
        # the field is that ``frame_count - native_frame_count`` is the number
        # of MANUFACTURED frames, and a decoded-scope count would make that gap
        # negative on every off-grid ask. Every frame this adapter delivers is a
        # rendered frame in order (see the tail-trim note above), so the honest
        # answer is that all of them are native and nothing was extended.
        return {"out_path": path, "frame_count": n,
                "vram_peak_mb": render_peak,
                "recipe": RECIPE_LTX8_I2V,
                "native_frame_count": n,
                "extension_mode": "none",
                "render_canvas": "%dx%d" % (int(width), int(height))}

    def canonicalize(self, raw, request, profile):
        return self._clip_from_raw(raw, request)

    def _clip_from_raw(self, raw, request):
        """The self-declared silent CanonicalClip dict canonicalize() returns
        (bt709 / yuv420p; frame_count is the integer timing authority). At parity
        with wan/ltx PLUS the S-B/E5 recipe-receipt keys the render batch reads via
        clip.get(...) -- recipe / render_canvas / vram_peak_mb (render_driver.py:
        2817-2824). NO CanonicalClip schema change (the returned dict is consumed as
        a plain dict, not through the extra='forbid' model)."""
        get = request.get if isinstance(request, dict) else (
            lambda k, d=None: getattr(request, k, d))
        raw = raw or {}
        return {
            "clip_id": get("shot_id") or get("request_id") or ("%s_clip" % self.name),
            "type": "video", "path": raw.get("out_path", ""),
            "container": "mp4", "codec": "h264", "pixel_format": "yuv420p",
            "fps": int(self.target_fps),
            "frame_count": int(raw.get("frame_count", 0) or 0),
            "has_audio": False,            # silent by contract, proved by ffprobe
            "color_primaries": "bt709", "transfer": "bt709", "matrix": "bt709",
            "engine_id": self.name, "family": self.family,
            # PASS-PM: the REAL render-window NVML peak (None off the GPU box).
            "vram_peak_mb": raw.get("vram_peak_mb"),
            # S-B/E5 recipe receipt (None for a raw that did not carry it).
            "recipe": raw.get("recipe"),
            # The extension receipts (2026-08-06). This is the SECOND producer
            # seam: a field the engine returns and this method drops is a field
            # the grader never sees, and this adapter does NOT share
            # ``wan_shared``'s ``_clip_from_raw`` passthrough (unlike
            # ``eng_minimax_h3``) -- it has its own, right here, which is
            # exactly why the receipt went missing on this lane and nowhere
            # else.
            "native_frame_count": raw.get("native_frame_count"),
            "extension_mode": raw.get("extension_mode"),
            "render_canvas": raw.get("render_canvas"),
        }


__all__ = ["Ltx8gbEngine", "LTX8_RECIPE", "RECIPE_LTX8_I2V"]
