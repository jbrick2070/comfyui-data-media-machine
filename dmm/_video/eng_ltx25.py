# Copied from ComfyUI-OldTimeRadio nodes/_otr_video_engines/eng_ltx25.py at OTR commit b6d272690984006dfaf44fa4ed09083434b81ee1 (2026-12-19).
# Changes for DMM: silent lane only (foley, mime, audio-in, cast/role/still-plan/ledger, prompt composers, registry, session identity and filename env pins removed); adds a silent 24 GB int8 class; the encoder-cache switch is DMM_LTX25_ENCODER_CACHE; decode-only peak reset dropped so the caller can read the whole-shot peak; imports point at dmm._shared.
"""LTX 2.5 Distilled -- the silent image-to-video lane DMM renders with.

ONE graph. The shot's still drives a 97-frame first stage at 832x480, the HQ
stage doubles that latent and re-anchors the same still, and the only picture
decode is 1664x960.

EVERY LANE HERE LOADS NATIVE SAFETENSORS THROUGH STOCK ComfyUI LOADERS
(``UNETLoader`` / ``CLIPLoader``). There is no third-party node dependency and no
gated weight: the DiT and the Gemma-4 12B text encoder come from
joeygambino/LTX-2.5-Quantized, which serves them anonymously.

The model's audio side is DISCARDED at ``LTXVSeparateAVLatent`` -- the lane
never resolves ``LTXVAudioVAEDecode`` at all -- so the clip is silent, and the
emitted file is PROVED silent by ffprobe rather than declared so.

Two weight tiers share the graph: 16 GB loads the mix4x8 DiT
(:class:`Ltx25VideoEngine`), 24 GB loads the int8 DiT
(:class:`Ltx25Video24gbEngine`).

THE RECIPE IS NOT ON THE TABLE. Every number comes from :mod:`ltx25_recipe`,
which transcribes the lab's locked graph. No bigger canvas, no more frames, no
CFG tuning. If a value here turns out to be wrong that is a finding to REPORT,
not a knob to turn.

Cold-import clean: module scope imports only stdlib plus the dep-free shared
helpers. torch and every LTX node class are resolved LAZILY inside ``load`` /
``render_clip``. There are NO module-scope numeric env reads. UTF-8, no BOM,
ASCII-only source.
"""
from __future__ import annotations

import logging
import os
import threading
import time

from .._shared import env as otr_env
from . import motion_common as _MC
from . import ltx25_recipe as R
from .errors import PROVISION_HINT, EngineUnusable, EngineUsabilityReason
from .frame_contract import CONTINUITY_STRICT_FIRST_FRAME, FrameContract
from .wan_shared import ffprobe_clip_fields, validate_silent_clip_contract

_LOG = logging.getLogger("DMM.eng_ltx25")

#: The LTX 2.5 weights, by hardware tier. Sizes and the tier
#: notes are the PUBLISHER'S OWN, from joeygambino/LTX-2.5-Quantized's
#: MANIFEST.json, which also carries a sha256 per file:
#:
#:   comfy-w4a8      12.52 GB  "16 GB, no custom node"
#:#:   comfy-fp8_e4m3fn 21.48 GB "24 GB+, widest GPU support"
#:   gemma4 w4a8     10.60 GB  text encoder, 4-bit
#:
#: They are quantisations of the Lightricks bf16 originals, served ungated
#: (verified HTTP 206 anonymously) -- the official repo is gated and needs a
#: token, which is why the mirror is named here.
#: THE 16 GB WEIGHT WAS CHOSEN BY A FOUR-WAY BAKE-OFF, not by file size.
#: One RTX 5080 Laptop, one still, one seed, the full two-stage lane with the
#: decode eviction in place -- the only variable being the DiT:
#:
#:   mix4x8-13.8GB   205.3 s   12.86 GB   quant_format "mixed:w4a8+int8"
#:   w4a8            210.3 s   11.66 GB   quant_format "asym_w4a8_int8"
#:   nvfp4           250.8 s   12.64 GB   BLACKWELL ONLY -- and the slowest
#:
#: mix4x8 IS w4a8 with 386 layers promoted to int8 -- read off the headers,
#: which carry `quant_mixed_hi_layers: 386` on the one and nothing on the
#: other. So it is not a speed-versus-precision trade: the same format family,
#: strictly more precision, and it happened to be fastest too. The 1.2 GB it
#: costs over w4a8 does not matter now that `_make_room_for_decode` evicts
#: first (the DiT no longer has to share the card with the decode).
LTX25_NATIVE_DIT_16GB = "LTX25-distilled-DiT-comfy-mix4x8-13.8GB.safetensors"
#: 24 GB, ANY modern NVIDIA: int8. NOT fp8_e4m3fn -- the publisher's own
#: MANIFEST.json still advertises
#: ``LTX25-distilled-DiT-comfy-fp8_e4m3fn.safetensors`` at 21.48 GB, noted
#: "24 GB+, widest GPU support", with a sha256 -- and the repository does not
#: contain it. A stat returns exists=false and a find for ``*fp8*`` returns
#: nothing. The lineup was revised (fp8 dropped; int8 and two mix4x8 builds
#: added) and the manifest was never updated, so a pin built from it points at
#: a file nobody can download.
#:
#: int8, AND IT WAS PICKED BY RUNNING IT, not by arithmetic.
#:
#: MEASURED on a rented RTX 4090 (24,564 MiB, Ada, clean box, nothing else on
#: the card), one 97-frame clip through this lane's own graph:
#:
#:      int8         20.03 GB file   peak 23.5 GB   101.3 s   renders
#:      mix4x8-17GB  15.84 GB file   peak 23.1 GB   168.7 s   renders
#:
#: int8 fits with ~0.5 GB to spare and is 40% FASTER, which the static model
#: got backwards in both direction and magnitude -- ComfyUI sizes residency
#: against the card it finds, so weights-plus-activations arithmetic
#: systematically over-predicts. The foley decodes and muxes (3.88 s, 48 kHz
#: stereo AAC) and the operator judged the result good.
#:
#: It is also the PORTABLE choice, which decides the tier on its own: nvfp4 is
#: Blackwell-only, while INT8 tensor cores have shipped since Turing, so this
#: one file serves Ada, Ampere and Blackwell alike. And at 8 bits against
#: nvfp4's 4 it is the higher-precision weight -- the size IS the precision.
LTX25_NATIVE_DIT_WIDE = "LTX25-distilled-DiT-comfy-int8.safetensors"
LTX25_NATIVE_TEXT_ENCODER = "gemma4-12b-ltx25-comfy-w4a8.safetensors"

# ---------------------------------------------------------------------------
# Weight resolution (G1). Every artifact resolves through ComfyUI's
# ``folder_paths`` so ``extra_model_paths.yaml`` is honoured -- never a bare
# os.path.exists on a hardcoded default, which is the defect G1.1 exists for and
# the one that shipped ``wan_i2v`` dead (lesson L1).
# ---------------------------------------------------------------------------

#: Byte floors. A truncated or wrong-name fetch is NAMED here rather than traced
#: out of a loader. Set well under the real artifacts on this box (10.7 GiB DiT,
#: 8.9 GiB encoder, 1.37 GiB video VAE, 348 MiB audio VAE) so a legitimate
#: re-quant does not trip them, but far above any HTML error page or LFS pointer.
_GiB = 1024 ** 3
_FLOOR_DIT = 6 * _GiB
_FLOOR_TEXT_ENCODER = 4 * _GiB
_FLOOR_VIDEO_VAE = int(0.5 * _GiB)
_FLOOR_AUDIO_VAE = int(0.1 * _GiB)
_FLOOR_UPSCALER = int(0.5 * _GiB)

#: Kill switch for the episode-scoped encoder residency below. It is an
#: opt-OUT flag, so the parse is the MIRROR of the ``voice_cast_mode`` opt-IN
#: parse and the reasoning is inverted with it: that one had to reject ``""``
#: and ``"false"`` as ENABLED once its default flipped, whereas here an unset
#: or empty value correctly means "keep the default", and only an explicit
#: disable token turns the cache off.
_ENCODER_CACHE_ENV = "DMM_LTX25_ENCODER_CACHE"
_CACHE_DISABLE_TOKENS = frozenset({"0", "false", "no", "off"})


def _encoder_cache_enabled():
    """ON unless explicitly disabled. Unset and empty both keep the default."""
    return (otr_env.get(_ENCODER_CACHE_ENV, "") or "").strip().lower() \
        not in _CACHE_DISABLE_TOKENS


#: Alias of ``motion_common.copy_conditioning`` (the 8 GB LTX lane reuses
#: conditioning too); the name stays for this module's encoder cache and its
#: tests.
_copy_conditioning = _MC.copy_conditioning

def _resolve(folder, name):
    """Resolve a model filename to a full path via ComfyUI ``folder_paths``.

    Honours ``extra_model_paths.yaml``, which matters concretely here: the LTX
    2.5 DiT lives in ``diffusion_models/`` on this box while the loader node
    asks for the ``unet`` folder key. ComfyUI's ``map_legacy`` aliases ``unet``
    to ``diffusion_models`` and the dev box's headless yaml maps that key at
    BOTH ``<models root>/diffusion_models`` and ``<models root>/unet``, so
    the lookup succeeds -- but only THROUGH folder_paths. A hand-built path
    would miss it.

    The join fallback exists only for the headless / CPU existence check where
    no folder_paths is registered; it is best-effort by design and never the
    production path.
    """
    if not name:
        return ""
    try:
        import folder_paths  # type: ignore
        p = folder_paths.get_full_path(folder, name)
        if p:
            return p
    except Exception:  # noqa: BLE001 - headless/CPU: fall through to the join
        pass
    here = os.path.abspath(__file__)
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.dirname(os.path.dirname(here))))), "models", folder, name)


#: The audited nodes, in execution order, for each graph shape. The two-stage
#: graph proves the latent upscale, the refinement sampler and the 1664x960
#: decode; the single-stage 8 GB graph proves the one sampler and the 832x480
#: decode it feeds directly.
_TWO_STAGE_AUDIT = (
    ("latent_upscale", "LTXVLatentUpsampler"),
    ("refine_sampler", "SamplerCustomAdvanced"),
    ("decode", "VAEDecodeTiled"),
)
_SINGLE_STAGE_AUDIT = (
    ("sampler", "SamplerCustomAdvanced"),
    ("decode", "VAEDecodeTiled"),
)


def _assert_two_stage_execution(records, frame_count, *, single_stage=False):
    """Require executor-owned proof of what actually ran, in order, and the
    decode canvas that graph shape promises: 1664x960 after the latent upscale
    and refinement sampler, or 832x480 straight off the one sampler on the
    single-stage 8 GB lanes. It fails closed if a node is missing or the
    decode canvas is wrong; loosening it to "any shape" would make it unable
    to catch a silent geometry change, which is the one thing this check is
    for.
    """
    expected = _SINGLE_STAGE_AUDIT if single_stage else _TWO_STAGE_AUDIT
    if not isinstance(records, list) or len(records) != len(expected):
        raise RuntimeError(
            "ltx25 two-stage execution proof expected %d node record(s), got %r"
            % (len(expected),
               len(records) if isinstance(records, list) else type(records).__name__))
    for ordinal, (record, wanted) in enumerate(zip(records, expected), 1):
        node_id, class_name = wanted
        if (record.get("node_id"), record.get("class_name"),
                record.get("ordinal")) != (node_id, class_name, ordinal):
            raise RuntimeError(
                "ltx25 two-stage execution proof mismatch at ordinal %d: %r"
                % (ordinal, record))

    shapes = records[-1].get("output_shapes")
    shape = shapes[0] if isinstance(shapes, list) and shapes else None
    if single_stage:
        want_w, want_h = R.LTX25_CANVAS_W, R.LTX25_CANVAS_H
    else:
        want_w, want_h = R.LTX25_RENDER_CANVAS_W, R.LTX25_RENDER_CANVAS_H
    legal = (isinstance(shape, list) and len(shape) == 4
             and shape[0] == int(frame_count)
             and shape[1:3] == [want_h, want_w]
             and shape[3] in (3, 4))
    if not legal:
        raise RuntimeError(
            "ltx25 %s decode returned %r; expected [%d,%d,%d,3|4]"
            % ("single-stage" if single_stage else "two-stage", shape,
               int(frame_count), want_h, want_w))
    return True


class Ltx25VideoEngine(_MC.MotionEngineBase):
    """LTX 2.5 Distilled, silent video, 16 GB tier. I2V on the shot's still.

    Stage one follows the lab golden; stage two follows the accepted
    ``ltx_2_5_two_stage.json`` chain. UI-only constants and save nodes are
    replaced, the final audio output is left unwired, and the pack's own
    silent-mp4 encoder writes the clip so it is proved silent rather than
    merely declared so.
    """

    name = "ltx25_video"
    #: image_to_video: the lane is conditioned on a still and a text prompt,
    #: and the audio latent it computes is thrown away.
    family = "image_to_video"
    render_aspect = "wide"
    declared_isolation = _MC.ISOLATION_IN_PROCESS
    target_fps = R.LTX25_FPS

    #: THE CANVAS, DECLARED (G2.1). 832x480, and it is not a preference: the lab
    #: rejected 768x432 because 432/32 = 13.5 corrupts the tensor and fails the
    #: PyTorch VAE decode, and rejected 1024x576 on OOM. Both axes are /32-legal
    #: (26 x 15) and this is the canvas the rest of the OTR video fleet already
    #: renders at. Declaring it is what stops ``build_request_from_shot`` falling
    #: through to the 1472x832 landscape default no matter what a profile says
    #: (lesson L2). Pinned by ``tests/test_ltx25_video_lane.py``.
    render_canvas = (R.LTX25_CANVAS_W, R.LTX25_CANVAS_H)

    #: ONE RUNG, AND IT IS 97 FRAMES. This is a discrete menu of exactly one
    #: length because that is what the locked recipe is: 97 at 25 fps = 3.88 s,
    #: the standard OTR shot. The temporal contract ``(97 - 1) % 8 == 0`` is what
    #: the model's temporal downsampling requires, and CLAUDE.md separately
    #: forbids raising the 97 trained-length cap -- so the single rung satisfies
    #: both constraints at once rather than by coincidence.
    #:
    #: ``allow_tail_trim`` is REQUIRED with a discrete menu (FrameContract
    #: refuses the combination otherwise) and it is also correct: a beat shorter
    #: than 3.88 s renders the rung and drops the surplus frames in order -- no
    #: mirror, no loop, no held frame. A beat LONGER than one rung is partitioned
    #: into chained 97-frame segments by the coverage planner, which is what
    #: ``discrete_frames`` makes ``frame_contract.can_split`` answer True to.
    #:
    #: CONTINUITY IS STRICT_FIRST_FRAME, and it is EARNED here rather than
    #: inherited from the siblings. ``LTXVImgToVideoInplace`` runs at strength
    #: **1.0**, a HARD pin of frame 0 to the supplied still, fixed rather than
    #: recipe-dependent. A lane whose anchor strength varied by recipe could
    #: only declare soft_reference, because a contract that is only sometimes
    #: true is a jump cut.
    #:
    #: THE OBJECTION, AND WHY IT DOES NOT LAND. Frame 0 is not byte-identical
    #: to the still handed in -- the image makes a round trip through the video
    #: VAE (encoded at ``i2v``, decoded at ``decode``), so "starts EXACTLY on
    #: segment N's terminal frame" looks like an over-claim. The driver raised
    #: this against itself and could not settle it; the agy review lane settled
    #: it from the chaining code, 2026-08-19, and the answer is that the
    #: imprecise frame NEVER REACHES THE SCREEN:
    #:
    #:   * on a chained beat ``render_driver`` extracts segment N's terminal
    #:     frame to a PNG and hands it to segment N+1 as its init image;
    #:   * ``coverage_plan`` gives every segment after the first
    #:     ``drop_head=1`` (``drop_head=(drop if index else 0)``), so segment
    #:     N+1's frame 0 -- the VAE round trip of that still -- is DROPPED at
    #:     assembly.
    #:
    #: So the viewer sees segment N's real terminal frame followed by segment
    #: N+1's frame 1. Declaring soft_reference instead would push the planner
    #: to a JUMP join, which discards the extracted terminal frame and hard-cuts
    #: between unrelated renders -- strictly worse, and on this lane a beat over
    #: 3.88 s is the common case rather than the exception. What remains
    #: unproven is only whether the seam is optically clean on this model, which
    #: is a G8 eyeball, not a contract question.
    frame_contract = FrameContract(
        discrete_frames=(R.LTX25_FRAMES,),
        native_fps=R.LTX25_FPS,
        allow_tail_trim=True,
        continuity=CONTINUITY_STRICT_FIRST_FRAME,
    )

    #: Terminal node: its IMAGE batch becomes the clip.
    _TERMINAL = "decode"

    #: STAGE TWO ON OR OFF. True is the accepted HQ recipe: 2x latent upscale,
    #: refine, decode at 1664x960. The 8 GB lanes set False and decode the
    #: stage-one latent at 832x480 -- a quarter of the pixels, because the
    #: 1664x960 decode peaked at 8,080 MB on a 16 GB card and an 8 GB 4060
    #: offers ~7,400 MB, so every 8 GB LTX 2.5 leg died at ``decode`` on its
    #: first shot (4060 heavy runs, 2026-10-15). Operator ruling the same day:
    #: skip the upscale on 8 GB, leave the 16 GB lanes untouched.
    _two_stage = True

    #: The stage-two-only node ids. A single-stage graph builds none of them,
    #: resolves none of their classes and needs none of their weights.
    _STAGE_TWO_NODES = ("upscale_loader", "latent_upscale", "refine_i2v",
                        "refine_sigmas", "refine_concat", "refine_sampler",
                        "refine_separate")

    def _final_separate_node(self):
        """The node whose slot 0 feeds the decode and whose slot 1 is the
        sampled audio latent: ``refine_separate`` after stage two,
        ``separate`` on a single-stage lane."""
        return "refine_separate" if self._two_stage else "separate"

    # ---- weight tokens (fixed file names; dmm._video.weights lists them) ----
    #: The DiT this lane loads. Each tier subclass names its own; the base is
    #: the 16 GB weight, which is what the silent ``ltx25_video`` lane renders.
    _native_dit = LTX25_NATIVE_DIT_16GB

    #: Where the text encoder runs, as the stock ``CLIPLoader`` device widget
    #: takes it: ``"cpu"`` or ``"default"`` (the accelerator).
    #:
    #: THE ACCELERATOR, ON EVERY TIER (2026-09-26). The 16 GB lanes used to
    #: pin the Gemma-4 12B encoder to the CPU, measured at the time as what
    #: tipped a 16 GB card. The pin's cost was measured on 2026-09-26: every
    #: clip encoded its positive prompt on the CPU through eager w4a8
    #: dequantization (py-spy caught it) for 104-207 s with the GPU idle -- the
    #: same symptom the RTX PRO 4500 showed at 701% CPU. Re-measured on the RTX
    #: 5080 with models unloaded after use and no VRAM reserve (operator ruling
    #: 2026-09-26: an OOM is recorded, never pre-empted), same frozen episode
    #: and seeds: ltx25_video 343/239 s -> 163/134 s a clip, render-window peak
    #: 16,065 -> 16,080 MB; ltx25_foley_16gb 208 s cold at 16,123 MB. No OOM:
    #: the peak belongs to the DiT, and ComfyUI unloads the encoder before it.
    #: Frames are NOT byte-identical -- CUDA runs the LTX projection at another
    #: intermediate precision -- so a clip keeps its subject and framing but
    #: may take a different camera push; the operator's eye judges (A/B sheets
    #: in output/otr/ab_ltx25_te/). The 8 GB workflows run these same lane
    #: classes, so an 8 GB card now encodes on the GPU too; its measurement
    #: follows, and an OOM there is recorded, not pre-empted with a pin.
    #:
    #: ``_encoder_cache_expects_cpu`` MUST track this. The cache's liveness
    #: check tests for CPU placement, so a lane that stops pinning and does
    #: not say so writes a cache entry it then rejects on every single read
    #: (the defect found live on 2026-09-21).
    _native_te_device = "default"

    #: Whether THIS lane's cache is expected to find its handle on the CPU.
    #: Read by ``_cached_clip_is_live``. A lane that sets ``_native_te_device``
    #: to ``"default"`` sets this False in the SAME change, or its own cache can
    #: never pass its own liveness check.
    _encoder_cache_expects_cpu = False

    def _dit_name(self):
        return self._native_dit

    def _text_encoder_name(self):
        return LTX25_NATIVE_TEXT_ENCODER

    def _video_vae_name(self):
        return R.LTX25_VIDEO_VAE

    def _audio_vae_name(self):
        return R.LTX25_AUDIO_VAE

    def _upscaler_name(self):
        return R.LTX25_UPSCALER_MODEL

    def _weight_paths(self):
        """``(label, full_path, floor_bytes)`` for every required artifact.

        THE AUDIO VAE IS ON THIS LIST EVEN THOUGH THE LANE IS SILENT, and that
        surprises people every time. ``LTXVEmptyLatentAudio`` takes ``audio_vae``
        to MINT the audio latent and ``LTXVConcatAVLatent`` needs that latent to
        build the joint AV tensor the sampler consumes -- so a silent lane still
        loads the audio VAE and still pays for the audio side through all 8
        steps. It only skips the decode. "We discard the audio" never meant "we
        avoid paying for it", and omitting the weight here would fail the lane
        at graph time instead of at the gate.
        """
        return [
            ("LTX 2.5 DiT",
             _resolve("unet", self._dit_name()), _FLOOR_DIT),
            ("Gemma-4 12B text encoder",
             _resolve("text_encoders", self._text_encoder_name()),
             _FLOOR_TEXT_ENCODER),
            ("LTX 2.5 video VAE", _resolve("vae", self._video_vae_name()),
             _FLOOR_VIDEO_VAE),
            ("LTX 2.5 audio VAE", _resolve("vae", self._audio_vae_name()),
             _FLOOR_AUDIO_VAE),
        ] + ([
            # Only a two-stage lane builds the upscale loader; the single-stage
            # 8 GB lanes never load the file, so they do not require it.
            ("LTX 2.5 latent spatial upscaler",
             _resolve("latent_upscale_models", self._upscaler_name()),
             _FLOOR_UPSCALER),
        ] if self._two_stage else [])

    def _output_canvas(self):
        """``(width, height)`` this lane really decodes at: the x2 stage-two
        canvas. The PLAN log, the tail-trim log and the clip RECEIPT all print
        it; the receipt is copied into the canonical clip, carried into the
        manifest by `render_driver`, and printed in the episode's CREDITS text
        by `otr_credits_roll`. A single-stage lane decodes the stage-one
        canvas itself."""
        if not self._two_stage:
            return R.LTX25_CANVAS_W, R.LTX25_CANVAS_H
        return R.LTX25_RENDER_CANVAS_W, R.LTX25_RENDER_CANVAS_H

    def _quant_label(self):
        """The quantisation, read off the DiT filename, for the per-beat
        observability line and the clip's recipe receipt. Pure."""
        base = os.path.basename(str(self._dit_name()))
        for tag in ("nvfp4", "fp8_e4m3fn", "w4a8", "w4a4", "int8", "mix4x8"):
            if tag in base:
                return tag
        return "native"

    # ---- the graph spec (classes resolve through wrapper_bridge) ----
    def _node_candidates(self):
        """Every ComfyUI class this graph needs, by logical node id.

        Several logical nodes intentionally share installed classes (the two
        I2V anchors, AV concat/separate pairs, and samplers). The graph keeps
        their roles distinct while the resolver verifies each installed class.
        A single-stage lane drops the stage-two classes, so a box missing the
        upscaler node is not refused for a node its graph never builds.
        """
        cands = {
            "unet": ("UNETLoader",),
            "te": ("CLIPLoader",),
            "videovae": ("VAELoader",),
            "audiovae": ("VAELoader",),
            "pos": ("CLIPTextEncode",),
            "neg": ("CLIPTextEncode",),
            "cond": ("LTXVConditioning",),
            "loadimage": ("LoadImage",),
            "resize": ("ResizeImageMaskNode",),
            "preprocess": ("LTXVPreprocess",),
            "emptylatent": ("EmptyLTXVLatentVideo",),
            "emptyaudio": ("LTXVEmptyLatentAudio",),
            "i2v": ("LTXVImgToVideoInplace",),
            "concat": ("LTXVConcatAVLatent",),
            "modality": ("LTXVModalityGuidance",),
            "guider": ("LTXVDualCFGGuider",),
            "noise": ("RandomNoise",),
            "ksel": ("KSamplerSelect",),
            "sched": ("LTXVScheduler",),
            "sampler": ("SamplerCustomAdvanced",),
            "separate": ("LTXVSeparateAVLatent",),
            "upscale_loader": ("LatentUpscaleModelLoader",),
            "latent_upscale": ("LTXVLatentUpsampler",),
            "refine_i2v": ("LTXVImgToVideoInplace",),
            "refine_sigmas": ("ManualSigmas",),
            "refine_concat": ("LTXVConcatAVLatent",),
            "refine_sampler": ("SamplerCustomAdvanced",),
            "refine_separate": ("LTXVSeparateAVLatent",),
            "decode": ("VAEDecodeTiled",),
        }
        if not self._two_stage:
            for node_id in self._STAGE_TWO_NODES:
                cands.pop(node_id, None)
        return cands

    # ---- usability: fail CLOSED, cheapest refusal first ----
    def assert_usable(self, host_caps, profile, request_template=None):
        """Ordered gate, and the order is the contract.

        1. **Sage** (G6.1). It costs nothing to check and everything to miss:
           this is the LTX family BUG-070 was written for, where int8-PV Sage
           process-ABORTS the render with no traceback. A refusal before any
           weight resolves beats a dead process after 10 GiB has loaded.
        2. **Node classes**, collecting EVERY miss before raising. Naming them
           one at a time turns a fresh install into a sequence of failed renders.
        3. **Weights**, by folder_paths resolution then byte floor, so a
           truncated fetch is named rather than traced out of a loader.
        4. **The canvas**, if the caller handed one -- pure arithmetic, so it is
           refused here rather than three stages into a graph.
        """
        _MC.assert_sage_not_patched(self.name, self.family)

        from . import wrapper_bridge as _wb
        mapping = _wb.node_class_mappings()
        absent = []
        for logical, candidates in self._node_candidates().items():
            try:
                _wb.resolve_node_class(candidates, mapping)
            except Exception:  # noqa: BLE001 - collect every miss
                absent.append("/".join(candidates))
        if absent:
            raise EngineUnusable(
                self.name, self.family, EngineUsabilityReason.MISSING_MODEL,
                "%s missing required ComfyUI node class(es): %s -- LTX 2.5 "
                "needs a ComfyUI carrying comfy_extras/nodes_lt.py + "
                "nodes_lt_audio.py. These are STOCK ComfyUI nodes, so update "
                "ComfyUI itself and restart"
                % (self.name, ", ".join(sorted(set(absent)))), kind="video")

        for label, path, floor in self._weight_paths():
            real = os.path.realpath(path) if path else ""
            if not real or not os.path.exists(real):
                raise EngineUnusable(
                    self.name, self.family, EngineUsabilityReason.MISSING_MODEL,
                    "%s %s not found at %r -- %s, or register the folder that "
                    "holds it in extra_model_paths.yaml"
                    % (self.name, label, os.path.basename(path or ""), PROVISION_HINT),
                    kind="video")
            if os.path.getsize(real) < floor:
                raise EngineUnusable(
                    self.name, self.family, EngineUsabilityReason.MISSING_MODEL,
                    "%s %s at %r is only %d bytes, under the %d-byte floor -- "
                    "that is a truncated download or an LFS pointer, not the "
                    "artifact; %s"
                    % (self.name, label, os.path.basename(real),
                       os.path.getsize(real), floor, PROVISION_HINT),
                    kind="video")

        if request_template is not None:
            w, h = self._canvas_dims(request_template)
            if (w or h) and (w, h) != tuple(type(self).render_canvas):
                raise EngineUnusable(
                    self.name, self.family,
                    EngineUsabilityReason.MALFORMED_CONFIG,
                    "%s was offered a %dx%d canvas and declares %dx%d. The "
                    "recipe is locked at the declared canvas (the lab rejected "
                    "768x432 as VAE-illegal and 1024x576 on OOM), so a "
                    "different size is a REFUSAL, never a silent re-plan"
                    % (self.name, w, h, type(self).render_canvas[0],
                       type(self).render_canvas[1]), kind="video")
        return self.name

    # ---- episode-scoped text-encoder residency -------------------------
    #
    # THE PROBLEM, COUNTED ON A LIVE LEG (2026-08-20): 15 shot renders, 13
    # reads of the Gemma-4 12B text encoder. A ratio of 1:1 --
    # every shot re-read the whole encoder off disk, ~63 s each, on top of a
    # 54.2 s CPU encode. That wall clock is what decides how many episodes
    # reach ``otr/obs/`` in a night.
    #
    # OWNERSHIP IS THE DESIGN, AND IT IS NOT THE OBVIOUS ONE. The cache is
    # STORED on the engine instance but OWNED by an EPISODE, and the reason is
    # that the engine instance is a process-lifetime SINGLETON: the registry
    # builds one adapter at import (``engine_registry_base.py:148-150``) and
    # ``get_engine`` hands back that same object forever. A cache that merely
    # lived on ``self`` would therefore never end.
    #
    # EVERY ENGINE-LEVEL HOOK WAS MEASURED AND ALL OF THEM RUN TOO OFTEN:
    # ``free_otr_pipeline_residue`` is this method's OWN per-shot preflight,
    # ``teardown`` and ``unload`` run once per BEAT via ``BeatSession.close``,
    # and the gpu_residency lease is acquired per beat. Evicting on any of
    # them would drop the cache immediately before the thing that needed it.
    # The real boundary is one layer up in the DRIVER -- ``run_episode`` --
    # which is why ``begin_encoder_scope`` / ``end_encoder_scope`` exist and
    # why they are called from there rather than from any engine hook.
    #
    # NO SCOPE OPEN == TODAY'S BEHAVIOUR, EXACTLY. ``_encoder_scope is None``
    # means every shot loads its own encoder, which is what a direct
    # ``render_single`` diagnostic or a unit test gets. Caching is a property
    # of running an EPISODE, not of being this engine.
    #: ``None`` = no episode owns the cache. A dict = an episode has claimed it
    #: and is responsible for releasing it. Class-level default so the
    #: registry's zero-arg construction stays cheap and no ``__init__``
    #: override is needed; every write assigns on the INSTANCE.
    _encoder_scope = None
    #: HOW MANY OWNERS HOLD THE SCOPE OPEN. This is a REFCOUNT, not a flag, and
    #: the reason is that the engine is a process-wide singleton while each
    #: ``run_episode`` keeps its OWN private ownership map.
    #:
    #: THE BUG THIS PREVENTS, caught by the r3 panel: the shipped
    #: `/otr/video_render_single` and `/otr/video_render_soak` routes start
    #: UNGUARDED DAEMON THREADS (``__init__.py:493-515``), and the soak route
    #: reaches ``run_episode``. With a bare flag, two overlapping runs both see
    #: "already open", and whichever finishes FIRST sets the scope to ``None``
    #: -- so the survivor's remaining beats run cold AND its private map still
    #: records the engine as opened, so it never reopens. Silent, and it
    #: restores one 8.86 GiB reload per beat for the rest of that episode.
    #:
    #: Sharing one cached encoder between overlapping episodes is safe on its
    #: own terms -- the key is the weight file, so both runs want the same
    #: CLIP. What was never safe was the LIFETIME, and that is what the count
    #: fixes. (Concurrent heavy rendering is separately governed by the
    #: cross-process gpu_residency lease and the sequential-execution rule;
    #: this refcount does not attempt to make it safe, only to stop the cache
    #: from being stranded or released out from under a live owner.)
    _encoder_scope_owners = 0
    #: Bumped on every OPEN and on every hard RELEASE, so a close owed by a
    #: previous owner can be recognised as stale instead of landing on the
    #: current scope.
    _encoder_generation = 0
    #: The lifecycle is read-modify-write on shared state and the shipped
    #: `/otr/video_render_*` routes run in UNGUARDED DAEMON THREADS
    #: (``__init__.py:493-515``), so `owners += 1` across two threads can lose
    #: an update. Class-level because the registry holds exactly one instance.
    _encoder_lock = threading.Lock()

    def begin_encoder_scope(self):
        """Claim the encoder cache for ONE episode. Never raises.

        Called by ``render_driver.run_episode``. Repeated calls from the SAME
        run are absorbed by the driver's own ownership map; repeated calls from
        DIFFERENT overlapping runs each take a reference, and the cache lives
        until the last one lets go.

        RETURNS AN OPAQUE TOKEN the caller must hand back to
        :meth:`end_encoder_scope`. ``None`` means no scope was taken.
        """
        if not _encoder_cache_enabled():
            return None
        with type(self)._encoder_lock:
            if self._encoder_scope is None:
                self._encoder_scope = {}
                self._encoder_generation = int(self._encoder_generation) + 1
                _LOG.info("[%s] encoder cache scope OPEN (episode-owned, "
                          "generation %d)", self.name, self._encoder_generation)
            self._encoder_scope_owners = int(self._encoder_scope_owners) + 1
            return self._encoder_generation

    def end_encoder_scope(self, token=None):
        """Drop ONE owner's claim; release the cache when the last one goes.

        NEVER raises -- it runs from a ``finally``. This is the only thing
        standing between "one 8.86 GiB load per episode" and "8.86 GiB resident
        until the server restarts".

        ``token`` IS WHAT MAKES A STALE CLOSE HARMLESS, and it exists because
        the r4 panel found a failure needing no thread race at all::

            begin(A)                  # generation 1, owners 1
            release_encoder_cache()   # kill switch: scope gone, owners 0
            begin(B)                  # a NEW scope
            end(A)                    # ...closed B's scope, not A's

        Nothing distinguished A's outstanding close from B's live ownership.
        Now a release BUMPS THE GENERATION, so A's token no longer matches and
        its close is a logged no-op. ``token=None`` keeps the old unconditional
        behaviour for any caller that does not carry one.
        """
        with type(self)._encoder_lock:
            if token is not None and token != self._encoder_generation:
                _LOG.info("[%s] ignoring a stale encoder-scope close "
                          "(token %s, current generation %s)",
                          self.name, token, self._encoder_generation)
                return
            self._encoder_scope_owners = max(
                0, int(self._encoder_scope_owners) - 1)
            if (self._encoder_scope_owners == 0
                    and self._encoder_scope is not None):
                self._encoder_scope = None
                _LOG.info("[%s] encoder cache scope CLOSED; the episode's text "
                          "encoder is released", self.name)

    def release_encoder_cache(self):
        """Drop the cache NOW regardless of owners. Never raises.

        Separate from :meth:`end_encoder_scope` on purpose: that one is a
        refcount decrement and must not be used to mean "off". This is the
        kill-switch path -- when the operator sets
        ``DMM_LTX25_ENCODER_CACHE=0`` mid-run, the 8.86 GiB goes, and a
        decrement would merely have taken one reference off a scope that
        several owners still hold open.
        """
        with type(self)._encoder_lock:
            had = self._encoder_scope is not None
            self._encoder_scope = None
            self._encoder_scope_owners = 0
            # BUMP THE GENERATION so every outstanding token is now stale and
            # the closes still owed by live owners cannot land on whatever
            # scope opens next. Without this the kill switch is itself the ABA
            # bug it was meant to be an escape hatch from.
            self._encoder_generation = int(self._encoder_generation) + 1
            if had:
                _LOG.info("[%s] encoder cache RELEASED by kill switch "
                          "(generation now %d)", self.name,
                          self._encoder_generation)

    def _encoder_cache_key(self):
        """Identity of the LOADED encoder, or ``None`` to force a MISS.

        ``None`` IS A REAL RETURN VALUE AND IT CLOSES A COLLISION. The obvious
        key is ``_weight_receipt``, but that returns ``("<unresolved>", -1, -1)``
        for an unresolvable path and ``(basename, -1, -1)`` on ``OSError`` --
        so two DIFFERENT broken states can compare EQUAL and produce a false
        HIT against a cache entry that has nothing to do with the weight now on
        disk. A broken stat is not an identity; it is the absence of one, and
        it is answered with a guaranteed miss.

        Carries ``st_dev``/``st_ino`` and the real path on top of size and
        mtime because this key now spans a whole episode rather than one
        segment: a swapped symlink target or a same-size same-mtime file at a
        different inode is exactly the case a longer-lived cache has to notice
        and the per-segment receipt never had to.
        """
        name = str(self._text_encoder_name())
        path = _resolve("text_encoders", name)
        if not path:
            return None
        try:
            st = os.stat(path)
        except OSError:
            return None
        # Placement belongs to the identity: the lane's REQUESTED device, so a
        # lane that changes placement never reuses an entry built the other way.
        return (os.path.realpath(path), st.st_dev, st.st_ino, st.st_size,
                st.st_mtime_ns, name, "ltxv", ("device", self._native_te_device))

    @staticmethod
    def _cached_clip_is_live(out, expect_cpu=True):
        """Re-assert the placement invariant THIS LANE actually promises.

        Structural only -- no tensor work. A False here does NOT raise: it
        drops the cache and falls through to a full load, which asks the stock
        loader for the lane's placement again through its ``device`` widget.

        ``expect_cpu`` DEFAULTS TRUE so every existing call site, and every
        existing test that calls this UNBOUND on the class, keeps its exact
        original behaviour. The one caller that owns a real instance passes
        its own ``_encoder_cache_expects_cpu`` -- see that flag's docstring
        for why the two cannot drift apart without breaking the lane that
        declined the pin.

        A lane that declined the pin makes no placement promise at all: the
        model may legitimately sit on whichever device ComfyUI's own memory
        manager put it, and that device can change between beats without the
        handle being stale. So the only thing left to verify there is that
        the handle is still a REAL, materialized model -- not a specific
        device.
        """
        clip = out[0] if isinstance(out, (tuple, list)) and out else None
        patcher = getattr(clip, "patcher", None)
        if clip is None or patcher is None:
            return False
        if getattr(patcher, "model", None) is None:
            return False
        load_dev = str(getattr(patcher, "load_device", None) or "")
        off_dev = str(getattr(patcher, "offload_device", None) or "")
        if not expect_cpu:
            return bool(load_dev) and bool(off_dev)
        return "cpu" in load_dev and "cpu" in off_dev

    # ---- residency ----
    def load(self):
        """Resolve the installed node CLASSES. No weights load here.

        The DiT and both VAEs are loaded by their loader nodes inside the
        graph, so ``free_after_use`` can drop each one after its last consumer.

        THE TEXT ENCODER IS NOT ALWAYS ONE OF THEM. With the episode-scoped
        cache the ``te`` loader runs only on a cache MISS -- once per EPISODE
        rather than once per shot. On a HIT the handle arrives as an
        ``external_results`` entry and no loader node exists in the graph at
        all.

        **The VRAM story:** the encoder asks for the accelerator (see
        ``_native_te_device``), and ComfyUI unloads it before the DiT samples,
        so the sampling peak is still the DiT's -- measured 16,080 MB on the
        RTX 5080 against 16,065 MB with a CPU pin. The lab's decomposition
        still holds for the sampler: this lane fits because the DiT is 9.80 GiB
        of a 14.48 GiB peak, not because of the encoder.
        """
        from . import wrapper_bridge as _wb
        self._classes = _wb.resolve_graph_classes(self._node_candidates())
        self._loaded = True

    # ---- the graph ----
    def _build_graph(self, plan, image_name, length, width, height):
        """The selected HQ recipe as a declarative graph. Pure: no GPU, no weights.

        Stage one is node-for-node against
        ``ltx_2_5_golden_i2v_foley.json``; the terminal chain is node-for-node
        against ``ltx_2_5_two_stage.json``. The deliberate OTR departures are:

        * ``FloatConstant`` (lab node 18) is a LITERAL here. It existed only to
          fan 25.0 out to three consumers; a node that carries a constant is a
          UI convenience, not part of the recipe.
        * ``LTXVAudioVAEDecode`` (lab node 34) is NEVER WIRED. That is V-1, and
          it is the entire difference between this lane and Chunk B.
        * ``CreateVideo`` + ``SaveVideo`` (lab 35, 75) are replaced by this
          repo's own encoder, so the emitted file can be PROVED silent by
          ffprobe instead of declared silent by a literal (G5.1, lesson L4).

        The HQ structural addition is exactly the accepted lab chain: separate
        the first AV sample, 2x latent upscale, plant the SAME role-specific
        still at full strength, reuse the same noise/guider/sampler with the
        three-step refine schedule, separate again, then perform the graph's
        ONLY video decode at 1664x960. ONE ``VAELoader`` feeds both anchors,
        the upscaler, and the final decode (lab node 2).

        ONE ``VAELoader`` IS DELIBERATE: splitting it in two looks obviously
        right and is not. The idea was that a separate encode-side node would
        let ``free_after_use`` drop the VAE the moment the still is planted,
        before the sampler's activation peak. It does not.
        ``wrapper_bridge._topo_order`` is Kahn's algorithm with ties broken on
        sorted node id, and a ``VAELoader`` has NO dependencies -- so the
        decode-side copy is scheduled in the FIRST batch regardless, and
        ``free_after_use`` cannot release it until its only consumer, the
        decode, has run at the very end. The split would move nothing; it
        would just call the loader twice. And the headroom it was supposed to
        buy does not exist to be bought: the lab's decomposition puts both
        VAEs at **0.0 GiB** at the peak (recorded in the :mod:`ltx25_recipe`
        docstring).

        THE TWO PLACES THE LAB'S PROSE DISAGREES WITH ITS OWN FILE are both
        wired the FILE's way, because the file is what ran:

        * the first-frame anchor is ``LTXVImgToVideoInplace`` at strength 1.0,
          not the ``SetLatentNoiseMask`` the QA document describes;
        * the scheduler's ``latent`` comes from the ImgToVideoInplace OUTPUT,
          not from ``EmptyLTXVLatentVideo``. On the I2V path those are different
          tensors, and wiring it the documented way hands the scheduler a latent
          with no still baked in -- a wrong-but-running failure, the worst kind.

        AND ONE TRAP THAT IS NEITHER: ``ResizeImageMaskNode`` is a DynamicCombo
        node. The lab's API-format JSON flattens its sub-inputs into dotted keys
        (``resize_type.width``), which is a serialisation detail ComfyUI's own
        executor un-flattens before the call. This graph calls ``execute``
        DIRECTLY, and its real signature takes ``resize_type`` as a single
        nested dict -- so copying the dotted keys across would raise
        ``unexpected keyword argument 'resize_type.width'`` on the first render.
        """
        from . import wrapper_bridge as _wb
        W = _wb.Wire

        # MOTION BAKED IN (2026-08-27). "a vintage radio broadcast scene" was
        # a scene NOUN -- no verb anywhere -- so the model's cheapest answer
        # was a pan across furniture. The default now names visible WORK, and
        # the actions are chosen to be foley-bearing on purpose (dials,
        # papers, switches make sound) so the same string serves the picture
        # on ltx25_video and both halves of the joint latent on foley/mime.
        positive = plan.get("text_prompt") or (
            "a live view of the place in natural motion, light shifting, "
            "people and traffic moving through the scene")
        seed = int(plan.get("seed", 0) or 0)
        fps = float(R.LTX25_FPS)

        graph = {
            # --- loaders ---
            "unet": {"class": "unet", "inputs": {
                "unet_name": self._dit_name(),
                # 'default' lets ComfyUI honour whatever the checkpoint
                # declares. The quantisation lives IN the file; forcing a
                # dtype here would fight it.
                "weight_dtype": "default"}},
            "te": {"class": "te", "inputs": {
                "clip_name": self._text_encoder_name(), "type": "ltxv",
                # Stock CLIPLoader takes a placement widget, so placement is
                # an ordinary value. Every tier asks for the accelerator since
                # 2026-09-26 (see _native_te_device).
                "device": self._native_te_device}},
            "videovae": {"class": "videovae",
                         "inputs": {"vae_name": self._video_vae_name()}},
            "audiovae": {"class": "audiovae",
                         "inputs": {"vae_name": self._audio_vae_name()}},
            "upscale_loader": {"class": "upscale_loader", "inputs": {
                "model_name": self._upscaler_name()}},

            # --- conditioning ---
            # The negative TEXT is empty; that is the locked recipe value.
            #
            # THE NEGATIVE CONDITIONING IS *NOT* INERT. The ordinary
            # ComfyUI rule -- cfg 1.0 elides the uncond -- does NOT hold here,
            # because the
            # locked sampler `euler_ancestral_cfg_pp` forces
            # `disable_cfg1_optimization=True` and consumes `uncond_denoised`
            # in its own step derivative. The unconditional branch is computed
            # every step and steers the output.
            #
            # SO DO NOT "OPTIMISE" THIS BY WIRING `neg` FROM `pos`. It looks
            # free, it deletes a whole 12B encode, and it would silently change
            # every render. That exact proposal was made during the OOM panel
            # and killed by reading which sampler is selected.
            "pos": {"class": "pos",
                    "inputs": {"clip": W("te", 0), "text": positive}},
            "neg": {"class": "neg",
                    "inputs": {"clip": W("te", 0),
                               "text": R.LTX25_NEGATIVE_PROMPT}},
            "cond": {"class": "cond", "inputs": {
                "positive": W("pos", 0), "negative": W("neg", 0),
                "frame_rate": fps}},

            # --- the still, conformed then planted ---
            "loadimage": {"class": "loadimage",
                          "inputs": {"image": image_name}},
            # THIS RESIZE HAS NEVER ACTUALLY RUN, and the next person to see a
            # cropping bug should know that first. The lab confirmed (2026-08-19)
            # that their input still was ALREADY 832x480, so in every test
            # behind this recipe the node was a no-op. OTR's stills are minted
            # per beat by the director and are the first images that will really
            # exercise it. Kept, and kept deliberately: it is the guarantee that
            # whatever the director hands us arrives at the VAE at exactly the
            # declared canvas. ``crop: center`` is the risk it carries -- a
            # still at a different aspect loses its edges rather than letterbox
            # -- which is also why every row of this lane's still_plan demands
            # WIDE.
            "resize": {"class": "resize", "inputs": {
                "input": W("loadimage", 0),
                "scale_method": "lanczos",
                "resize_type": {"resize_type": "scale dimensions",
                                "width": int(width), "height": int(height),
                                "crop": "center"}}},
            # img_compression 0 is a documented PASS-THROUGH -- ComfyUI's
            # ``preprocess`` returns the image untouched at 0 -- and the lab
            # confirmed the 0 is DELIBERATE, chosen against the node's default
            # of 35. So this is not a widget nobody set: it is a decision to
            # skip the trained compression prior, and the node is kept as the
            # named seam where that prior would come back if the decision is
            # ever revisited. Costs one no-op call.
            "preprocess": {"class": "preprocess", "inputs": {
                "image": W("resize", 0), "img_compression": 0}},

            # --- latents ---
            "emptylatent": {"class": "emptylatent", "inputs": {
                "width": int(width), "height": int(height),
                "length": int(length), "batch_size": 1}},
            "emptyaudio": {"class": "emptyaudio", "inputs": {
                "audio_vae": W("audiovae", 0),
                "frames_number": int(length), "frame_rate": fps,
                "batch_size": 1}},
            "i2v": {"class": "i2v", "inputs": {
                "vae": W("videovae", 0), "image": W("preprocess", 0),
                "latent": W("emptylatent", 0), "bypass": False,
                "strength": R.LTX25_I2V_ANCHOR_STRENGTH}},
            "concat": {"class": "concat", "inputs": {
                "video_latent": W("i2v", 0),
                "audio_latent": W("emptyaudio", 0)}},

            # --- sampling ---
            # LTXVModalityGuidance at scale 1.0 is a documented NO-OP -- the
            # node's own description says "Set to 1.0 to disable (no extra
            # pass)". It is wired because the golden graph wires it and because
            # its position in the model chain is where a future measured value
            # would go; at 1.0 it costs one wrap and no forward pass.
            "modality": {"class": "modality", "inputs": {
                "model": W("unet", 0),
                "modality_scale": R.LTX25_CFG_MODALITY,
                "start_percent": 0.0, "end_percent": 1.0}},
            # ALL THREE CFGs ARE 1.0 AND THAT IS A VRAM CONTRACT, NOT TASTE.
            # The lab measured any higher value pushing past 16 GiB -- an
            # instant OOM against the 14.5 GiB clamp. Leave them.
            #
            # The "cfg 1.0 means batch size 1" explanation does NOT hold for
            # this recipe: the CFG++ sampler evaluates the uncond branch anyway,
            # and the measured 14.48 GiB already includes whatever that costs.
            # See ltx25_recipe.LTX25_CFG_VIDEO.
            "guider": {"class": "guider", "inputs": {
                "model": W("modality", 0),
                "positive": W("cond", 0), "negative": W("cond", 1),
                "video_cfg": R.LTX25_CFG_VIDEO,
                "audio_cfg": R.LTX25_CFG_AUDIO}},
            "noise": {"class": "noise", "inputs": {"noise_seed": seed}},
            "ksel": {"class": "ksel",
                     "inputs": {"sampler_name": R.LTX25_SAMPLER}},
            # The scheduler's ``latent`` MUST be connected. Left dangling it
            # silently defaults to a 4096-token curve and ruins the motion-shift
            # maths -- again wrong-but-running. It takes the ANCHORED latent.
            "sched": {"class": "sched", "inputs": {
                "steps": R.LTX25_STEPS, "max_shift": 2.05, "base_shift": 0.95,
                "stretch": True, "terminal": 0.1, "latent": W("i2v", 0)}},
            "sampler": {"class": "sampler", "inputs": {
                "noise": W("noise", 0), "guider": W("guider", 0),
                "sampler": W("ksel", 0), "sigmas": W("sched", 0),
                "latent_image": W("concat", 0)}},

            # --- selected HQ stage two ---
            "separate": {"class": "separate",
                         "inputs": {"av_latent": W("sampler", 0)}},
            "latent_upscale": {"class": "latent_upscale", "inputs": {
                "samples": W("separate", 0),
                "upscale_model": W("upscale_loader", 0),
                "vae": W("videovae", 0)}},
            # LTXVLatentUpsampler deliberately drops noise_mask. The full-
            # strength second anchor recreates it while planting the same still
            # into the doubled latent, matching the lab graph that made the HQ
            # acceptance video.
            "refine_i2v": {"class": "refine_i2v", "inputs": {
                "vae": W("videovae", 0), "image": W("preprocess", 0),
                "latent": W("latent_upscale", 0), "bypass": False,
                "strength": R.LTX25_I2V_ANCHOR_STRENGTH}},
            # Comfy registers core's V3 ManualSigmas before external custom
            # nodes and protects that name from duplicate replacement. Its
            # direct Python parameter is therefore `sigmas`.
            "refine_sigmas": {"class": "refine_sigmas", "inputs": {
                "sigmas": R.LTX25_REFINE_SIGMAS}},
            "refine_concat": {"class": "refine_concat", "inputs": {
                "video_latent": W("refine_i2v", 0),
                "audio_latent": W("separate", 1)}},
            "refine_sampler": {"class": "refine_sampler", "inputs": {
                "noise": W("noise", 0), "guider": W("guider", 0),
                "sampler": W("ksel", 0), "sigmas": W("refine_sigmas", 0),
                "latent_image": W("refine_concat", 0)}},
            "refine_separate": {"class": "refine_separate", "inputs": {
                "av_latent": W("refine_sampler", 0)}},
            # Decode VIDEO ONLY. refine_separate slot 1 is the audio latent and
            # stays unwired, preserving V-1 while stage two sharpens the video.
            "decode": {"class": "decode", "inputs": {
                "samples": W("refine_separate", 0),
                "vae": W("videovae", 0),
                "tile_size": R.LTX25_STAGE2_DECODE_TILE_SIZE,
                "overlap": R.LTX25_STAGE2_DECODE_OVERLAP,
                "temporal_size": R.LTX25_STAGE2_DECODE_TEMPORAL_SIZE,
                "temporal_overlap": R.LTX25_STAGE2_DECODE_TEMPORAL_OVERLAP}},
        }

        if not self._two_stage:
            # SINGLE STAGE (8 GB): the decode reads the stage-one video latent
            # straight off ``separate``. Same tile settings, a quarter of the
            # pixels. ``separate`` slot 1 is the audio latent, which the foley
            # lanes harvest from here instead of ``refine_separate``.
            for node_id in self._STAGE_TWO_NODES:
                del graph[node_id]
            graph["decode"]["inputs"]["samples"] = W("separate", 0)

        return graph

    # ---- render ----
    def render_clip(self, request, prepared):
        """Render ONE 97-frame clip and encode it to a SILENT bt709 mp4.

        THE RESIDENCY DISCIPLINE IS HYGIENE, NOT HEADROOM, AND THE DIFFERENCE
        WAS A CORRECTION. The operator's standing instruction is *"when in doubt
        load, unload, reload, unload etc."*, and this method honours it: the
        canonical residue-freer runs BEFORE the graph, the surgical reclaim runs
        AFTER, and the graph itself runs with ``free_after_use``. An earlier
        draft of this docstring said that staging is what lets the stack fit
        under the ceiling. **It is not, and the lab corrected it**
        (recorded in the :mod:`ltx25_recipe` docstring): the 14.48 GiB peak
        is 9.80 DiT weights + 3.20 activations + 1.48 allocator context, with
        the text encoder and both VAEs at ZERO, because ComfyUI has already
        spilled Gemma to system RAM by the time sampling starts. Freeing an
        encoder that was not resident buys nothing.

        What the staging IS for is residue from EARLIER IN THIS SAME PROCESS --
        the writer LLM and the TTS stages, which ``comfy.model_management``
        cannot see and which nothing else in the video path releases. That is
        real and worth doing. It is just not what makes the render fit.

        Either way it is a SEQUENCING discipline: it changes when weights are
        resident, never a graph parameter, so it does not collide with the
        recipe being locked.
        """
        from . import wrapper_bridge as _wb
        from ._tmp import otr_engine_tmp_mp4

        plan = self._build_render_request(request)
        if not plan["init_image"]:
            raise _wb.GraphExecutionError(
                "%s requires an init image on EVERY beat: the graph plants the "
                "still in-place at strength %.1f, so no still means no "
                "conditioning. NO FALLBACK -- a silent downgrade to text-only "
                "would render something the beat did not ask for"
                % (self.name, R.LTX25_I2V_ANCHOR_STRENGTH))

        width, height = tuple(type(self).render_canvas)
        # THE ASK IS RESOLVED BEFORE ANYTHING IS STAGED. This lane has exactly
        # one legal length; an ask above it is a refusal, and an ask below it
        # renders the rung and trims the tail.
        target_frames = int(plan["target_frame_count"] or 0)
        contract = type(self).frame_contract
        length = contract.smallest_legal_at_least(target_frames)
        if length is None:
            raise _wb.GraphExecutionError(
                "%s was asked for %d frame(s); its only legal length is %d "
                "(%.2f s at %d fps). A longer beat is PARTITIONED into chained "
                "segments by the coverage planner, never stretched here"
                % (self.name, target_frames, R.LTX25_FRAMES,
                   R.LTX25_FRAMES / float(R.LTX25_FPS), R.LTX25_FPS))

        classes = dict(getattr(self, "_classes", None)
                       or _wb.resolve_graph_classes(self._node_candidates()))
        image_name = _wb.stage_into_comfy_input(plan["init_image"])
        graph = self._build_graph(plan, image_name, length, width, height)

        _LOG.info(
            "[DMM video] %s PLAN dit=%s quant=%s source=%dx%d output=%dx%d frames=%d "
            "steps=%d sampler=%s cfg=%.1f/%.1f/%.1f anchor=%.1f",
            self.name, os.path.basename(str(self._dit_name())),
            self._quant_label(), width, height, self._output_canvas()[0],
            self._output_canvas()[1], length, R.LTX25_STEPS,
            R.LTX25_SAMPLER, R.LTX25_CFG_VIDEO, R.LTX25_CFG_AUDIO,
            R.LTX25_CFG_MODALITY, R.LTX25_I2V_ANCHOR_STRENGTH)

        # LOAD PREFLIGHT. The canonical residue-freer (dmm._video.vram_levers):
        # it detaches models earlier stages left resident. Best-effort by
        # contract; it never raises, so a failure here degrades residency,
        # never the render.
        try:
            from .vram_levers import free_pipeline_residue
            free_pipeline_residue(reason="%s load preflight" % self.name)
        except Exception as exc:  # noqa: BLE001 - residency is best-effort
            _LOG.warning("[%s] pre-load residue free failed (non-fatal): %s",
                         self.name, exc)

        # RESIDENCY: reuse this episode's text encoder and its empty negative.
        # Both ride ``run_graph``'s existing ``external_results`` contract --
        # ids that are legal Wire sources, are never re-executed, and are added
        # to ``keep`` so ``free_after_use`` cannot evict them. That transport is
        # already proven by the 25 tests in
        # ``tests/test_video_wrapper_bridge_external_results.py``; what is new
        # here is only WHO owns the handles and for how long.
        #
        # THE KILL SWITCH ALSO EVICTS. Flipping DMM_LTX25_ENCODER_CACHE=0 in a
        # long-running server must not leave 8.86 GiB pinned by a scope opened
        # before the flip, so a disabled cache closes any open scope rather
        # than merely declining to read it.
        external = {}
        cache_on = _encoder_cache_enabled()
        if not cache_on:
            # HARD release, not a refcount decrement -- see
            # ``release_encoder_cache``. "Off" means the memory goes, not that
            # one of several owners lets go.
            self.release_encoder_cache()
        key = self._encoder_cache_key() if cache_on else None
        scope = self._encoder_scope
        # ``"clip" in scope`` RATHER THAN BARE TRUTHINESS. An open-but-empty
        # scope is the normal state on beat 0 and after an invalidation, and
        # ``if scope:`` reads that correctly only because the dict happens to be
        # empty. The moment anything ever stores a bookkeeping key at open time,
        # bare truthiness would walk an entry that has no encoder in it. Ask the
        # question actually being asked: is there a cached CLIP here?
        if scope and "clip" in scope:
            # A MISS MUST *RELEASE*, NOT MERELY DECLINE TO READ. Leaving a
            # keyed entry in place while its replacement loads holds TWO
            # 8.86 GiB encoders at once, and if this graph then fails the stale
            # one survives to the end of the episode. So an unusable entry is
            # dropped the moment it is known to be unusable -- the SCOPE stays
            # open (the episode still owns it), only its contents go.
            stale = None
            if key is None:
                stale = "the encoder weight is unresolvable or unstattable"
            elif scope.get("key") != key:
                stale = "the encoder weight changed under the episode"
            elif not self._cached_clip_is_live(
                    scope.get("clip"), expect_cpu=self._encoder_cache_expects_cpu):
                stale = ("the cached encoder failed its liveness check"
                         + (" (CPU placement)" if self._encoder_cache_expects_cpu
                            else ""))
            if stale and scope.get("clip") is not None:
                _LOG.warning("[%s] dropping the cached text encoder -- %s",
                             self.name, stale)
            if stale:
                scope.clear()
            else:
                external["te"] = scope["clip"]
                graph.pop("te", None)
                if scope.get("neg") is not None:
                    external["neg"] = _copy_conditioning(scope["neg"])
                    graph.pop("neg", None)
        _LOG.info("[%s] encoder cache %s / negative %s (scope %s)", self.name,
                  "HIT" if "te" in external else "MISS",
                  "HIT" if "neg" in external else "MISS",
                  "open" if self._encoder_scope is not None else "none")

        # ``keep`` holds the two MODEL nodes (retained for V-4 teardown) and the
        # terminal.
        #
        # THE TEXT ENCODER'S FATE DEPENDS ON THE CACHE. On a MISS the
        # ``te`` node is in the graph and IS dropped from ``results`` once
        # ``pos`` and ``neg`` have consumed it -- but ``_harvest`` has already
        # taken a reference, so the object survives to be published. On a HIT
        # the node is not in the graph at all; the handle arrives as an
        # external, and ``run_graph`` adds every external to ``keep``, so
        # ``free_after_use`` cannot touch it.
        results = images = None
        #: Harvested DURING the graph, published only if it finishes. ``te`` is
        #: dropped from ``results`` by ``free_after_use`` the moment ``pos`` and
        #: ``neg`` have consumed it, so catching it as it lands is the only way
        #: to hold it at all -- but see the publish block for why landing here
        #: is not the same as being kept.
        pending = {}

        # WHICH node feeds the decode, read off the graph rather than named.
        # The two-stage graph wires ``refine_separate`` into it; asking the
        # graph keeps the seam correct for whatever it built, and silent (no
        # eviction) if the shape ever changes out from under it.
        _decode_feeder = None
        try:
            _samples = (graph.get(self._TERMINAL, {})
                        .get("inputs", {}).get("samples"))
            _decode_feeder = getattr(_samples, "src", None)
        except Exception:                  # noqa: BLE001 -- telemetry, never fatal
            _decode_feeder = None

        def _harvest(node_id, out):
            if node_id in ("te", "neg"):
                pending[node_id] = out
            # MAKE ROOM FOR THE DECODE, AND ONLY IF THERE IS NOT ANY.
            #
            # The terminal decode needs ~8.1 GB (R.LTX25_STAGE2_DECODE_NEEDS_MB,
            # measured). The sampler's DiT is 12-13 GB and has no further
            # consumer once the node feeding the decode has landed. On a 16 GB
            # card those two cannot coexist, so ComfyUI streams the decode and
            # it takes 400+ s instead of 34.7 s -- measured both ways on this
            # 5080, same graph, same weight, same seed.
            #
            # FIRES ONLY WHEN THE CARD IS ACTUALLY SHORT. A 32 GB box has the
            # room and evicting there would buy nothing while costing the next
            # beat a reload, which is the one real hazard of the bigger hammer.
            # The test is free VRAM against a measured need -- not a card-size
            # tier, because the thing that matters is whether the decode fits,
            # and that depends on what else this process is holding.
            if node_id == _decode_feeder:
                self._make_room_for_decode()

        execution_records = []
        graph_started = time.perf_counter()
        probe = _MC.VramPeakProbe(interval_s=0.1).start()
        try:
            results = _wb.run_graph(
                graph, classes, free_after_use=True,
                keep={"unet", "modality", self._TERMINAL},
                external_results=external, on_result=_harvest,
                audit_node_ids={
                    node_id for node_id, _cls in (
                        _TWO_STAGE_AUDIT if self._two_stage
                        else _SINGLE_STAGE_AUDIT)},
                execution_records=execution_records)
            images = results[self._TERMINAL][0]
        finally:
            render_elapsed_s = time.perf_counter() - graph_started
            peak = probe.stop()

            if results is not None:
                # Detach this shot's DiT/modality patchers directly instead of
                # retaining every shot's 13.1 GB patcher in prepared["patchers"]
                # until episode teardown.
                for nid in ("unet", "modality"):
                    out = results.get(nid)
                    obj = out[0] if out else None
                    detach = getattr(obj, "detach", None)
                    if callable(detach):
                        try:
                            detach(unpatch_all=True)
                        except TypeError:
                            detach()
                        except Exception:  # noqa: BLE001 - best-effort detach
                            pass
                results = None
            try:
                from .vram_levers import flush_comfy_models
                flush_comfy_models(reason="%s post-decode" % self.name)
            except Exception:  # noqa: BLE001 - fallback to legacy reclaim
                _wb.reclaim_idle_models(reason="%s post-decode" % self.name)
        if images is None:
            raise _wb.GraphExecutionError(
                "%s: run_graph produced no terminal image" % self.name)
        try:
            _assert_two_stage_execution(execution_records, length,
                                        single_stage=not self._two_stage)
        except RuntimeError as exc:
            raise _wb.GraphExecutionError(str(exc)) from exc
        # THE LINE SAYS WHICH GRAPH RAN, because this is the line a reader
        # greps to find out what a lane actually did (the RunPod install
        # runbook counts "TWO-STAGE PASS nodes=3 decode=1664x960" in the
        # server log).
        _LOG.info(
            "[DMM video] %s %s PASS nodes=%d decode=%dx%d "
            "render_elapsed_s=%.3f",
            self.name, "TWO-STAGE" if self._two_stage else "SINGLE-STAGE",
            len(_TWO_STAGE_AUDIT if self._two_stage else _SINGLE_STAGE_AUDIT),
            self._output_canvas()[0], self._output_canvas()[1],
            render_elapsed_s)

        # PUBLISH ON GRAPH SUCCESS, and only whole.
        #
        # THE BOUNDARY IS NAMED PRECISELY BECAUSE A REVIEW LANE CORRECTED AN
        # EARLIER, LOOSER CLAIM HERE. This point is "the graph produced a
        # terminal image" -- NOT "the render completed": the frame-count
        # invariant, the tail trim and the ffprobe silent-clip proof all still
        # lie below. Publishing here means the CONDITIONING and the ENCODER are
        # known good, which is all this cache holds; a later ffprobe failure
        # says nothing about either.
        #
        # NOT from inside ``on_result``, which is where it wants to go. That
        # hook fires the instant each node lands, so publishing there commits a
        # PARTIAL transaction -- state harvested from a graph that then died.
        # (An earlier version of this comment justified that with "holding
        # 8.86 GiB into the retry"; there IS no retry -- ``render_shot``
        # classifies and re-raises, ``render_driver.py:3435-3447``. The real
        # cost of publishing early is committing state from an unsuccessful
        # graph; the real cost of publishing late is one extra load after a
        # failure. The second is the cheaper mistake.)
        #
        # WHOLE, TOO: a scope that published ``te`` without ``neg`` would take
        # the encoder reload off the clock while still paying the negative
        # encode every shot -- a half-cache whose logs read like a working one.
        scope = self._encoder_scope
        if key is not None and scope is not None:
            clip_out = pending.get("te") or external.get("te")
            neg_out = pending.get("neg") or scope.get("neg")
            if clip_out is not None and neg_out is not None:
                scope.update({"key": key, "clip": clip_out, "neg": neg_out})

        frames = _wb.images_to_uint8(images)
        images = None  # release ~1.86 GB float32 tensor before ffmpeg encode
        # THE PIPELINE INVARIANT, before any trim. The graph was asked for
        # exactly ``length`` frames, so any other count means a node snapped
        # somewhere we did not plan for -- and finding that out after the trim
        # would be indistinguishable from a trim bug.
        if len(frames) != length:
            raise _wb.GraphExecutionError(
                "%s asked its graph for %d frame(s) and decoded %d. NO "
                "FALLBACK -- padding the difference is how a render that did "
                "not happen gets counted as one" % (self.name, length,
                                                    len(frames)))

        # THE TAIL TRIM, in real delivered frames: drop the surplus in order.
        # No mirror, no loop, no held frame. An ask at or above the rung is left
        # whole, and an ask of 0 (an unsized beat) is not a trim instruction.
        if 0 < target_frames < length:
            frames = frames[:target_frames]
            _LOG.info(
                "[DMM video] %s tail trim: delivered %d of %d frame(s) "
                "(ratio %.3f) @ %dx%d", self.name, len(frames), length,
                len(frames) / float(length), self._output_canvas()[0],
                self._output_canvas()[1])

        out_path = otr_engine_tmp_mp4("dmm_%s_" % self.name)
        path, n = _wb.encode_frames_to_silent_mp4(frames, out_path,
                                                  self.target_fps)
        frames = None
        # PROVE the silent bt709/yuv420p contract on the file we just wrote
        # (G5.1). This lane's model genuinely produces audio, so "silent by
        # construction" is exactly the kind of claim that survives a graph edit
        # it should not survive.
        validate_silent_clip_contract(ffprobe_clip_fields(path),
                                      self.target_fps)
        _LOG.info("[%s] render-window VRAM peak: %s MB", self.name,
                  int(peak) if peak is not None else "unknown")

        raw = {
            "out_path": path, "frame_count": n, "vram_peak_mb": peak,
            "render_elapsed_s": render_elapsed_s,
            "recipe": (R.LTX25_TWO_STAGE_RECIPE_ID if self._two_stage
                       else R.LTX25_SINGLE_STAGE_RECIPE_ID),
            "unet": os.path.basename(str(self._dit_name())),
            "quant": self._quant_label(), "use_lora": False,
            "canvas": "%dx%d" % self._output_canvas(),
            # THE HONESTY RECEIPTS, and ``native_frame_count`` is EQUAL to the
            # delivered count on this lane -- always, trimmed or not.
            #
            # THIS WAS WRONG IN THE FIRST DRAFT and the bug is worth recording
            # because no test caught it. It stamped the pre-trim RUNG, so a
            # 50-frame delivery advertised 97 native frames. ``acceptance.py``
            # is explicit that manufactured frames are APPENDED AT THE TAIL and
            # a segment's real frames are the prefix ``[0, native)``, so
            # native > delivered is not merely odd -- it is an over-claim of
            # exactly the shape a padding lane makes, and the grader compares
            # the two directly. This lane manufactures NOTHING: it renders the
            # rung and cuts surplus real frames off the end, so every frame
            # delivered is genuine and native == delivered is the only true
            # statement. ``tests/test_frame_receipt_conformance.py`` could not
            # see it because its ``_RAW`` stub never exercises the trim branch.
            "native_frame_count": n,
            "extension_mode": "none",
        }
        return raw

    def canonicalize(self, raw, request, profile):
        """The silent CanonicalClip dict, with silence PROVED at the seam where
        the literal is written -- not inherited from the render call.

        A declaration checking a declaration proves nothing (lesson L4), and
        this lane is precisely the case the lesson was written for: the model
        emits audio and ComfyUI ships a decoder for it. Re-probing here means
        ``has_audio: False`` is a fact about the bytes on disk.
        """
        raw = raw or {}
        path = raw.get("out_path", "")
        if path:
            validate_silent_clip_contract(ffprobe_clip_fields(path),
                                          self.target_fps)
        return self._clip_from_raw(raw, request)

    def _clip_from_raw(self, raw, request):
        """PURE: shape a render result into the silent CanonicalClip dict.

        SPLIT OUT OF ``canonicalize`` DELIBERATELY, and the registry-walk that
        forced it was right to. ``tests/test_frame_receipt_conformance.py``
        drives EVERY registered engine through this exact hook with a stub raw
        and no file on disk, so that a new lane cannot ship a clip row nothing
        can grade -- the fourth armed-consumer-without-a-producer defect in one
        week is what put that walk there. With the shaping inlined in
        ``canonicalize`` the walk could only reach it by going through the
        ffprobe, which cannot run on a stub path, so this lane's receipts were
        effectively untestable off-box.

        The division of labour is the point: this method is pure and provable
        on CPU, and ``canonicalize`` above it does the one thing that needs a
        real file -- proving the silence it is about to write down.
        """
        get = request.get if isinstance(request, dict) else (
            lambda k, d=None: getattr(request, k, d))
        raw = raw or {}
        path = raw.get("out_path", "")
        return {
            "clip_id": get("shot_id") or get("request_id") or "ltx25_clip",
            "type": "video", "path": path,
            "container": "mp4", "codec": "h264", "pixel_format": "yuv420p",
            "fps": int(self.target_fps),
            "frame_count": int(raw.get("frame_count", 0) or 0),
            "has_audio": False,
            "color_primaries": "bt709", "transfer": "bt709", "matrix": "bt709",
            "engine_id": self.name, "family": self.family,
            "vram_peak_mb": raw.get("vram_peak_mb"),
            "recipe": raw.get("recipe"), "unet": raw.get("unet"),
            "quant": raw.get("quant"), "use_lora": raw.get("use_lora"),
            "render_canvas": raw.get("canvas"),
            "render_elapsed_s": raw.get("render_elapsed_s"),
            "native_frame_count": raw.get("native_frame_count"),
            "extension_mode": raw.get("extension_mode"),
        }

    def _free_vram_after_eviction_mb(self, floor_mb):
        """Free VRAM after the eviction: ONE reading (operator 2026-09-26).

        No polling: the release lands before the first read (every settle
        line on both boxes read "never moved"), and the figure only decides
        what gets LOGGED -- the info line, or one of the warnings after it.
        Nothing shortens, skips or refuses the decode on it (operator ruling:
        only an OOM decides). An early reading can only under-report there,
        which at worst logs a "decode starts short" warning a settled
        reading would not have.

        An unreadable card reports ``floor_mb``, the pre-eviction reading,
        rather than None."""
        now = _MC.free_vram_mb()
        _LOG.info("[DMM video] %s: free VRAM after eviction %s (one reading)",
                  self.name, "unreadable" if now is None else "%.0f MB" % now)
        return floor_mb if now is None else now

    def _total_vram_mb(self):
        """Card capacity, or None. `free_vram_mb` reads it and throws it away."""
        try:
            import torch
            if torch.cuda.is_available():
                return float(torch.cuda.mem_get_info()[1]) / (1024.0 * 1024.0)
        except Exception:                   # noqa: BLE001 -- telemetry only
            return None
        return None

    def _make_room_for_decode(self):
        """Evict before the terminal decode, IF the card is short.

        MEASURED ON A 16 GB RTX 5080, same graph, same weight, same seed, the
        only difference being this call:

            decode, transformer still resident   400+ s, killed, never finished
            decode, after this eviction           34.7 s
            whole two-stage render               196.3 s, foley muxed

        WHAT ACTUALLY HOLDS THE MEMORY. `unload_all_models` DOES own a staged
        model: `detach()` -> the dynamic `unpatch_model` override
        (`comfy/model_patcher.py:2132`) -> `partially_unload_ram(1e32)` for the
        pinned host memory and `partially_unload(None, 1e32)` ->
        `vbar.free_memory(1e32)` for the staged VRAM.

        What it does NOT own is the aimdo CAST BUFFERS -- one reservation per
        offload stream in `STREAM_AIMDO_CAST_BUFFERS`, which grows and never
        shrinks. On an 8 GB card that is most of what stays behind, and only
        `reset_cast_buffers()` clears it. PROVEN on the 4060 at 1 s sampling:
        6469 -> 789 MiB, about 5.7 GB returned in three seconds, where the same
        card without this call sat at a flat 7910 MiB for sixteen minutes.

        ORDER MATTERS AND IS NOT OBVIOUS. `reset_cast_buffers` runs FIRST
        because its per-model half walks `current_loaded_models`
        (`model_management.py:1453`) and `unload_all_models` POPS that list
        (`:910`). Calling unload first leaves an empty list and that half
        silently does nothing. Found by a cursor review.

        WHY THE 5080 NEVER NEEDED THE SECOND CALL: there the transformer FITS,
        so it is resident and patcher-owned and the ordinary unload frees it.
        Eviction and streaming are mutually exclusive by construction -- on the
        card where you most need to evict, the thing you are reaching for is
        not held where you are looking."""
        free_mb = _MC.free_vram_mb()
        if free_mb is None:
            return                          # CPU box / unit tests: nothing to evict
        need = getattr(R, "LTX25_STAGE2_DECODE_NEEDS_MB", 8300)
        if free_mb >= need:
            _LOG.info(
                "[DMM video] %s: decode has room (%.0f MB free >= %d MB "
                "needed); leaving models resident", self.name, free_mb, need)
            return

        reset_ok = False
        try:
            import comfy.model_management as mm
            reset = getattr(mm, "reset_cast_buffers", None)
            if callable(reset):
                reset()                     # FIRST -- see the docstring on order
                reset_ok = True
            mm.unload_all_models()
            mm.soft_empty_cache()
        except Exception as exc:            # noqa: BLE001 -- a saving, never a failure
            _LOG.warning(
                "[DMM video] %s: could not evict before decode (%r); the "
                "decode will run under whatever is resident", self.name, exc)
            return

        # TELEMETRY MUST NOT KILL THE GRAPH. This call sits outside the
        # eviction's own try/except, and it calls into torch -- a raise here
        # would escape `_harvest` and take the render with it, over a number
        # that only reaches a log line.
        #
        # `Exception`, NOT `BaseException`, and the distinction is load-bearing
        # rather than stylistic. ComfyUI declares
        # `InterruptProcessingException(BaseException)`
        # (`comfy/model_management.py`) specifically so that the `except
        # Exception` handlers scattered through node code cannot swallow a
        # user's Cancel. Catching BaseException here is the one thing that
        # would put this helper in that category. It happens not to intercept
        # Cancel today, because nothing in this call path reaches one of
        # ComfyUI's interrupt checkpoints -- but that is an accident of what
        # the helper calls, not a property to rely on, and BaseException also
        # eats KeyboardInterrupt on the synchronous diagnostic paths.
        #
        # AND AN EARLIER COMMENT HERE CLAIMED THIS GUARDS A DRIVER WEDGE. It
        # does not and cannot: a wedged `torch.cuda.synchronize()` never
        # returns and never raises, so no `except` clause of any breadth
        # rescues the thread. Nothing bounds the synchronize, and that is an
        # accepted risk, not a handled one.
        try:
            after_mb = self._free_vram_after_eviction_mb(free_mb)
        except Exception as exc:            # noqa: BLE001 -- telemetry only
            _LOG.warning(
                "[DMM video] %s: could not read free VRAM after eviction (%r); "
                "reporting the pre-eviction figure", self.name, exc)
            after_mb = free_mb
        total_mb = self._total_vram_mb()     # already best-effort internally
        _LOG.info(
            "[DMM video] %s: EVICTED before decode -- %.0f MB free -> %.0f MB "
            "(needed %d, total %s, aimdo cast buffers %s)", self.name, free_mb,
            after_mb if after_mb is not None else -1.0, need,
            ("%.0f MB" % total_mb) if total_mb else "unknown",
            "reset" if reset_ok else "NOT AVAILABLE on this ComfyUI")

        if after_mb is None or after_mb >= need:
            return

        # NEVER REFUSE ON A NUMBER. ONLY AN OOM DECIDES.
        # (operator directive, 2026-09-23 -- hard.) In his words: "we should
        # never refuse on numbers, only OOM decided... I don't want any probes
        # flagging and dying for VRAM measurements, an OOM is the final
        # determinant."
        #
        # THE ASYMMETRY IS THE WHOLE ARGUMENT. A real OOM names the allocation
        # that failed and the size it wanted: ground truth, and it says exactly
        # how far to shrink a tile. A numeric refusal produces a number the
        # guard invented about a render that never ran (a predicted-shortfall
        # refusal here was wrong three times in one afternoon, always in the
        # pessimistic direction). And the expensive failure this guard was built
        # against -- the 968 s thrash -- was residency, which the eviction above
        # fixes; it was never an OOM.
        #
        # So this is a WARNING and nothing more. The decode proceeds, and CUDA
        # gets to answer.
        #
        # AN UNREACHABLE NEED IS NOT A SHORTFALL. `need` is 8300 MB, measured
        # on a free 16 GB card. A 4060 holds 8188 MiB in TOTAL, so on that card
        # `after_mb >= need` can never be true and the warning would fire on
        # EVERY successful eviction -- including the one that returned 5.7 GB.
        # Grading the right number against an impossible bar reads as failure
        # just the same as a wrong number would.
        if total_mb is not None and need > total_mb:
            _LOG.warning(
                "[DMM video] %s: this card cannot reach the measured need at "
                "any residency -- %.0f MB total against %d MB needed, and "
                "%.0f MB free after eviction. Nothing is wrong with the "
                "eviction; the decode geometry is too big for this card. The "
                "answer is a smaller decode, not more eviction. Proceeding: "
                "only a real OOM decides, and its error names the allocation "
                "to shrink to.",
                self.name, total_mb, need, after_mb)
            return
        _LOG.warning(
            "[DMM video] %s: decode starts SHORT -- %.0f MB free against %d MB "
            "measured need. Proceeding anyway: only a real OOM decides. If "
            "this OOMs, the error names the allocation that failed and that is "
            "the number to shrink the decode geometry to.",
            self.name, after_mb, need)

    def _retain_model_patchers(self, results, prepared):
        """V-4: keep the MODEL patchers the graph produced so teardown can
        ``detach(unpatch_all=True)`` them. Best-effort, never raises."""
        bucket = prepared.setdefault("patchers", self._patchers) \
            if isinstance(prepared, dict) else self._patchers
        seen = {id(p) for p in bucket}
        for nid in ("unet", "modality"):
            out = results.get(nid)
            if not out:
                continue
            obj = out[0]
            if id(obj) not in seen and callable(getattr(obj, "detach", None)):
                bucket.append(obj)
                seen.add(id(obj))

    # ---- pure helpers (CPU-testable; no wrapper, no heavy import) ----
    @staticmethod
    def _ref_path(ref):
        """Pull a filesystem path out of an asset ref that may be a bare string
        OR a mapping carrying a ``path`` key."""
        if not ref:
            return ""
        if isinstance(ref, str):
            return ref
        if isinstance(ref, dict):
            return ref.get("path") or ""
        return getattr(ref, "path", "") or ""

    def _canvas_dims(self, request):
        get = request.get if isinstance(request, dict) else (
            lambda k, d=None: getattr(request, k, d))
        canvas = get("canvas") or {}
        c_get = canvas.get if isinstance(canvas, dict) else (
            lambda k, d=None: getattr(canvas, k, d))
        return int(c_get("w", 0) or 0), int(c_get("h", 0) or 0)

    def _build_render_request(self, request):
        """Pure: the normalized inference request this graph consumes."""
        get = request.get if isinstance(request, dict) else (
            lambda k, d=None: getattr(request, k, d))
        timing = get("timing") or {}
        t_get = timing.get if isinstance(timing, dict) else (
            lambda k, d=None: getattr(timing, k, d))
        seeds = get("seed_bundle") or {}
        s_get = seeds.get if isinstance(seeds, dict) else (
            lambda k, d=None: getattr(seeds, k, d))
        assets = get("asset_refs") or {}
        init_image = (assets.get("init_image") or ""
                      if isinstance(assets, dict) else "")
        return {
            "init_image": self._ref_path(init_image),
            "text_prompt": get("text_prompt") or "",
            "fps": int(self.target_fps),
            "target_frame_count": int(t_get("target_frame_count", 0) or 0),
            "seed": int(s_get("request_seed", 0) or 0),
        }


class Ltx25Video24gbEngine(Ltx25VideoEngine):
    """24 GB AND UP, any modern NVIDIA: the same silent two-stage lane on the
    int8 DiT.

    OTR ships int8 only on its 24 GB foley and mime lanes; this class is the
    silent twin DMM needs. Everything except the weight is inherited, so the
    recipe, canvas, frame contract and encoder placement are identical. See
    ``LTX25_NATIVE_DIT_WIDE`` for why int8 (measured on a 4090 and an RTX PRO
    4500, portable across Turing and later).
    """

    name = "ltx25_video_24gb"
    _native_dit = LTX25_NATIVE_DIT_WIDE


__all__ = ["Ltx25VideoEngine", "Ltx25Video24gbEngine",
           "LTX25_NATIVE_DIT_16GB", "LTX25_NATIVE_DIT_WIDE",
           "LTX25_NATIVE_TEXT_ENCODER"]
