"""Internal package for Data Media Machine 4.0.

Planned layout (filled in sprint by sprint):
  dmm/_shared/   modules copied from ComfyUI-OldTimeRadio (env, ffmpeg, proc,
                 gpu_residency, pathbudget, host_caps, node_progress), each
                 with a header naming the OTR commit it came from
  dmm/_video/    LTX-2.5 silent lane, recipe, wrapper bridge, frame contract
  dmm/providers/ data and camera adapters behind one registry
  dmm/nodes/     the ComfyUI node classes
"""
