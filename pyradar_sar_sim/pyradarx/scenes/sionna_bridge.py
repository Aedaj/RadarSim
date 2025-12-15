"""Optional bridge to Sionna RT.

This file is *not* required for the core simulator. It's an adapter so you can:
1) Ray trace a scene with Sionna RT (Mitsuba 3 under the hood),
2) Extract path delays/amplitudes (CIR),
3) Use those paths as a physically-consistent propagation model inside a SAR raw-data simulator.

If Sionna isn't installed, importing this module will raise an ImportError with guidance.
"""

from __future__ import annotations

def ensure_sionna():
    try:
        import sionna  # noqa: F401
    except Exception as e:
        raise ImportError(
            "Sionna not found. Install it in your environment (see NVlabs Sionna docs).\n"
            "This project keeps Sionna integration optional so the rest runs anywhere."
        ) from e

def example_notes():
    return {
        "what_to_do": [
            "Create a sionna.rt.Scene (load from Blender/OBJ, assign RadioMaterials). ",
            "Define Tx/Rx positions for each pulse along the SAR track.",
            "Use the PathSolver to compute paths (LOS, reflections, optionally diffraction). ",
            "Convert paths to delays tau_k and complex gains a_k.",
            "For each pulse, synthesize received signal as sum_k a_k * s_tx(t - tau_k) * exp(-j2π f_c tau_k)."
        ]
    }
