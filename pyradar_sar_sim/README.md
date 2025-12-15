# pyradarx (SAR simulator core)

Humans keep trying to reinvent MATLAB in Python. Here's a sane starting point.

What you get:
- Vector-geometry monostatic SAR raw I/Q simulation for **point targets**
- Range compression (matched filter)
- **Backprojection** image formation (2D and 3D slabs)
- Optional mesh ray-tracing reflectivity maps (geometry-first), inspired by Auer/Hinz/Bamler

What you *don't* magically get for free:
- Full-blown EM scattering physics (KA/SPM etc) for arbitrary rough surfaces
- Production-grade range-Doppler / chirp-scaling processors for every imaging mode
- A complete CUDA-accelerated ray tracer baked into this repo (use Sionna RT for that)

Install deps: numpy, scipy, matplotlib, trimesh

Run examples:
- `python examples/sar_point_targets.py`
- `python examples/raytrace_reflectivity_map.py`
