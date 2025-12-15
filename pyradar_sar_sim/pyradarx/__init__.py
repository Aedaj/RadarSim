"""pyradarx: practical radar + SAR simulation toolkit (Python).

Core features:
- pulsed LFM waveform generation
- raw I/Q simulation for monostatic SAR
- range compression (matched filtering)
- image formation via backprojection (2D and 3D slabs)
- optional geometry-first reflectivity-map simulation via mesh ray tracing

This is intentionally written to be hackable.
"""

from .radar.config import RadarConfig
from .radar.platform import Platform
from .radar.targets import PointTarget, TargetScene
from .sar.backprojection import backproject_2d, backproject_3d
from .sar.processing import range_compress
