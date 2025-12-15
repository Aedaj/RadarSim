"""Convenience frequency bands (you can set fc to anything, this is just a helper)."""

BANDS_HZ = {
    "HF":  (3e6, 30e6),
    "VHF": (30e6, 300e6),
    "UHF": (300e6, 1e9),
    "L":   (1e9, 2e9),
    "S":   (2e9, 4e9),
    "C":   (4e9, 8e9),
    "X":   (8e9, 12e9),
    "Ku":  (12e9, 18e9),
    "K":   (18e9, 27e9),
    "Ka":  (27e9, 40e9),
    "W":   (75e9, 110e9),
}
