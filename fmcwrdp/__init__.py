"""fmcwrdp - FMCW radar range-Doppler / CFAR processor: bit-exact golden model and tooling.

The numerical model in this package mirrors the synthesizable RTL in ``rtl/`` bit for bit.
"""
__version__ = "1.0.0"
__all__ = ["config", "fxp", "roms", "scene", "golden", "cfar_theory", "calibrate", "detect", "rtl", "rtl_tests"]
