"""External Sparkrun runtime plugin for Sparkles on NVIDIA DGX Spark GB10."""

from __future__ import annotations

from .runtime import SparklesRuntime

__version__ = "0.1.0"
SPARKRUN_PLUGIN_API_VERSION = 1
SPARKRUN_PLUGIN_SCAN_SUBMODULES = False

__all__ = [
    "SparklesRuntime",
    "__version__",
    "SPARKRUN_PLUGIN_API_VERSION",
    "SPARKRUN_PLUGIN_SCAN_SUBMODULES",
]
