"""Research for European options and explicitly synthetic market experiments."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("volmm-research")
except PackageNotFoundError:
    __version__ = "0.7.1"
