from importlib.metadata import PackageNotFoundError, version

from microtriad import diversity, io, network, preprocess, simulate
from microtriad.errors import ConfigError, DataError, MicroTriadError, Notice

try:
    __version__ = version("microtriad")
except PackageNotFoundError:  # pragma: no cover - only without installation
    __version__ = "0+unknown"

__all__ = [
    "ConfigError",
    "DataError",
    "MicroTriadError",
    "Notice",
    "__version__",
    "diversity",
    "io",
    "network",
    "preprocess",
    "simulate",
]
