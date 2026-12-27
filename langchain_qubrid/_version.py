"""Version of the installed package."""

from importlib import metadata

try:
    __version__ = metadata.version("langchain-qubrid")
except metadata.PackageNotFoundError:
    __version__ = "0.0.0"
