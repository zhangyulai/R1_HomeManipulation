"""Register the import names referenced by byte-identical experiment modules."""

from importlib import import_module
import sys

from scripts.layout import PACKAGES

for _key, _package in PACKAGES.items():
    _module = import_module(f"v6.core.{_package}")
    if sys.modules.setdefault(_key, _module) is not _module:
        raise ImportError(f"Unexpected module already loaded: {_key}")
