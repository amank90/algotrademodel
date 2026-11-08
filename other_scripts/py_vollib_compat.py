"""Enable py_vollib on Python 3.13+ (py_lets_be_rational imports _testcapi)."""

from __future__ import annotations

import sys
import types


def enable_py_vollib() -> None:
    """Patch missing _testcapi so py_lets_be_rational / py_vollib can import."""
    if "_testcapi" not in sys.modules:
        stub = types.ModuleType("_testcapi")
        stub.DBL_MIN = sys.float_info.min
        stub.DBL_MAX = sys.float_info.max
        sys.modules["_testcapi"] = stub
