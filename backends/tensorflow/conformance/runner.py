"""Runs a GX conformance test suite on the TensorFlow backend in Python.

Imports TensorFlow before calling the cgo-exported `gxtf_conformance_main` entry
point via `ctypes.CDLL(None)`, which releases the GIL so Go can call back into
Python.

Limitations:
  - Go's `testing.Main` exits directly via `os.Exit`, so Python `atexit`
    handlers do not run.
  - Blaze test sharding is not supported.
  - Per-case XML reports are not generated; Blaze uses the process exit code
    and Go's `--- FAIL` lines appear in the test log.
"""

import ctypes
import sys

import tensorflow  # pylint: disable=unused-import

_c_lib = ctypes.CDLL(None)
_c_lib.gxtf_conformance_main.argtypes = [ctypes.c_char_p]
_c_lib.gxtf_conformance_main.restype = None


def run(package: str) -> None:
  """Runs the conformance tests for `package` and exits with its status."""
  sys.stdout.flush()
  sys.stderr.flush()
  _c_lib.gxtf_conformance_main(package.encode("utf-8"))
  raise RuntimeError("gxtf_conformance_main returned unexpectedly")
