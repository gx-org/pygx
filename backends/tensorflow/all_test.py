# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Runs Go TensorFlow backend tests inside a Python test process.

Imports TensorFlow before calling the cgo-exported `gxtf_gxtests_main` entry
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
_c_lib.gxtf_gxtests_main.argtypes = []
_c_lib.gxtf_gxtests_main.restype = None


def main() -> None:
  sys.stdout.flush()
  sys.stderr.flush()
  _c_lib.gxtf_gxtests_main()
  raise RuntimeError("gxtf_gxtests_main returned unexpectedly")


if __name__ == "__main__":
  main()
