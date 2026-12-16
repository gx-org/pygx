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

"""Test GX math.BitCount and math.Clz with a TensorFlow backend."""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfBitsTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _eval_modes(self, fn, *args):
    return [
        fn(*args),
        tf.function(fn)(*args),
        tf.function(fn, jit_compile=True)(*args),
    ]

  def test_bitcount(self):
    cases = [
        (gxtftests.BitCountInt32, tf.int32, 7, 3),
        (
            gxtftests.BitCountInt32,
            tf.int32,
            [0, -1, 0x55555555, -2147483648],
            [0, 32, 16, 1],
        ),
        (
            gxtftests.BitCountInt64,
            tf.int64,
            [0, -1, 0x5555555555555555, -(1 << 63)],
            [0, 64, 32, 1],
        ),
        (
            gxtftests.BitCountUint32,
            tf.uint32,
            [0, 1, 0xFFFFFFFF],
            [0, 1, 32],
        ),
        (
            gxtftests.BitCountUint64,
            tf.uint64,
            [0, 1, 0xF0F0F0F00F0F0F0F, 0xFFFFFFFFFFFFFFFF],
            [0, 1, 32, 64],
        ),
    ]
    for gx_fn, dtype, vals, want in cases:
      with self.subTest(dtype=dtype, vals=vals):
        x = tf.constant(vals, dtype=dtype)
        expected = tf.constant(want, dtype=dtype)
        for res in self._eval_modes(gx_fn, x):
          self.assertEqual(res.dtype, dtype)
          self.assertAllEqual(res, expected)

  def test_clz(self):
    cases = [
        (gxtftests.ClzInt32, tf.int32, 1, 31),
        (
            gxtftests.ClzInt32,
            tf.int32,
            [0, -1, 16, 1, -2147483648, 0x7FFFFFFF],
            [32, 0, 27, 31, 0, 1],
        ),
        (
            gxtftests.ClzInt64,
            tf.int64,
            [0, -1, 1, 1 << 32, -(1 << 63)],
            [64, 0, 63, 31, 0],
        ),
        (
            gxtftests.ClzUint32,
            tf.uint32,
            [0, 1, 16, 0x80000000],
            [32, 31, 27, 0],
        ),
        (
            gxtftests.ClzUint64,
            tf.uint64,
            [0, 1, 1 << 63, 1 << 32],
            [64, 63, 0, 31],
        ),
    ]
    for gx_fn, dtype, vals, want in cases:
      with self.subTest(dtype=dtype, vals=vals):
        x = tf.constant(vals, dtype=dtype)
        expected = tf.constant(want, dtype=dtype)
        for res in self._eval_modes(gx_fn, x):
          self.assertEqual(res.dtype, dtype)
          self.assertAllEqual(res, expected)

  def test_empty_and_2d(self):
    empty = tf.constant(np.empty((0, 2), dtype=np.uint32), dtype=tf.uint32)
    for gx_fn in (gxtftests.BitCountUint32, gxtftests.ClzUint32):
      for res in self._eval_modes(gx_fn, empty):
        self.assertEqual(res.dtype, tf.uint32)
        self.assertEqual(res.shape, (0, 2))

    x2d = tf.constant([[0, 1], [3, -1]], dtype=tf.int32)
    for res in self._eval_modes(gxtftests.BitCountInt32, x2d):
      self.assertAllEqual(res, [[0, 1], [2, 32]])
    for res in self._eval_modes(gxtftests.ClzInt32, x2d):
      self.assertAllEqual(res, [[32, 31], [30, 0]])


if __name__ == "__main__":
  absltest.main()
