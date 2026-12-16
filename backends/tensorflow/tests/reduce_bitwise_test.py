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

"""Test GX num.ReduceBitwise{And,Or,Xor} with a TensorFlow backend."""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfReduceBitwiseTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _eval_modes(self, fn, *args):
    return [
        fn(*args),
        tf.function(fn)(*args),
        tf.function(fn, jit_compile=True)(*args),
    ]

  def test_bitwise_and(self):
    for res in self._eval_modes(
        gxtftests.ReduceBitwiseAndAxis0Int32,
        tf.constant([7, 3, 2], dtype=tf.int32),
    ):
      self.assertEqual(res.dtype, tf.int32)
      self.assertEqual(res.shape, ())
      self.assertAllEqual(res, 2)

    for res in self._eval_modes(
        gxtftests.ReduceBitwiseAndNoAxesUint64,
        tf.constant([1, 2, 4], dtype=tf.uint64),
    ):
      self.assertEqual(res.dtype, tf.uint64)
      self.assertAllEqual(res, [1, 2, 4])

    # Verify high bits / negative signed values preserve exact two's complement.
    neg_i32 = tf.constant([[-1, -2], [-3, -4]], dtype=tf.int32)
    for res in self._eval_modes(gxtftests.ReduceBitwiseAndAxis0Int32_2D, neg_i32):
      self.assertEqual(res.dtype, tf.int32)
      self.assertAllEqual(res, [-3, -4])

    hi_u64 = tf.constant(
        [[(1 << 63) | 7, 0xFFFFFFFFFFFFFFFF], [(1 << 63) | 3, (1 << 63) | 1]],
        dtype=tf.uint64,
    )
    for res in self._eval_modes(gxtftests.ReduceBitwiseAndAxis0Uint64, hi_u64):
      self.assertEqual(res.dtype, tf.uint64)
      self.assertAllEqual(res, [(1 << 63) | 3, (1 << 63) | 1])

  def test_bitwise_or(self):
    x_u32 = tf.constant([[3], [12], [17]], dtype=tf.uint32)
    for res in self._eval_modes(gxtftests.ReduceBitwiseOrAll2DUint32, x_u32):
      self.assertEqual(res.dtype, tf.uint32)
      self.assertEqual(res.shape, ())
      self.assertAllEqual(res, 31)

    x_u64 = tf.constant(
        [[1, 1 << 63], [0xF0, 0x0F]], dtype=tf.uint64
    )
    for res in self._eval_modes(gxtftests.ReduceBitwiseOrAxis1Uint64, x_u64):
      self.assertEqual(res.dtype, tf.uint64)
      self.assertAllEqual(res, [(1 << 63) | 1, 0xFF])

  def test_bitwise_xor(self):
    x_i64 = tf.constant([[3], [12], [17]], dtype=tf.int64)
    for res in self._eval_modes(gxtftests.ReduceBitwiseXorAxis0Int64, x_i64):
      self.assertEqual(res.dtype, tf.int64)
      self.assertAllEqual(res, [30])

    x_u64 = tf.constant(
        [[0xF0F0F0F00F0F0F0F, 0xFFFFFFFFFFFFFFFF], [0x0F0F0F0FF0F0F0F0, 1]],
        dtype=tf.uint64,
    )
    expected = (
        0xF0F0F0F00F0F0F0F ^ 0xFFFFFFFFFFFFFFFF ^ 0x0F0F0F0FF0F0F0F0 ^ 1
    )
    for res in self._eval_modes(gxtftests.ReduceBitwiseXorAll2DUint64, x_u64):
      self.assertEqual(res.dtype, tf.uint64)
      self.assertAllEqual(res, expected)

  def test_empty_dimension_identities(self):
    empty_i32 = tf.constant(np.empty((0, 2), dtype=np.int32), dtype=tf.int32)
    for res in self._eval_modes(
        gxtftests.ReduceBitwiseAndAxis0Int32_2D, empty_i32
    ):
      self.assertEqual(res.dtype, tf.int32)
      self.assertAllEqual(res, [-1, -1])
    for res in self._eval_modes(gxtftests.ReduceBitwiseOrAxis0Int32, empty_i32):
      self.assertAllEqual(res, [0, 0])
    for res in self._eval_modes(
        gxtftests.ReduceBitwiseXorAxis0Int32, empty_i32
    ):
      self.assertAllEqual(res, [0, 0])

    empty_u32 = tf.constant(np.empty((0, 2), dtype=np.uint32), dtype=tf.uint32)
    for res in self._eval_modes(
        gxtftests.ReduceBitwiseAndAxis0Uint32, empty_u32
    ):
      self.assertEqual(res.dtype, tf.uint32)
      self.assertAllEqual(res, [0xFFFFFFFF, 0xFFFFFFFF])

    empty_i64 = tf.constant(np.empty((0, 2), dtype=np.int64), dtype=tf.int64)
    for res in self._eval_modes(
        gxtftests.ReduceBitwiseAndAxis0Int64, empty_i64
    ):
      self.assertEqual(res.dtype, tf.int64)
      self.assertAllEqual(res, [-1, -1])

    empty_u64 = tf.constant(np.empty((0, 2), dtype=np.uint64), dtype=tf.uint64)
    for res in self._eval_modes(
        gxtftests.ReduceBitwiseAndAxis0Uint64, empty_u64
    ):
      self.assertEqual(res.dtype, tf.uint64)
      self.assertAllEqual(res, [0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF])


if __name__ == "__main__":
  absltest.main()
