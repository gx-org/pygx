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

"""Test GX num.ReduceLogical{And,Or,Xor} with a TensorFlow backend."""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfReduceLogicalTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _eval_modes(self, fn, *args):
    return [
        fn(*args),
        tf.function(fn)(*args),
        tf.function(fn, jit_compile=True)(*args),
    ]

  def test_logical_and(self):
    x = tf.constant([[True, False], [True, True]], dtype=tf.bool)
    for res in self._eval_modes(gxtftests.ReduceLogicalAndNoAxes, x):
      self.assertEqual(res.dtype, tf.bool)
      self.assertAllEqual(res, [[True, False], [True, True]])
    for res in self._eval_modes(gxtftests.ReduceLogicalAndAxis0, x):
      self.assertAllEqual(res, [True, False])
    for res in self._eval_modes(gxtftests.ReduceLogicalAndAxis1, x):
      self.assertAllEqual(res, [False, True])
    for res in self._eval_modes(gxtftests.ReduceLogicalAndAll2D, x):
      self.assertEqual(res.shape, ())
      self.assertAllEqual(res, False)

    all_true = tf.constant([[True, True], [True, True]], dtype=tf.bool)
    for res in self._eval_modes(gxtftests.ReduceLogicalAndAll2D, all_true):
      self.assertAllEqual(res, True)

  def test_logical_or(self):
    x = tf.constant([[True, False], [False, False]], dtype=tf.bool)
    for res in self._eval_modes(gxtftests.ReduceLogicalOrAxis0, x):
      self.assertEqual(res.dtype, tf.bool)
      self.assertAllEqual(res, [True, False])
    for res in self._eval_modes(gxtftests.ReduceLogicalOrAxis1, x):
      self.assertAllEqual(res, [True, False])
    for res in self._eval_modes(gxtftests.ReduceLogicalOrAll2D, x):
      self.assertEqual(res.shape, ())
      self.assertAllEqual(res, True)

    all_false = tf.constant([[False, False], [False, False]], dtype=tf.bool)
    for res in self._eval_modes(gxtftests.ReduceLogicalOrAll2D, all_false):
      self.assertAllEqual(res, False)

  def test_logical_xor(self):
    x = tf.constant([[True, False], [True, True]], dtype=tf.bool)
    for res in self._eval_modes(gxtftests.ReduceLogicalXorAxis0, x):
      self.assertEqual(res.dtype, tf.bool)
      self.assertAllEqual(res, [False, True])
    for res in self._eval_modes(gxtftests.ReduceLogicalXorAxis1, x):
      self.assertAllEqual(res, [True, False])
    for res in self._eval_modes(gxtftests.ReduceLogicalXorAll2D, x):
      self.assertEqual(res.shape, ())
      self.assertAllEqual(res, True)

    odd_even = tf.constant(
        [[True, True, True], [True, True, False]], dtype=tf.bool
    )
    for res in self._eval_modes(gxtftests.ReduceLogicalXorAxis1, odd_even):
      self.assertAllEqual(res, [True, False])

  def test_empty_dimension_identities(self):
    empty = tf.constant(np.empty((0, 3), dtype=bool), dtype=tf.bool)
    for res in self._eval_modes(gxtftests.ReduceLogicalAndAxis0, empty):
      self.assertEqual(res.dtype, tf.bool)
      self.assertAllEqual(res, [True, True, True])
    for res in self._eval_modes(gxtftests.ReduceLogicalOrAxis0, empty):
      self.assertEqual(res.dtype, tf.bool)
      self.assertAllEqual(res, [False, False, False])
    for res in self._eval_modes(gxtftests.ReduceLogicalXorAxis0, empty):
      self.assertEqual(res.dtype, tf.bool)
      self.assertAllEqual(res, [False, False, False])


if __name__ == "__main__":
  absltest.main()
