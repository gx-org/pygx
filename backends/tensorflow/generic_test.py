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

"""Test GX generic functions with a TensorFlow backend.

Ported from third_party/gxlang/gx/golang/tests/genericstest/genericstest.go.

Generic parameters that cannot be inferred from the arguments are set with
spec. The values of the other generic parameters are inferred from the
arguments.
"""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx import dyngx
from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf

_GENERICS_PACKAGE = (
    "github.com/gx-org/gx/tests/bindings/generics"
)


class TfGenericTest(tf.test.TestCase):

  @classmethod
  def setUpClass(cls):
    super().setUpClass()
    gxtf.verbose_error(True)
    cls._runtime = gxtf.new_runtime()
    cls._device = cls._runtime.device(0)
    cls._generics = dyngx.build_package(cls._device, _GENERICS_PACKAGE)

  def test_take_concrete_array(self):
    """Tests a function taking a non-atomic array of a concrete named type."""
    result = self._generics.TakeConcreteArray(tf.constant([3.5, 7.0]))
    self.assertAllClose(result, 3.5)

  def test_vec_f32(self):
    """Tests a function with a generic axis length."""
    zero_vec_f32 = self._generics.ZeroVecF32.spec(3)
    vec = zero_vec_f32()
    self.assertAllEqual(vec, np.zeros([3], dtype=np.float32))

  def test_array_2d_f32(self):
    """Tests a function with two generic axis lengths.

    The specialisation of the first generic parameter is reused for different
    values of the second one.
    """
    zero_array_2d_f32_rows = self._generics.ZeroArray2DF32.spec(2)
    for cols in (3, 4):
      zero_array_2d_f32 = zero_array_2d_f32_rows.spec(cols)
      array = zero_array_2d_f32()
      self.assertAllEqual(array, np.zeros([2, cols], dtype=np.float32))

  def test_array_f32(self):
    """Tests a function with a generic shape."""
    zero_array_f32 = self._generics.ZeroArrayF32.spec([2, 3])
    array = zero_array_f32()
    self.assertAllEqual(array, np.zeros([2, 3], dtype=np.float32))

  def test_cst_vec_f32(self):
    """Tests a function with a generic axis length and a parameter.

    The function is specialised once and then called with different values.
    """
    cst_vec_f32 = self._generics.CstVecF32.spec(3)
    for c in (2.0, -1.0):
      vec = cst_vec_f32(c)
      self.assertAllEqual(vec, np.full([3], c, dtype=np.float32))

  def test_cst_array_f32(self):
    """Tests a function with a generic shape and a parameter.

    The function is specialised once and then called with different values.
    """
    cst_array_f32 = self._generics.CstArrayF32.spec([2, 3])
    for c in (2.0, -1.0):
      array = cst_array_f32(c)
      self.assertAllEqual(array, np.full([2, 3], c, dtype=np.float32))

  def test_add_vec_f32(self):
    """Tests a function with array parameters with a generic axis length."""
    x = tf.constant([1.0, 2.0, 3.0])
    for c in (2.0, -1.0):
      vec = self._generics.AddVecF32(x, tf.constant([c, c, c]))
      self.assertAllClose(vec, [1 + c, 2 + c, 3 + c])

  def test_add_array_f32(self):
    """Tests a function with array parameters with a generic shape."""
    x = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    for c in (2.0, -1.0):
      array = self._generics.AddArrayF32(x, tf.fill([2, 3], c))
      self.assertAllClose(array, x + c)

  def test_add_st_vecs(self):
    """Tests a function with structure parameters with a generic axis length."""
    x = self._generics.NewStVec(tf.constant([1.0, 2.0, 3.0]))
    for c in (2.0, -1.0):
      y = self._generics.NewStVec(tf.constant([c, c, c]))
      vec = self._generics.AddStVecs(x, y)
      self.assertAllClose(vec.Val, [1 + c, 2 + c, 3 + c])

  def test_identity_array_2d_f32(self):
    """Tests a function returning its argument of generic axis lengths."""
    x = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    array = self._generics.IdentityArray2DF32(x)
    self.assertAllEqual(array, x)

  def test_identity_array_2d_f32_spec(self):
    """Tests a function with its first generic parameter set with spec.

    The value of its second generic parameter is inferred from the argument.
    """
    x = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    identity_rows = self._generics.IdentityArray2DF32.spec(2)
    array = identity_rows(x)
    self.assertAllEqual(array, x)


if __name__ == "__main__":
  absltest.main()
