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

Ported from github.com/gx-org/gx/golang/tests/genericstest/genericstest.go.

Generic parameters that cannot be inferred from the arguments are set with
spec. The values of the other generic parameters are inferred from the
arguments.
"""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from pygx import dyngx
from pygx.backends.tensorflow import gxtf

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

  def test_generic_struct_methods(self):
    """Tests generic structure instance fields, dir(), and methods."""
    data_2x3 = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    box = self._generics.NewBox(data_2x3)
    self.assertIsInstance(box, dyngx.Instance)
    self.assertEqual(
        dir(box),
        ["Add", "Data", "Double", "Eval", "Fill", "Scaled", "Shift", "Zero"],
    )
    self.assertIsInstance(box.Data, tf.Tensor)
    self.assertAllClose(box.Data, data_2x3)
    self.assertAllClose(box.Scaled(2.0), data_2x3 * 2.0)
    self.assertAllClose(box.Double().Data, data_2x3 * 2.0)
    self.assertAllEqual(box.Zero().Data, np.zeros((2, 3), dtype=np.float32))
    self.assertAllClose(box.Shift(1.5).Data, data_2x3 + 1.5)

    other = self._generics.NewBox([2, 3], tf.ones((2, 3), dtype=tf.float32))
    self.assertAllClose(box.Add(other).Data, data_2x3 + 1.0)

    data_4 = tf.constant([10.0, 20.0, 30.0, 40.0])
    box_4 = self._generics.NewBox(data_4)
    self.assertAllClose(box_4.Scaled(0.5), data_4 * 0.5)

    static_vector = self._generics.NewStVec(tf.constant([1.0, 2.0, 3.0]))
    self.assertEqual(dir(static_vector), ["ScaleByFirst", "Scaled", "Val"])
    self.assertAllClose(static_vector.Scaled(2.0), [2.0, 4.0, 6.0])

    pair = self._generics.NewVecPairF32()
    self.assertEqual(dir(pair), ["Add", "First", "Second"])
    self.assertAllClose(pair.Add([10.0, 20.0]), [14.0, 26.0])

    for bound_method, args in (
        (box.Scaled, ()),
        (box.Scaled, ([2, 3], 2.0)),
        (box.Double, (1.0,)),
    ):
      with self.assertRaises(TypeError):
        bound_method(*args)

  def test_generic_struct_tf_function_and_gradient_tape(self):
    """Tests generic struct methods in tf.function, XLA, and GradientTape."""

    def add_doubled_box(x):
      box = self._generics.NewBox(x.shape.as_list(), x)
      return box.Double().Add(box).Data

    input_signature = [tf.TensorSpec(shape=[None, 3], dtype=tf.float32)]
    for runner in (
        tf.function(add_doubled_box, input_signature=input_signature),
        tf.function(
            add_doubled_box, input_signature=input_signature, jit_compile=True
        ),
    ):
      for batch in (
          tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
          tf.constant([[7.0, 8.0, 9.0]]),
      ):
        self.assertAllClose(runner(batch), batch * 3.0)

    def compute_gradient(x):
      with tf.GradientTape() as tape:
        tape.watch(x)
        y = self._generics.NewBox(x).Double().Shift(1.0).Scaled(0.5)
      return tape.gradient(y, x)

    x = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    for runner in (
        compute_gradient,
        tf.function(compute_gradient),
        tf.function(compute_gradient, jit_compile=True),
    ):
      self.assertAllClose(runner(x), np.ones((2, 3), dtype=np.float32))

  def test_generic_struct_generic_methods(self):
    """Tests generic struct methods with ints, lists, inference, and spec."""
    box_2x3 = self._generics.NewBox(
        tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    )
    box_4 = self._generics.NewBox(tf.constant([1.0, 2.0, 3.0, 4.0]))
    static_vector = self._generics.NewStVec(tf.constant([1.0, 2.0, 3.0]))

    self.assertAllEqual(
        box_2x3.Fill(2, 3.0), np.full((2, 2, 3), 3.0, np.float32)
    )
    self.assertAllEqual(
        box_2x3.Fill(4, -1.0), np.full((4, 2, 3), -1.0, np.float32)
    )
    self.assertAllEqual(
        box_4.Fill(3, 2.5), np.full((3, 4), 2.5, dtype=np.float32)
    )

    scale_vector = tf.constant([3.0, 9.0])
    self.assertAllClose(
        static_vector.ScaleByFirst(2, scale_vector), [3.0, 6.0, 9.0]
    )
    self.assertAllClose(
        static_vector.ScaleByFirst(scale_vector), [3.0, 6.0, 9.0]
    )

    vector_observations = tf.constant([10.0, 20.0])
    matrix_observations = tf.constant([[1.0, 2.0], [3.0, 4.0]])
    indices_2x3 = tf.constant([[5, 6, 7], [8, 9, 10]], dtype=tf.int32)
    indices_1x2 = tf.constant([[3, 4]], dtype=tf.int32)
    self.assertAllClose(
        box_2x3.Eval(
            vector_observations.shape.as_list(),
            2,
            3,
            vector_observations,
            indices_2x3,
        ),
        vector_observations * 2.0 + 5.0,
    )
    self.assertAllClose(
        box_2x3.Eval(
            matrix_observations.shape.as_list(),
            1,
            2,
            matrix_observations,
            indices_1x2,
        ),
        matrix_observations * 2.0 + 3.0,
    )
    self.assertAllClose(
        box_2x3.Eval(matrix_observations, indices_2x3),
        matrix_observations * 2.0 + 5.0,
    )
    self.assertAllClose(
        box_4.Eval(vector_observations, indices_1x2),
        vector_observations * 1.0 + 3.0,
    )

    fill_two = box_2x3.Fill.spec(2)
    self.assertAllEqual(fill_two(3.0), np.full((2, 2, 3), 3.0, np.float32))
    self.assertAllEqual(fill_two(-2.0), np.full((2, 2, 3), -2.0, np.float32))
    eval_with_shape = box_2x3.Eval.spec([2, 2])
    self.assertAllClose(
        eval_with_shape(2, 3, matrix_observations, indices_2x3),
        matrix_observations * 2.0 + 5.0,
    )
    self.assertAllClose(
        eval_with_shape.spec(2)(matrix_observations, indices_2x3),
        matrix_observations * 2.0 + 5.0,
    )
    self.assertAllClose(
        box_2x3.Eval.spec([None, 2])(matrix_observations, indices_2x3),
        matrix_observations * 2.0 + 5.0,
    )

    for bound_method, args in (
        (box_2x3.Fill, ()),
        (box_2x3.Eval, ([2], vector_observations, indices_1x2)),
    ):
      with self.assertRaises(TypeError):
        bound_method(*args)

  def test_generic_struct_tf_shape_and_gradients(self):
    """Tests dynamic dims, tf.shape, XLA, and GradientTape on generic methods."""

    @tf.function(
        input_signature=[
            tf.TensorSpec([None, 3], tf.float32),
            tf.TensorSpec([None, 2], tf.float32),
            tf.TensorSpec([2, 2], tf.int32),
        ]
    )
    def run_dynamic_lists(data, observations, indices):
      box = self._generics.NewBox(data.shape.as_list(), data)
      return box.Eval(observations.shape.as_list(), 2, 2, observations, indices)

    data = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    observations_2x2 = tf.constant([[1.0, 2.0], [3.0, 4.0]])
    observations_3x2 = tf.constant([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    indices_2x2 = tf.constant([[7, 8], [9, 10]], dtype=tf.int32)
    for observations in (observations_2x2, observations_3x2):
      self.assertAllClose(
          run_dynamic_lists(data, observations, indices_2x2),
          observations * 2.0 + 7.0,
      )

    def eval_with_tf_shape(box_data, observations, indices):
      box = self._generics.NewBox(box_data.shape.as_list(), box_data)
      return box.Eval(tf.shape(observations), 2, 3, observations, indices)

    indices_2x3 = tf.constant([[5, 6, 7], [8, 9, 10]], dtype=tf.int32)
    input_signature = [
        tf.TensorSpec([2, 3], tf.float32),
        tf.TensorSpec([None, 2], tf.float32),
        tf.TensorSpec([2, 3], tf.int32),
    ]
    for runner in (
        eval_with_tf_shape,
        tf.function(eval_with_tf_shape),
        tf.function(eval_with_tf_shape, jit_compile=True),
        tf.function(eval_with_tf_shape, input_signature=input_signature),
        tf.function(
            eval_with_tf_shape,
            input_signature=input_signature,
            jit_compile=True,
        ),
    ):
      self.assertAllClose(
          runner(data, observations_2x2, indices_2x3),
          observations_2x2 * 2.0 + 5.0,
      )
      if hasattr(runner, "input_signature"):
        self.assertAllClose(
            runner(data, observations_3x2, indices_2x3),
            observations_3x2 * 2.0 + 5.0,
        )

    def compute_method_gradients(
        box_data, vector_values, scale_vector, observations, indices
    ):
      with tf.GradientTape() as tape:
        tape.watch([vector_values, scale_vector, observations])
        box = self._generics.NewBox(box_data.shape.as_list(), box_data)
        static_vector = self._generics.NewStVec(vector_values)
        scaled = static_vector.ScaleByFirst(scale_vector)
        evaluated = box.Eval(
            tf.shape(observations), 2, 2, observations, indices
        )
        loss = tf.reduce_sum(scaled) + tf.reduce_sum(evaluated)
      return tape.gradient(loss, [vector_values, scale_vector, observations])

    vector_values = tf.constant([1.0, 2.0, 3.0])
    scale_vector = tf.constant([3.0, 5.0])
    for runner in (
        compute_method_gradients,
        tf.function(compute_method_gradients),
        tf.function(compute_method_gradients, jit_compile=True),
    ):
      d_values, d_scale, d_observations = runner(
          data, vector_values, scale_vector, observations_2x2, indices_2x2
      )
      self.assertAllClose(d_values, [3.0, 3.0, 3.0])
      self.assertAllClose(d_scale, [6.0, 0.0])
      self.assertAllClose(d_observations, np.full((2, 2), 2.0, np.float32))


if __name__ == "__main__":
  absltest.main()
