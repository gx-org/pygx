"""Test GX math.Max and math.Min with a TensorFlow backend.

Ported from MinMaxOpTest (testBasic, testNaNPropagation, testScalar) in
third_party/tensorflow/python/kernel_tests/math_ops/cwise_ops_test.py.
"""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfMinMaxTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _eval(self, gx_func, *args):
    res = gx_func(*args)
    self.assertAllEqual(res, tf.function(gx_func)(*args))
    self.assertAllEqual(res, tf.function(gx_func, jit_compile=True)(*args))
    return res

  def test_basic(self):
    x = (np.random.rand(1, 3, 2) * 100.0).astype(np.float32)
    y = (np.random.rand(1, 3, 2) * 100.0).astype(np.float32)

    tf_min = self._eval(gxtftests.MinFloat32, tf.constant(x), tf.constant(y))
    tf_max = self._eval(gxtftests.MaxFloat32, tf.constant(x), tf.constant(y))

    self.assertAllEqual(tf_min, np.minimum(x, y))
    self.assertAllEqual(tf_max, np.maximum(x, y))

  def test_nan_propagation(self):
    x = np.array([1.0, np.nan, 1.0, np.nan], dtype=np.float32)
    y = np.array([1.0, 1.0, np.nan, np.nan], dtype=np.float32)

    tf_min = tf.function(gxtftests.MinNaNFloat32)(
        tf.constant(x), tf.constant(y)
    )
    tf_max = tf.function(gxtftests.MaxNaNFloat32)(
        tf.constant(x), tf.constant(y)
    )

    self.assertAllEqual(tf_min, np.minimum(x, y))
    self.assertAllEqual(tf_max, np.maximum(x, y))

  def test_scalar(self):
    x = (np.random.rand(1, 3, 2) * 100.0).astype(np.float32)
    y = np.float32(np.random.rand(1).item() * 100.0)

    tf_min = self._eval(
        gxtftests.MinScalarFloat32, tf.constant(x), tf.constant(y)
    )
    tf_max = self._eval(
        gxtftests.MaxScalarFloat32, tf.constant(x), tf.constant(y)
    )

    self.assertAllEqual(tf_min, np.minimum(x, y))
    self.assertAllEqual(tf_max, np.maximum(x, y))

  def test_clip(self):
    for p in [-0.5, 0.0, 0.3, 1.0, 1.5]:
      with self.subTest(p=p):
        result = self._eval(
            gxtftests.ClipFloat32, tf.constant(p, dtype=tf.float32)
        )
        self.assertAllClose(result, np.clip(np.float32(p), 0.0, 1.0))

  def test_generic_and_separate_shapes(self):
    """Tests generic and separate tf.shape args, broadcasts, and rank errors."""
    scalar_first = tf.constant(3.0, dtype=tf.float32)
    scalar_second = tf.constant(1.5, dtype=tf.float32)
    vector_first = tf.constant([1.0, 5.0, -2.0], dtype=tf.float32)
    vector_second = tf.constant([3.0, 2.0, -4.0], dtype=tf.float32)
    matrix_first = tf.constant([[1.0, 5.0], [-3.0, 2.0]], dtype=tf.float32)
    matrix_second = tf.constant([[3.0, 2.0], [-1.0, 4.0]], dtype=tf.float32)
    matrix_pair = (matrix_first, matrix_second)
    empty_tensor = tf.zeros((2, 0, 3), dtype=tf.float32)

    for (
        operation_name, same_shape_function,
        two_shapes_function, two_shapes_second_function, numpy_function,
    ) in (
        ("min", gxtftests.MinGenericFloat32, gxtftests.MinTwoShapesFloat32,
         gxtftests.MinTwoShapesSecondFloat32, np.minimum),
        ("max", gxtftests.MaxGenericFloat32, gxtftests.MaxTwoShapesFloat32,
         gxtftests.MaxTwoShapesSecondFloat32, np.maximum),
    ):
      with self.subTest(operation=operation_name):
        def call_same_shape(first, second, gx_function=same_shape_function):
          return gx_function(tf.shape(first), first, second)

        def call_two_shapes(first, second, gx_function=two_shapes_function):
          return gx_function(tf.shape(first), tf.shape(second), first, second)

        def call_two_shapes_second(
            first, second, gx_function=two_shapes_second_function):
          return gx_function(tf.shape(first), tf.shape(second), first, second)

        for arguments in (
            (scalar_first, scalar_second), (vector_first, vector_second),
            matrix_pair, (empty_tensor, empty_tensor),
        ):
          expected = numpy_function(arguments[0].numpy(), arguments[1].numpy())
          for operation in (call_same_shape, call_two_shapes):
            self.assertAllEqual(self._eval(operation, *arguments), expected)
        for operation, first, second in (
            (call_two_shapes_second, scalar_first, scalar_second),
            (call_two_shapes, matrix_first, scalar_first),
            (call_two_shapes_second, scalar_first, matrix_second),
        ):
          self.assertAllEqual(
              self._eval(operation, first, second),
              numpy_function(first.numpy(), second.numpy()))

        for operation, shapes, arguments in (
            (call_two_shapes, ([None, 2], [None, 2]), matrix_pair),
            (call_two_shapes_second, ((), [None, 2]),
             (scalar_first, matrix_second)),
            (call_same_shape, (None, None), matrix_pair),
            (call_two_shapes, (None, None), matrix_pair),
        ):
          signature = [tf.TensorSpec(shape, tf.float32) for shape in shapes]
          expected = numpy_function(arguments[0].numpy(), arguments[1].numpy())
          for jit_compile in (False, True):
            compiled = tf.function(
                operation, input_signature=signature, jit_compile=jit_compile)
            self.assertAllEqual(compiled(*arguments), expected)

        for runner in (call_two_shapes, tf.function(call_two_shapes)):
          with self.assertRaisesRegex(
              RuntimeError,
              "cannot use array of shape rank 1 as scalar or array of shape"
              " rank 2",
          ):
            runner(vector_first[:2], matrix_second)


if __name__ == "__main__":
  absltest.main()
