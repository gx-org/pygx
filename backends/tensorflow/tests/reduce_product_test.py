"""Test GX num.ReduceProduct with a TensorFlow backend.

Covers empty/single/multi/all-axis reductions, float32/float64/int32/int64/
uint32/uint64/bfloat16 dtypes, empty dimensions, NaN propagation, and
tf.GradientTape gradients across eager, tf.function, and XLA execution.
"""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfReduceProductTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _eval_modes(self, fn, *args):
    return [
        fn(*args),
        tf.function(fn)(*args),
        tf.function(fn, jit_compile=True)(*args),
    ]

  def _eval_2d(self, gx_func, x_tensor):
    return self._eval_modes(
        lambda a: gx_func(a.shape[0], a.shape[1], a), x_tensor
    )

  def test_axes_and_gradient(self):
    x = np.array([[-1.5, 2.0, 3.0, -4.0], [2.0, -3.0, 0.5, 4.0]], np.float32)
    x_tensor = tf.constant(x)

    for result in self._eval_2d(
        gxtftests.ReduceProductNoAxesFloat32, x_tensor
    ):
      self.assertEqual(result.dtype, tf.float32)
      self.assertAllEqual(result, x)

    for gx_func, axis in [
        (gxtftests.ReduceProductAxis0Float32, 0),
        (gxtftests.ReduceProductAxis1Float32, 1),
        (gxtftests.ReduceProductAll2DFloat32, (0, 1)),
    ]:
      with self.subTest(axis=axis):
        expected = np.prod(x, axis=axis)
        for result in self._eval_2d(gx_func, x_tensor):
          self.assertEqual(result.dtype, tf.float32)
          self.assertEqual(result.shape, expected.shape)
          self.assertAllClose(result, expected)

    def prod_grad(a):
      with tf.GradientTape() as tape:
        tape.watch(a)
        return tape.gradient(
            gxtftests.ReduceProductAxis0Float32(a.shape[0], a.shape[1], a), a
        )

    expected_grad = np.array(
        [[2.0, -3.0, 0.5, 4.0], [-1.5, 2.0, 3.0, -4.0]], dtype=np.float32
    )
    for result in self._eval_modes(prod_grad, x_tensor):
      self.assertAllClose(result, expected_grad)

    x_with_zeros = tf.constant(
        [[0.0, 0.0, 2.0], [5.0, 0.0, 3.0]], dtype=tf.float32
    )
    expected_zero_grad = np.array(
        [[5.0, 0.0, 3.0], [0.0, 0.0, 2.0]], dtype=np.float32
    )
    for result in self._eval_modes(prod_grad, x_with_zeros):
      self.assertAllClose(result, expected_zero_grad)

  def test_empty(self):
    empty_float = np.empty((0, 3), dtype=np.float32)
    for result in self._eval_2d(
        gxtftests.ReduceProductAxis0Float32, tf.constant(empty_float)
    ):
      self.assertAllEqual(result, np.ones((3,), dtype=np.float32))

    empty_int = np.empty((0, 3), dtype=np.int32)
    for result in self._eval_2d(
        gxtftests.ReduceProductAxis0Int32, tf.constant(empty_int)
    ):
      self.assertAllEqual(result, np.ones((3,), dtype=np.int32))

  def test_nan_propagation(self):
    x = np.array([[0.0, np.nan, -3.0], [np.nan, 4.0, 5.0]], dtype=np.float32)
    for result in self._eval_2d(
        gxtftests.ReduceProductAxis0Float32, tf.constant(x)
    ):
      result_np = result.numpy()
      self.assertAllEqual(np.isnan(result_np), [True, True, False])
      self.assertEqual(result_np[2], -15.0)

  def test_dtypes_and_multi_axis(self):
    x_float64 = np.array(
        [[-1.5, 2.0, 2.5], [2.0, -3.25, 4.0]], dtype=np.float64
    )
    for result in self._eval_2d(
        gxtftests.ReduceProductAxis0Float64, tf.constant(x_float64)
    ):
      self.assertEqual(result.dtype, tf.float64)
      self.assertAllClose(result, np.prod(x_float64, axis=0))

    x_int32 = np.array([[-1, 2, 3, -4], [2, -3, 2, 4]], dtype=np.int32)
    for gx_func, axis in [
        (gxtftests.ReduceProductAxis0Int32, 0),
        (gxtftests.ReduceProductAxis1Int32, 1),
    ]:
      with self.subTest(dtype="int32", axis=axis):
        for result in self._eval_2d(gx_func, tf.constant(x_int32)):
          self.assertEqual(result.dtype, tf.int32)
          self.assertAllEqual(result, np.prod(x_int32, axis=axis))

    x_int64 = np.array([[-2, 3, 5], [7, -11, 13]], dtype=np.int64)
    for result in self._eval_2d(
        gxtftests.ReduceProductAxis0Int64, tf.constant(x_int64)
    ):
      self.assertEqual(result.dtype, tf.int64)
      self.assertAllEqual(result, np.prod(x_int64, axis=0))

    x_uint32 = (np.arange(32, dtype=np.uint32) % 3 + 1).reshape(2, 2, 2, 2, 2)
    expected_uint32 = np.prod(x_uint32, axis=(1, 3), dtype=np.uint32)
    for result in self._eval_modes(
        gxtftests.ReduceProductAxes13Uint32, tf.constant(x_uint32)
    ):
      self.assertEqual(result.dtype, tf.uint32)
      self.assertAllEqual(result, expected_uint32)

    x_uint64 = np.array([[2, 3, 5], [7, 11, 13]], dtype=np.uint64)
    for result in self._eval_2d(
        gxtftests.ReduceProductAxis0Uint64, tf.constant(x_uint64)
    ):
      self.assertEqual(result.dtype, tf.uint64)
      self.assertAllEqual(result, np.prod(x_uint64, axis=0, dtype=np.uint64))

    x_bfloat16 = tf.constant([[5.0, -2.0], [3.0, 4.0]], dtype=tf.bfloat16)
    expected_bfloat16 = tf.math.reduce_prod(x_bfloat16, axis=0)
    for result in self._eval_2d(
        gxtftests.ReduceProductAxis0BFloat16, x_bfloat16
    ):
      self.assertEqual(result.dtype, tf.bfloat16)
      self.assertAllEqual(result, expected_bfloat16)


if __name__ == "__main__":
  absltest.main()
