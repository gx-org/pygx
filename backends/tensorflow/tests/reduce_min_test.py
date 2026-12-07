"""Test GX num.ReduceMin with a TensorFlow backend.

Covers empty/single/multi/all-axis reductions, float32/float64/int32/uint32/
bfloat16 dtypes, empty dimensions, NaN propagation (eager and tf.function),
and tf.GradientTape gradients across eager, tf.function, and XLA execution.
"""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfReduceMinTest(tf.test.TestCase):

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
    x = np.array([[-1.0, 0.0, 2.0, -4.0], [1.0, -3.0, 5.0, 4.0]], np.float32)
    x_tensor = tf.constant(x)

    for result in self._eval_2d(gxtftests.ReduceMinNoAxesFloat32, x_tensor):
      self.assertEqual(result.dtype, tf.float32)
      self.assertAllEqual(result, x)

    for gx_func, axis in [
        (gxtftests.ReduceMinAxis0Float32, 0),
        (gxtftests.ReduceMinAxis1Float32, 1),
        (gxtftests.ReduceMinAll2DFloat32, (0, 1)),
    ]:
      with self.subTest(axis=axis):
        expected = np.min(x, axis=axis)
        for result in self._eval_2d(gx_func, x_tensor):
          self.assertEqual(result.dtype, tf.float32)
          self.assertEqual(result.shape, expected.shape)
          self.assertAllEqual(result, expected)

    def min_grad(a):
      with tf.GradientTape() as tape:
        tape.watch(a)
        return tape.gradient(
            gxtftests.ReduceMinAxis0Float32(a.shape[0], a.shape[1], a), a
        )

    expected_grad = np.array(
        [[1.0, 0.0, 1.0, 1.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32
    )
    for result in self._eval_modes(min_grad, x_tensor):
      self.assertAllClose(result, expected_grad)

  def test_empty(self):
    empty_float = np.empty((0, 3), dtype=np.float32)
    for result in self._eval_2d(
        gxtftests.ReduceMinAxis0Float32, tf.constant(empty_float)
    ):
      self.assertAllEqual(result, np.full((3,), np.inf, dtype=np.float32))

    empty_int = np.empty((0, 3), dtype=np.int32)
    for result in self._eval_2d(
        gxtftests.ReduceMinAxis0Int32, tf.constant(empty_int)
    ):
      self.assertAllEqual(
          result, np.full((3,), np.iinfo(np.int32).max, dtype=np.int32)
      )

  def test_nan_propagation(self):
    # TensorFlow XLA CPU does not consistently propagate NaNs in reduce_min,
    # so verify NaN propagation under eager and tf.function execution.
    x = np.array([[1.0, np.nan, -3.0], [2.0, 4.0, np.nan]], dtype=np.float32)
    call_fn = lambda a: gxtftests.ReduceMinAxis0Float32(
        a.shape[0], a.shape[1], a
    )
    for runner in (call_fn, tf.function(call_fn)):
      result = runner(tf.constant(x)).numpy()
      self.assertAllEqual(np.isnan(result), [False, True, True])
      self.assertEqual(result[0], 1.0)

  def test_dtypes_and_multi_axis(self):
    x_float64 = np.array(
        [[-1.5, 0.0, 2.5], [1.0, -3.25, 2.5]], dtype=np.float64
    )
    for result in self._eval_2d(
        gxtftests.ReduceMinAxis0Float64, tf.constant(x_float64)
    ):
      self.assertEqual(result.dtype, tf.float64)
      self.assertAllEqual(result, np.min(x_float64, axis=0))

    x_int32 = np.array([[-1, 0, 2, -4], [1, -3, 2, 4]], dtype=np.int32)
    for gx_func, axis in [
        (gxtftests.ReduceMinAxis0Int32, 0),
        (gxtftests.ReduceMinAxis1Int32, 1),
    ]:
      with self.subTest(dtype="int32", axis=axis):
        for result in self._eval_2d(gx_func, tf.constant(x_int32)):
          self.assertEqual(result.dtype, tf.int32)
          self.assertAllEqual(result, np.min(x_int32, axis=axis))

    x_uint32 = np.arange(32, dtype=np.uint32).reshape(2, 2, 2, 2, 2)
    expected_uint32 = np.min(x_uint32, axis=(1, 3))
    for result in self._eval_modes(
        gxtftests.ReduceMinAxes13Uint32, tf.constant(x_uint32)
    ):
      self.assertEqual(result.dtype, tf.uint32)
      self.assertAllEqual(result, expected_uint32)

    x_bfloat16 = tf.constant([[5.0, -2.0], [3.0, 4.0]], dtype=tf.bfloat16)
    expected_bfloat16 = tf.math.reduce_min(x_bfloat16, axis=0)
    for result in self._eval_2d(gxtftests.ReduceMinAxis0BFloat16, x_bfloat16):
      self.assertEqual(result.dtype, tf.bfloat16)
      self.assertAllEqual(result, expected_bfloat16)


if __name__ == "__main__":
  absltest.main()
