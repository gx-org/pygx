"""Test GX num.ReduceMax with a TensorFlow backend."""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfReduceMaxTest(tf.test.TestCase):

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
    x = np.array([[-1.0, 0.0, 2.0, -4.0], [1.0, -2.0, 5.0, 4.0]], np.float32)
    x_tensor = tf.constant(x)

    for result in self._eval_2d(gxtftests.ReduceMaxNoAxesFloat32, x_tensor):
      self.assertEqual(result.dtype, tf.float32)
      self.assertAllEqual(result, x)

    for gx_func, axis in [
        (gxtftests.ReduceMaxAxis0Float32, 0),
        (gxtftests.ReduceMaxAxis1Float32, 1),
        (gxtftests.ReduceMaxAll2DFloat32, (0, 1)),
    ]:
      with self.subTest(axis=axis):
        expected = np.max(x, axis=axis)
        for result in self._eval_2d(gx_func, x_tensor):
          self.assertEqual(result.dtype, tf.float32)
          self.assertEqual(result.shape, expected.shape)
          self.assertAllEqual(result, expected)

    def max_grad(a):
      with tf.GradientTape() as tape:
        tape.watch(a)
        return tape.gradient(
            gxtftests.ReduceMaxAxis0Float32(a.shape[0], a.shape[1], a), a
        )

    expected_grad = np.array(
        [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 1.0]], dtype=np.float32
    )
    for result in self._eval_modes(max_grad, x_tensor):
      self.assertAllClose(result, expected_grad)

  def test_empty(self):
    empty = np.empty((0, 3), dtype=np.float32)
    for result in self._eval_2d(
        gxtftests.ReduceMaxAxis0Float32, tf.constant(empty)
    ):
      self.assertAllEqual(result, np.full((3,), -np.inf, dtype=np.float32))

  def test_nan_propagation(self):
    # TensorFlow XLA CPU does not consistently propagate NaNs in reduce_max,
    # so verify NaN propagation under eager and tf.function execution.
    x = np.array([[1.0, np.nan, -3.0], [2.0, 4.0, np.nan]], dtype=np.float32)
    call_fn = lambda a: gxtftests.ReduceMaxAxis0Float32(
        a.shape[0], a.shape[1], a
    )
    for runner in (call_fn, tf.function(call_fn)):
      result = runner(tf.constant(x)).numpy()
      self.assertAllEqual(np.isnan(result), [False, True, True])
      self.assertEqual(result[0], 2.0)

  def test_multi_axis_uint32_and_bfloat16(self):
    x_uint32 = np.arange(32, dtype=np.uint32).reshape(2, 2, 2, 2, 2)
    expected_uint32 = np.max(x_uint32, axis=(1, 3))
    for result in self._eval_modes(
        gxtftests.ReduceMaxAxes13Uint32, tf.constant(x_uint32)
    ):
      self.assertEqual(result.dtype, tf.uint32)
      self.assertAllEqual(result, expected_uint32)

    x_bfloat16 = tf.constant([[-11.0, -17.0], [8.0, -21.0]], dtype=tf.bfloat16)
    expected_bfloat16 = tf.math.reduce_max(x_bfloat16, axis=0)
    for result in self._eval_2d(gxtftests.ReduceMaxAxis0BFloat16, x_bfloat16):
      self.assertEqual(result.dtype, tf.bfloat16)
      self.assertAllEqual(result, expected_bfloat16)

  def test_vjp_and_softmax(self):
    x_float64 = tf.constant(
        [[7.0, 3.0, 13.0], [7.0, 11.0, 13.0]], dtype=tf.float64
    )
    cotangent = tf.constant([17.0, 19.0, 23.0], dtype=tf.float64)
    for forward, gradient in self._eval_modes(
        lambda a, c: gxtftests.ReduceMaxVJP0Float64(
            a.shape[0], a.shape[1], a, c
        ),
        x_float64,
        cotangent,
    ):
      self.assertAllClose(forward, [7.0, 11.0, 13.0])
      self.assertAllClose(gradient, [[8.5, 0.0, 11.5], [8.5, 19.0, 11.5]])

    logits = tf.constant([1.0, 2.0, 3.0], dtype=tf.float32)
    expected_softmax = tf.nn.softmax(logits)
    for result in self._eval_modes(
        lambda a: gxtftests.SoftmaxFloat32(a.shape[0], a), logits
    ):
      self.assertEqual(result.dtype, tf.float32)
      self.assertAllClose(result, expected_softmax)


if __name__ == "__main__":
  absltest.main()
