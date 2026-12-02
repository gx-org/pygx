"""Test GX num.Sum with a TensorFlow backend."""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfReduceSumTest(tf.test.TestCase):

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
    x = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
    x_tensor = tf.constant(x)
    for gx_func, axis in [
        (gxtftests.SumAxis0Float32, 0),
        (gxtftests.SumAxis1Float32, 1),
        (gxtftests.SumAll2DFloat32, (0, 1)),
    ]:
      with self.subTest(axis=axis):
        expected = np.sum(x, axis=axis)
        for result in self._eval_2d(gx_func, x_tensor):
          self.assertEqual(result.dtype, tf.float32)
          self.assertEqual(result.shape, expected.shape)
          self.assertAllClose(result, expected)

    def sum_grad(a):
      with tf.GradientTape() as tape:
        tape.watch(a)
        return tape.gradient(
            gxtftests.SumAxis0Float32(a.shape[0], a.shape[1], a), a
        )

    for result in self._eval_modes(sum_grad, x_tensor):
      self.assertAllClose(result, np.ones((2, 3), dtype=np.float32))

  def test_empty(self):
    empty = np.empty((0, 3), dtype=np.float32)
    for result in self._eval_2d(gxtftests.SumAxis0Float32, tf.constant(empty)):
      self.assertAllEqual(result, np.zeros((3,), dtype=np.float32))

  def test_multi_axis_uint32(self):
    x = np.arange(32, dtype=np.uint32).reshape(2, 2, 2, 2, 2)
    expected = np.sum(x, axis=(1, 3), dtype=np.uint32)
    for result in self._eval_modes(gxtftests.SumAxes13Uint32, tf.constant(x)):
      self.assertEqual(result.dtype, tf.uint32)
      self.assertAllEqual(result, expected)

  def test_bfloat16(self):
    x_bfloat16 = tf.constant([[-11.0, -17.0], [8.0, 21.0]], dtype=tf.bfloat16)
    expected_bfloat16 = tf.math.reduce_sum(x_bfloat16, axis=0)
    for result in self._eval_2d(gxtftests.SumAxis0BFloat16, x_bfloat16):
      self.assertEqual(result.dtype, tf.bfloat16)
      self.assertAllClose(result, expected_bfloat16)


if __name__ == "__main__":
  absltest.main()
