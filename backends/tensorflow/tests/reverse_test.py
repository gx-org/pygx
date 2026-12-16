"""Test GX num.Reverse with a TensorFlow backend."""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfReverseTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _eval_modes(self, fn, *args):
    return [
        fn(*args),
        tf.function(fn)(*args),
        tf.function(fn, jit_compile=True)(*args),
    ]

  def test_no_axes_scalar_and_array(self):
    scalar = tf.constant(5.0, dtype=tf.float32)
    for res in self._eval_modes(gxtftests.ReverseNoAxesFloat32, scalar):
      self.assertEqual(res.dtype, tf.float32)
      self.assertEqual(res.shape, ())
      self.assertAllEqual(res, 5.0)

    arr = tf.constant([1, 2, 3], dtype=tf.int32)
    for res in self._eval_modes(gxtftests.ReverseNoAxesInt32, arr):
      self.assertEqual(res.dtype, tf.int32)
      self.assertAllEqual(res, [1, 2, 3])

  def test_1d_and_2d_axes(self):
    x1d = tf.constant([1, 2, 3, 4], dtype=tf.int32)
    for res in self._eval_modes(gxtftests.ReverseAxis0Int32, x1d):
      self.assertAllEqual(res, [4, 3, 2, 1])

    x2d = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=tf.float32)
    for res in self._eval_modes(gxtftests.ReverseAxis0Float32, x2d):
      self.assertAllEqual(res, [[4.0, 5.0, 6.0], [1.0, 2.0, 3.0]])

    for res in self._eval_modes(gxtftests.ReverseAxis1Float32, x2d):
      self.assertAllEqual(res, [[3.0, 2.0, 1.0], [6.0, 5.0, 4.0]])

    for res in self._eval_modes(gxtftests.ReverseAxes01Float32, x2d):
      self.assertAllEqual(res, [[6.0, 5.0, 4.0], [3.0, 2.0, 1.0]])

  def test_dtypes_and_gradient(self):
    for gx_fn, dtype in [
        (gxtftests.ReverseAxis0BFloat16, tf.bfloat16),
        (gxtftests.ReverseAxis0Float32, tf.float32),
        (gxtftests.ReverseAxis0Float64, tf.float64),
        (gxtftests.ReverseAxis0Int32, tf.int32),
        (gxtftests.ReverseAxis0Int64, tf.int64),
        (gxtftests.ReverseAxis0Uint32, tf.uint32),
        (gxtftests.ReverseAxis0Uint64, tf.uint64),
    ]:
      with self.subTest(dtype=dtype):
        x = tf.constant([1, 2, 3, 4], dtype=dtype)
        for res in self._eval_modes(gx_fn, x):
          self.assertEqual(res.dtype, dtype)
          self.assertAllEqual(res, tf.constant([4, 3, 2, 1], dtype=dtype))

    weights = tf.constant([1.0, 2.0, 3.0, 4.0], dtype=tf.float32)

    def grad_fn(x):
      with tf.GradientTape() as tape:
        tape.watch(x)
        y = tf.reduce_sum(gxtftests.ReverseAxis0Float32(x) * weights)
      return tape.gradient(y, x)

    x_grad = tf.constant([10.0, 20.0, 30.0, 40.0], dtype=tf.float32)
    for grad in self._eval_modes(grad_fn, x_grad):
      self.assertAllClose(grad, np.array([4.0, 3.0, 2.0, 1.0], np.float32))


if __name__ == "__main__":
  absltest.main()
