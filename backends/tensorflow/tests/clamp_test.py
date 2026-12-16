"""Test GX math.Clamp with a TensorFlow backend."""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfClampTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _eval_modes(self, fn, *args):
    return [
        fn(*args),
        tf.function(fn)(*args),
        tf.function(fn, jit_compile=True)(*args),
    ]

  def test_scalars_and_elementwise(self):
    for gx_fn, dtype, lo, x, hi, want in [
        (gxtftests.ClampFloat32, tf.float32, -1.0, -5.0, 3.0, -1.0),
        (gxtftests.ClampFloat32, tf.float32, -1.0, 1.5, 3.0, 1.5),
        (gxtftests.ClampFloat32, tf.float32, -1.0, 9.0, 3.0, 3.0),
        (gxtftests.ClampBFloat16, tf.bfloat16, -1.0, 4.0, 2.0, 2.0),
        (gxtftests.ClampFloat64, tf.float64, 0.0, -3.5, 1.25, 0.0),
        (gxtftests.ClampInt32, tf.int32, -2, 5, 2, 2),
        (gxtftests.ClampInt64, tf.int64, -10, -20, 10, -10),
        (gxtftests.ClampUint32, tf.uint32, 2, 10, 5, 5),
        (gxtftests.ClampUint64, tf.uint64, 2, 0, 5, 2),
    ]:
      with self.subTest(dtype=dtype, x=x):
        for res in self._eval_modes(
            gx_fn,
            tf.constant(lo, dtype=dtype),
            tf.constant(x, dtype=dtype),
            tf.constant(hi, dtype=dtype),
        ):
          self.assertEqual(res.dtype, dtype)
          self.assertAllEqual(res, tf.constant(want, dtype=dtype))

    lo = tf.constant([0.0, 2.0, 4.0], dtype=tf.float32)
    x = tf.constant([-1.0, 3.0, 9.0], dtype=tf.float32)
    hi = tf.constant([1.0, 3.0, 5.0], dtype=tf.float32)
    for res in self._eval_modes(gxtftests.ClampFloat32, lo, x, hi):
      self.assertAllEqual(res, [0.0, 3.0, 5.0])

  def test_broadcasting_and_inverted_bounds(self):
    for res in self._eval_modes(
        gxtftests.ClampScalarBoundsFloat32,
        tf.constant(-1.0, dtype=tf.float32),
        tf.constant([-5.0, -1.0, 0.0, 2.0, 10.0], dtype=tf.float32),
        tf.constant(3.0, dtype=tf.float32),
    ):
      self.assertAllEqual(res, [-1.0, -1.0, 0.0, 2.0, 3.0])

    for res in self._eval_modes(
        gxtftests.ClampScalarLowerFloat64,
        tf.constant(0.0, dtype=tf.float64),
        tf.constant([[-2.0, 3.0], [4.0, 8.0]], dtype=tf.float64),
        tf.constant([[1.0, 2.0], [3.0, 5.0]], dtype=tf.float64),
    ):
      self.assertAllEqual(res, [[0.0, 2.0], [3.0, 5.0]])

    for res in self._eval_modes(
        gxtftests.ClampScalarUpperInt32,
        tf.constant([-3, -2, -1], dtype=tf.int32),
        tf.constant([-9, 0, 8], dtype=tf.int32),
        tf.constant(4, dtype=tf.int32),
    ):
      self.assertAllEqual(res, [-3, 0, 4])

    # Scalar x with array bounds, including min > max where upper bound wins:
    # min(max(min, x), max).
    for res in self._eval_modes(
        gxtftests.ClampScalarXArrayLowerFloat32,
        tf.constant([-1.0, 2.0, 5.0], dtype=tf.float32),
        tf.constant(3.0, dtype=tf.float32),
        tf.constant(4.0, dtype=tf.float32),
    ):
      self.assertAllEqual(res, [3.0, 3.0, 4.0])

    for res in self._eval_modes(
        gxtftests.ClampScalarXArrayUpperFloat32,
        tf.constant(0.0, dtype=tf.float32),
        tf.constant(3.0, dtype=tf.float32),
        tf.constant([1.0, 3.0, 5.0], dtype=tf.float32),
    ):
      self.assertAllEqual(res, [1.0, 3.0, 3.0])

    for res in self._eval_modes(
        gxtftests.ClampScalarXArrayBoundsInt32,
        tf.constant([-5, 2, 4], dtype=tf.int32),
        tf.constant(3, dtype=tf.int32),
        tf.constant([0, 5, 6], dtype=tf.int32),
    ):
      self.assertAllEqual(res, [0, 3, 4])

  def test_nan_and_gradient(self):
    # TensorFlow XLA CPU does not consistently propagate NaNs in min/max,
    # so verify NaN propagation under eager and tf.function execution.
    x = tf.constant([-5.0, 1.0, np.nan, 10.0], dtype=tf.float32)
    lo = tf.constant(0.0, dtype=tf.float32)
    hi = tf.constant(3.0, dtype=tf.float32)
    for runner in (
        gxtftests.ClampScalarBoundsFloat32,
        tf.function(gxtftests.ClampScalarBoundsFloat32),
    ):
      vals = runner(lo, x, hi).numpy()
      self.assertEqual(vals[0], 0.0)
      self.assertEqual(vals[1], 1.0)
      self.assertTrue(np.isnan(vals[2]))
      self.assertEqual(vals[3], 3.0)

    def grad_fn(a):
      with tf.GradientTape() as tape:
        tape.watch(a)
        return tape.gradient(gxtftests.ClampScalarBoundsFloat32(lo, a, hi), a)

    grad_in = tf.constant([-2.0, 1.5, 5.0], dtype=tf.float32)
    for grad in self._eval_modes(grad_fn, grad_in):
      self.assertAllClose(grad, [0.0, 1.0, 0.0])


if __name__ == "__main__":
  absltest.main()
