"""Test GX math.IsNaN and math.IsFinite with a TensorFlow backend."""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfIsNaNIsFiniteTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _eval_modes(self, fn, *args):
    return [
        fn(*args),
        tf.function(fn)(*args),
        tf.function(fn, jit_compile=True)(*args),
    ]

  def test_isnan_all_float_dtypes(self):
    raw_values = [0.0, -0.0, 1.5, -2.5, np.nan, np.inf, -np.inf]
    expected = [False, False, False, False, True, False, False]
    for dtype, gx_fn in [
        (tf.bfloat16, gxtftests.IsNaNBFloat16),
        (tf.float32, gxtftests.IsNaNFloat32),
        (tf.float64, gxtftests.IsNaNFloat64),
    ]:
      with self.subTest(dtype=dtype):
        x = tf.constant(raw_values, dtype=dtype)
        for res in self._eval_modes(gx_fn, x):
          self.assertEqual(res.dtype, tf.bool)
          self.assertAllEqual(res, expected)

    for gx_fn, scalar, want in [
        (gxtftests.IsNaNFloat32, tf.constant(1.0, dtype=tf.float32), False),
        (gxtftests.IsNaNFloat32, tf.constant(np.nan, dtype=tf.float32), True),
        (gxtftests.IsNaNFloat64, tf.constant(np.nan, dtype=tf.float64), True),
        (
            gxtftests.IsNaNBFloat16,
            tf.constant(np.inf, dtype=tf.bfloat16),
            False,
        ),
        (gxtftests.IsNaNBFloat16, tf.constant(np.nan, dtype=tf.bfloat16), True),
    ]:
      with self.subTest(scalar_dtype=scalar.dtype, want=want):
        for res in self._eval_modes(gx_fn, scalar):
          self.assertEqual(res.dtype, tf.bool)
          self.assertEqual(res.shape, ())
          self.assertAllEqual(res, want)

  def test_isfinite_all_float_dtypes(self):
    raw_values = [0.0, -0.0, 1.5, -2.5, np.nan, np.inf, -np.inf]
    expected = [True, True, True, True, False, False, False]
    for dtype, gx_fn in [
        (tf.bfloat16, gxtftests.IsFiniteBFloat16),
        (tf.float32, gxtftests.IsFiniteFloat32),
        (tf.float64, gxtftests.IsFiniteFloat64),
    ]:
      with self.subTest(dtype=dtype):
        x = tf.constant(raw_values, dtype=dtype)
        for res in self._eval_modes(gx_fn, x):
          self.assertEqual(res.dtype, tf.bool)
          self.assertAllEqual(res, expected)

    x_2d = tf.constant([[1.0, np.nan], [np.inf, -np.inf]], dtype=tf.float64)
    for res in self._eval_modes(gxtftests.IsFiniteFloat64, x_2d):
      self.assertEqual(res.dtype, tf.bool)
      self.assertAllEqual(res, [[True, False], [False, False]])

    for gx_fn, scalar, want in [
        (gxtftests.IsFiniteFloat32, tf.constant(1.0, dtype=tf.float32), True),
        (
            gxtftests.IsFiniteFloat32,
            tf.constant(np.nan, dtype=tf.float32),
            False,
        ),
        (
            gxtftests.IsFiniteFloat64,
            tf.constant(np.inf, dtype=tf.float64),
            False,
        ),
        (
            gxtftests.IsFiniteBFloat16,
            tf.constant(-2.5, dtype=tf.bfloat16),
            True,
        ),
    ]:
      with self.subTest(scalar_dtype=scalar.dtype, want=want):
        for res in self._eval_modes(gx_fn, scalar):
          self.assertEqual(res.dtype, tf.bool)
          self.assertEqual(res.shape, ())
          self.assertAllEqual(res, want)


if __name__ == "__main__":
  absltest.main()
