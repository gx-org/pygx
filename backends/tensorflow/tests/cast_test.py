"""Test GX data type conversions with a TensorFlow backend.

Ported from CastOpTest.testBasic in
third_party/tensorflow/python/kernel_tests/array_ops/cast_op_test.py.
"""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfCastTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _test(self, x: np.ndarray, dtype: type[np.generic], gx_func):
    expected = x.astype(dtype)

    result = gx_func(tf.constant(x))

    self.assertEqual(result.dtype, tf.as_dtype(dtype))
    self.assertAllEqual(result, expected)
    self.assertAllEqual(tf.function(gx_func)(tf.constant(x)), expected)
    self.assertAllEqual(
        tf.function(gx_func, jit_compile=True)(tf.constant(x)), expected
    )

  def test_float32_to_float64(self):
    x = np.arange(-10, 10).reshape(2, 10).astype(np.float32)
    self._test(x, np.float64, gxtftests.CastFloat32ToFloat64)

  def test_float32_to_int32(self):
    x = np.arange(-10, 10).reshape(2, 10).astype(np.float32)
    self._test(x, np.int32, gxtftests.CastFloat32ToInt32)

  def test_float32_to_int64(self):
    x = np.linspace(-10, 10, 17).astype(np.float32)
    self._test(x, np.int64, gxtftests.CastFloat32ToInt64)

  def test_bool_to_float32(self):
    x = np.arange(-10, 10).reshape(2, 10).astype(np.float32)
    expected = x.astype(np.bool_).astype(np.float32)

    result = gxtftests.CastBoolToFloat32(tf.constant(x))

    self.assertEqual(result.dtype, tf.float32)
    self.assertAllEqual(result, expected)

  def _check_scalar_cast(self, gx_func, x: np.ndarray, expected: np.ndarray):
    for runner in (
        gx_func,
        tf.function(gx_func),
        tf.function(gx_func, jit_compile=True),
    ):
      result = runner(tf.constant(x))
      self.assertEqual(result.dtype, tf.float32)
      self.assertEqual(result.shape, expected.shape)
      self.assertAllEqual(result, expected)

  def _check_scalar_cast_dynamic_batch(self, gx_func, compute_expected):
    input_signature = [tf.TensorSpec(shape=[None, 3], dtype=tf.float32)]
    batches = (
        np.array([[0.0, 1.5, -2.0], [3.0, 0.0, -0.5]], dtype=np.float32),
        np.array([[0.0, 0.0, 4.0]], dtype=np.float32),
    )
    for runner in (
        tf.function(gx_func, input_signature=input_signature),
        tf.function(gx_func, input_signature=input_signature, jit_compile=True),
    ):
      for batch in batches:
        expected = compute_expected(batch)
        result = runner(tf.constant(batch))
        self.assertEqual(result.dtype, tf.float32)
        self.assertEqual(result.shape, expected.shape)
        self.assertAllEqual(result, expected)

  def test_scalar_bool_to_float32(self):
    cases = (
        np.array([[0.0, 1.5, -2.0], [3.0, 0.0, -0.5]], dtype=np.float32),
        np.array([2.5], dtype=np.float32),
        np.array(3.5, dtype=np.float32),
        np.array(0.0, dtype=np.float32),
    )
    for x in cases:
      with self.subTest(shape=x.shape):
        expected = (x != 0).astype(np.float32)
        self._check_scalar_cast(gxtftests.CastScalarBoolToFloat32, x, expected)
    self._check_scalar_cast_dynamic_batch(
        gxtftests.CastScalarBoolToFloat32,
        lambda x: (x != 0).astype(np.float32),
    )

  def test_scalar_same_dtype_float32(self):
    cases = (
        np.array([[0.0, 1.5, -2.0], [3.0, 0.0, -0.5]], dtype=np.float32),
        np.array([2.5], dtype=np.float32),
        np.array(3.5, dtype=np.float32),
    )
    for x in cases:
      with self.subTest(shape=x.shape):
        self._check_scalar_cast(gxtftests.CastScalarFloat32ToFloat32, x, x)
    self._check_scalar_cast_dynamic_batch(
        gxtftests.CastScalarFloat32ToFloat32, lambda x: x
    )


if __name__ == "__main__":
  absltest.main()
