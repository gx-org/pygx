"""Test GX bitwise operators with a TensorFlow backend.

Ported from BitwiseOpTest (testBinaryOps, testShiftsWithPositiveLHS,
testShiftsWithNegativeLHS) in
third_party/tensorflow/python/ops/bitwise_ops_test.py.
"""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests

# Left-hand side used by the unsigned GX test functions.
_LHS = [0, 5, 3, 14]


class TfBitwiseTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _eval(self, gx_func, rhs):
    res = gx_func(rhs)
    self.assertAllEqual(res, tf.function(gx_func)(rhs))
    self.assertAllEqual(res, tf.function(gx_func, jit_compile=True)(rhs))
    return res

  def test_bitwise_and(self):
    for dtype, gx_func in [
        (tf.uint32, gxtftests.BitwiseAndUint32),
        (tf.uint64, gxtftests.BitwiseAndUint64),
    ]:
      with self.subTest(dtype=dtype):
        rhs = tf.constant([5, 0, 7, 11], dtype=dtype)

        result = self._eval(gx_func, rhs)

        self.assertEqual(result.dtype, dtype)
        self.assertAllEqual(result, [0, 0, 3, 10])

  def test_bitwise_or(self):
    for dtype, gx_func in [
        (tf.uint32, gxtftests.BitwiseOrUint32),
        (tf.uint64, gxtftests.BitwiseOrUint64),
    ]:
      with self.subTest(dtype=dtype):
        rhs = tf.constant([5, 0, 7, 11], dtype=dtype)

        result = self._eval(gx_func, rhs)

        self.assertEqual(result.dtype, dtype)
        self.assertAllEqual(result, [5, 5, 7, 15])

  def test_bitwise_xor(self):
    for dtype, gx_func in [
        (tf.uint32, gxtftests.BitwiseXorUint32),
        (tf.uint64, gxtftests.BitwiseXorUint64),
    ]:
      with self.subTest(dtype=dtype):
        rhs = tf.constant([5, 0, 7, 11], dtype=dtype)

        result = self._eval(gx_func, rhs)

        self.assertEqual(result.dtype, dtype)
        self.assertAllEqual(result, [5, 5, 4, 5])

  def test_shift_left(self):
    for dtype, gx_func in [
        (np.uint32, gxtftests.ShiftLeftUint32),
        (np.uint64, gxtftests.ShiftLeftUint64),
    ]:
      with self.subTest(dtype=dtype):
        lhs = np.array(_LHS, dtype=dtype)
        rhs = np.array([5, 0, 7, 3], dtype=dtype)

        result = self._eval(gx_func, tf.constant(rhs))

        self.assertEqual(result.dtype, tf.as_dtype(dtype))
        self.assertAllEqual(result, np.left_shift(lhs, rhs))

  def test_shift_right_logical(self):
    for dtype, gx_func in [
        (np.uint32, gxtftests.ShiftRightLogicalUint32),
        (np.uint64, gxtftests.ShiftRightLogicalUint64),
    ]:
      with self.subTest(dtype=dtype):
        lhs = np.array(_LHS, dtype=dtype)
        rhs = np.array([5, 0, 7, 3], dtype=dtype)

        result = self._eval(gx_func, tf.constant(rhs))

        self.assertEqual(result.dtype, tf.as_dtype(dtype))
        self.assertAllEqual(result, np.right_shift(lhs, rhs))

  def test_shift_right_arithmetic(self):
    for dtype, gx_func in [
        (np.int32, gxtftests.ShiftRightArithmeticInt32),
        (np.int64, gxtftests.ShiftRightArithmeticInt64),
    ]:
      with self.subTest(dtype=dtype):
        lhs = np.array([-1, -5, -3, -14], dtype=dtype)
        rhs = np.array([5, 0, 7, 11], dtype=dtype)

        result = self._eval(gx_func, tf.constant(rhs))

        self.assertEqual(result.dtype, tf.as_dtype(dtype))
        self.assertAllEqual(result, np.right_shift(lhs, rhs))

  def _check_bitwise_not(self, numpy_dtype, tensor_dtype, gx_func, values):
    base_array = np.array(values, dtype=numpy_dtype)
    matrix = tf.constant(base_array.reshape(2, -1), dtype=tensor_dtype)
    inputs = (
        tf.constant(base_array, dtype=tensor_dtype),
        matrix,
        tf.constant(base_array[0], dtype=tensor_dtype),
        tf.zeros((0,), dtype=tensor_dtype),
    )
    for tensor in inputs:
      expected = np.invert(tensor.numpy())
      for runner in (
          gx_func,
          tf.function(gx_func),
          tf.function(gx_func, jit_compile=True),
      ):
        result = runner(tensor)
        self.assertEqual(result.dtype, tensor_dtype)
        self.assertEqual(result.shape, tensor.shape)
        self.assertAllEqual(result, expected)

    signature = [tf.TensorSpec(shape=[None, None], dtype=tensor_dtype)]
    for jit_compile in (False, True):
      compiled = tf.function(
          gx_func, input_signature=signature, jit_compile=jit_compile
      )
      result = compiled(matrix)
      self.assertEqual(result.dtype, tensor_dtype)
      self.assertAllEqual(result, np.invert(matrix.numpy()))

  def test_bitwise_not_signed_integers(self):
    for numpy_dtype, tensor_dtype, gx_func in (
        (np.int32, tf.int32, gxtftests.BitwiseNotInt32),
        (np.int64, tf.int64, gxtftests.BitwiseNotInt64),
    ):
      with self.subTest(dtype=tensor_dtype.name):
        dtype_info = np.iinfo(numpy_dtype)
        values = [dtype_info.min, -8, -1, 0, 7, dtype_info.max]
        self._check_bitwise_not(numpy_dtype, tensor_dtype, gx_func, values)

  def test_bitwise_not_unsigned_integers(self):
    uint32_values = [0, 7, 0x0F0F0F0F, 0x80000000, 0xAAAAAAAA, 0xFFFFFFFF]
    uint64_values = [
        0, 7, 0x0123456789ABCDEF, 0x8000000000000000,
        0xAAAAAAAAAAAAAAAA, 0xFFFFFFFFFFFFFFFF,
    ]
    for numpy_dtype, tensor_dtype, gx_func, values in (
        (np.uint32, tf.uint32, gxtftests.BitwiseNotUint32, uint32_values),
        (np.uint64, tf.uint64, gxtftests.BitwiseNotUint64, uint64_values),
    ):
      with self.subTest(dtype=tensor_dtype.name):
        self._check_bitwise_not(numpy_dtype, tensor_dtype, gx_func, values)

  def test_bitwise_not_named_integer(self):
    result = self._eval(
        gxtftests.BitwiseNotNamedInt32, tf.constant(7, dtype=tf.int32)
    )
    self.assertEqual(result.dtype, tf.int32)
    self.assertAllEqual(result, np.int32(-7))


if __name__ == "__main__":
  absltest.main()
