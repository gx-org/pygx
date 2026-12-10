"""Test GX num.ArgMin/num.ArgMax and ArgMinOut/ArgMaxOut with TensorFlow.

Covers axis reductions, float32/float64/bfloat16/int32/int64/uint32/uint64
inputs, int32/int64/uint32/uint64 output dtypes, tie-breaking (first index),
NaN selection per compute.StandardOps.ArgMinMax, empty non-reduced axes, dynamic
shapes, non-differentiable gradients, and rand ArgMax across eager, tf.function,
and XLA execution.
"""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfArgMinMaxTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _eval_modes(self, func, *args):
    return [
        func(*args),
        tf.function(func)(*args),
        tf.function(func, jit_compile=True)(*args),
    ]

  def _eval_1d(self, gx_func, x_tensor):
    return self._eval_modes(lambda a: gx_func(a.shape[0], a), x_tensor)

  def _eval_2d(self, gx_func, x_tensor):
    return self._eval_modes(
        lambda a: gx_func(a.shape[0], a.shape[1], a), x_tensor
    )

  def test_1d_and_2d_basic(self):
    values_1d = np.array([-1.0, 2.0, -4.0, 8.0, -16.0], dtype=np.float32)
    tensor_1d = tf.constant(values_1d)
    for result in self._eval_1d(gxtftests.ArgMax1DFloat32, tensor_1d):
      self.assertEqual(result.dtype, tf.int64)
      self.assertEqual(result.shape, ())
      self.assertAllEqual(result, np.int64(3))
    for result in self._eval_1d(gxtftests.ArgMin1DFloat32, tensor_1d):
      self.assertEqual(result.dtype, tf.int64)
      self.assertEqual(result.shape, ())
      self.assertAllEqual(result, np.int64(4))

    values_2d = np.array([[-1.0, 4.0, 2.0], [0.0, 2.0, 5.0]], dtype=np.float32)
    tensor_2d = tf.constant(values_2d)
    for label, gx_func, numpy_func, axis in [
        ("argmax_axis0", gxtftests.ArgMax2DAxis0Float32, np.argmax, 0),
        ("argmax_axis1", gxtftests.ArgMax2DAxis1Float32, np.argmax, 1),
        ("argmin_axis0", gxtftests.ArgMin2DAxis0Float32, np.argmin, 0),
        ("argmin_axis1", gxtftests.ArgMin2DAxis1Float32, np.argmin, 1),
    ]:
      with self.subTest(case=label, axis=axis):
        expected = numpy_func(values_2d, axis=axis).astype(np.int64)
        for result in self._eval_2d(gx_func, tensor_2d):
          self.assertEqual(result.dtype, tf.int64)
          self.assertEqual(result.shape, expected.shape)
          self.assertAllEqual(result, expected)

    values_3d = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    tensor_3d = tf.constant(values_3d)
    for result in self._eval_modes(
        lambda a: gxtftests.ArgMax3DAxis1Float32(
            a.shape[0], a.shape[1], a.shape[2], a
        ),
        tensor_3d,
    ):
      self.assertEqual(result.dtype, tf.int64)
      self.assertAllEqual(result, np.argmax(values_3d, axis=1))
    for result in self._eval_modes(
        lambda a: gxtftests.ArgMin3DAxis2Float32(
            a.shape[0], a.shape[1], a.shape[2], a
        ),
        tensor_3d,
    ):
      self.assertEqual(result.dtype, tf.int64)
      self.assertAllEqual(result, np.argmin(values_3d, axis=2))

  def test_output_dtypes(self):
    values = np.array([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]], dtype=np.float32)
    tensor = tf.constant(values)
    cases = [
        (
            "argmax_int32",
            gxtftests.ArgMaxOutAxis0Int32,
            np.argmax,
            0,
            tf.int32,
            np.int32,
        ),
        (
            "argmax_int64",
            gxtftests.ArgMaxOutAxis1Int64,
            np.argmax,
            1,
            tf.int64,
            np.int64,
        ),
        (
            "argmin_int64",
            gxtftests.ArgMinOutAxis0Int64,
            np.argmin,
            0,
            tf.int64,
            np.int64,
        ),
        (
            "argmax_uint32",
            gxtftests.ArgMaxOutAxis0Uint32,
            np.argmax,
            0,
            tf.uint32,
            np.uint32,
        ),
        (
            "argmin_uint32",
            gxtftests.ArgMinOutAxis1Uint32,
            np.argmin,
            1,
            tf.uint32,
            np.uint32,
        ),
        (
            "argmax_uint64",
            gxtftests.ArgMaxOutAxis0Uint64,
            np.argmax,
            0,
            tf.uint64,
            np.uint64,
        ),
        (
            "argmin_uint64",
            gxtftests.ArgMinOutAxis1Uint64,
            np.argmin,
            1,
            tf.uint64,
            np.uint64,
        ),
    ]
    for label, gx_func, numpy_func, axis, tf_dtype, np_dtype in cases:
      with self.subTest(case=label, out_dtype=tf_dtype.name):
        expected = numpy_func(values, axis=axis).astype(np_dtype)
        for result in self._eval_2d(gx_func, tensor):
          self.assertEqual(result.dtype, tf_dtype)
          self.assertEqual(result.shape, expected.shape)
          self.assertAllEqual(result, expected)

    matrix_int32 = np.array([[4, 1, 2], [3, 5, 1]], dtype=np.int32)
    for result in self._eval_2d(
        gxtftests.ArgMinOutAxis1Int32, tf.constant(matrix_int32)
    ):
      self.assertEqual(result.dtype, tf.int32)
      self.assertAllEqual(result, np.array([1, 2], dtype=np.int32))

    x_generic = tf.constant([5.0, 2.0, 9.0, 2.0], dtype=tf.float32)
    for result in self._eval_1d(gxtftests.ArgMaxOutGenericInt32, x_generic):
      self.assertEqual(result.dtype, tf.int32)
      self.assertAllEqual(result, np.int32(2))
    for result in self._eval_1d(gxtftests.ArgMaxOutGenericUint64, x_generic):
      self.assertEqual(result.dtype, tf.uint64)
      self.assertAllEqual(result, np.uint64(2))

  def test_input_dtypes(self):
    x_float64 = np.array([3.5, -2.25, 7.75, 7.75], dtype=np.float64)
    for result in self._eval_1d(
        gxtftests.ArgMax1DFloat64, tf.constant(x_float64)
    ):
      self.assertAllEqual(result, np.int64(2))
    for result in self._eval_1d(
        gxtftests.ArgMin1DFloat64, tf.constant(x_float64)
    ):
      self.assertAllEqual(result, np.int64(1))

    x_bfloat16 = tf.constant([5.0, -2.0, 3.0, 5.0], dtype=tf.bfloat16)
    for result in self._eval_1d(gxtftests.ArgMax1DBFloat16, x_bfloat16):
      self.assertAllEqual(result, np.int64(0))
    for result in self._eval_1d(gxtftests.ArgMin1DBFloat16, x_bfloat16):
      self.assertAllEqual(result, np.int64(1))

    x_int32 = np.array([[4, 1, 2], [3, 5, 1]], dtype=np.int32)
    for result in self._eval_2d(
        gxtftests.ArgMax2DAxis0Int32, tf.constant(x_int32)
    ):
      self.assertAllEqual(result, np.array([0, 1, 0], dtype=np.int64))

    x_int64 = np.array([[4, -9, 2], [-3, 5, -9]], dtype=np.int64)
    for result in self._eval_2d(
        gxtftests.ArgMin2DAxis1Int64, tf.constant(x_int64)
    ):
      self.assertAllEqual(result, np.array([1, 2], dtype=np.int64))

    # Values >= 2^31 and >= 2^63 verify unsigned (not signed) comparison.
    x_uint32 = np.array([10, 0x80000000, 0xFFFFFFFF, 5], dtype=np.uint32)
    for result in self._eval_1d(
        gxtftests.ArgMax1DUint32, tf.constant(x_uint32)
    ):
      self.assertAllEqual(result, np.int64(2))
    for result in self._eval_1d(
        gxtftests.ArgMin1DUint32, tf.constant(x_uint32)
    ):
      self.assertAllEqual(result, np.int64(3))

    x_uint64 = np.array(
        [10, 0x8000000000000000, 0xFFFFFFFFFFFFFFFF, 5], dtype=np.uint64
    )
    for result in self._eval_1d(
        gxtftests.ArgMax1DUint64, tf.constant(x_uint64)
    ):
      self.assertAllEqual(result, np.int64(2))
    for result in self._eval_1d(
        gxtftests.ArgMin1DUint64, tf.constant(x_uint64)
    ):
      self.assertAllEqual(result, np.int64(3))

  def test_ties_return_first_index(self):
    for values, want_max, want_min in [
        ([5.0, 5.0, 5.0, 5.0], 0, 0),
        ([1.0, 7.0, 7.0, 2.0, 7.0], 1, 0),
        ([9.0, -3.0, 4.0, -3.0, -3.0], 0, 1),
        ([-0.0, 0.0, -0.0], 0, 0),
        ([-np.inf, 0.0, np.inf, np.inf], 2, 0),
    ]:
      tensor = tf.constant(values, dtype=tf.float32)
      for result in self._eval_1d(gxtftests.ArgMax1DFloat32, tensor):
        self.assertAllEqual(result, np.int64(want_max))
      for result in self._eval_1d(gxtftests.ArgMin1DFloat32, tensor):
        self.assertAllEqual(result, np.int64(want_min))

    zeros = tf.zeros((1024,), dtype=tf.float32)
    for result in self._eval_1d(gxtftests.ArgMax1DFloat32, zeros):
      self.assertAllEqual(result, np.int64(0))
    for result in self._eval_1d(gxtftests.ArgMin1DFloat32, zeros):
      self.assertAllEqual(result, np.int64(0))

    ties_2d = np.array(
        [[0, 0, 1, 1], [1, 1, 0, 0], [0, 1, 0, 1]], dtype=np.float32
    )
    tensor_2d = tf.constant(ties_2d)
    for result in self._eval_2d(gxtftests.ArgMax2DAxis1Float32, tensor_2d):
      self.assertAllEqual(result, np.argmax(ties_2d, axis=1))
    for result in self._eval_2d(gxtftests.ArgMin2DAxis1Float32, tensor_2d):
      self.assertAllEqual(result, np.argmin(ties_2d, axis=1))

  def test_nan_selection(self):
    # compute.StandardOps.ArgMinMax selects NaN when present in a slice.
    nan_1d_cases = [
        ([np.nan, 1.0, 2.0], 0),
        ([1.0, np.nan, 2.0], 1),
        ([1.0, 2.0, np.nan], 2),
        ([1.0, np.nan, np.nan, 5.0], 1),
        ([np.nan, np.nan, np.nan], 0),
    ]
    for values, want_index in nan_1d_cases:
      with self.subTest(values=values):
        tensor_float32 = tf.constant(values, dtype=tf.float32)
        tensor_float64 = tf.constant(values, dtype=tf.float64)
        tensor_bfloat16 = tf.constant(values, dtype=tf.bfloat16)
        for gx_func, tensor in [
            (gxtftests.ArgMax1DFloat32, tensor_float32),
            (gxtftests.ArgMin1DFloat32, tensor_float32),
            (gxtftests.ArgMax1DFloat64, tensor_float64),
            (gxtftests.ArgMin1DFloat64, tensor_float64),
            (gxtftests.ArgMax1DBFloat16, tensor_bfloat16),
            (gxtftests.ArgMin1DBFloat16, tensor_bfloat16),
        ]:
          for result in self._eval_1d(gx_func, tensor):
            self.assertAllEqual(result, np.int64(want_index))

    values_2d = np.array(
        [[1.0, np.nan, 3.0], [np.nan, 2.0, 4.0], [5.0, 6.0, 2.0]],
        dtype=np.float32,
    )
    tensor_2d = tf.constant(values_2d)
    for result in self._eval_2d(gxtftests.ArgMax2DAxis0Float32, tensor_2d):
      self.assertAllEqual(result, np.array([1, 0, 1], dtype=np.int64))
    for result in self._eval_2d(gxtftests.ArgMin2DAxis0Float32, tensor_2d):
      self.assertAllEqual(result, np.array([1, 0, 2], dtype=np.int64))
    for result in self._eval_2d(gxtftests.ArgMax2DAxis1Float32, tensor_2d):
      self.assertAllEqual(result, np.array([1, 0, 1], dtype=np.int64))
    for result in self._eval_2d(gxtftests.ArgMin2DAxis1Float32, tensor_2d):
      self.assertAllEqual(result, np.array([1, 0, 2], dtype=np.int64))
    for result in self._eval_2d(gxtftests.ArgMaxOutAxis0Int32, tensor_2d):
      self.assertEqual(result.dtype, tf.int32)
      self.assertAllEqual(result, np.array([1, 0, 1], dtype=np.int32))
    for result in self._eval_2d(gxtftests.ArgMaxOutAxis0Uint32, tensor_2d):
      self.assertEqual(result.dtype, tf.uint32)
      self.assertAllEqual(result, np.array([1, 0, 1], dtype=np.uint32))

  def test_empty_non_reduced_axis_and_dynamic_shape(self):
    empty_rows = tf.zeros((0, 3), dtype=tf.float32)
    for result in self._eval_2d(gxtftests.ArgMax2DAxis1Float32, empty_rows):
      self.assertEqual(result.dtype, tf.int64)
      self.assertEqual(result.shape, (0,))

    empty_columns = tf.zeros((2, 0), dtype=tf.float32)
    for result in self._eval_2d(gxtftests.ArgMin2DAxis0Float32, empty_columns):
      self.assertEqual(result.dtype, tf.int64)
      self.assertEqual(result.shape, (0,))

    def argmax_dynamic(a):
      return gxtftests.ArgMax2DAxis1Float32(a.shape[0], a.shape[1], a)

    signature = [tf.TensorSpec(shape=[None, None], dtype=tf.float32)]
    for compiled in (
        tf.function(argmax_dynamic, input_signature=signature),
        tf.function(
            argmax_dynamic, input_signature=signature, jit_compile=True
        ),
    ):
      batch_a = np.array([[1.0, 4.0, 2.0], [5.0, np.nan, 3.0]], np.float32)
      self.assertAllEqual(
          compiled(tf.constant(batch_a)), np.array([1, 1], dtype=np.int64)
      )
      batch_b = np.array([[7.0, 7.0, 3.0, 1.0]], np.float32)
      self.assertAllEqual(
          compiled(tf.constant(batch_b)), np.array([0], dtype=np.int64)
      )

  def test_gradient_none_and_rand_argmax(self):
    x = tf.constant([1.0, 4.0, 2.0], dtype=tf.float32)
    with tf.GradientTape() as tape:
      tape.watch(x)
      output = gxtftests.ArgMax1DFloat32(x.shape[0], x)
    self.assertIsNone(tape.gradient(output, x))

    for result in self._eval_modes(gxtftests.RandArgMax):
      self.assertEqual(result.dtype, tf.int64)
      self.assertAllEqual(result, np.array([1, 1, 0], dtype=np.int64))


if __name__ == "__main__":
  absltest.main()
