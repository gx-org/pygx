"""Test GX math.Sign with a TensorFlow backend.

Covers float32, float64, bfloat16, int32, int64, uint32, and uint64 across
eager, tf.function, and XLA execution, including NaN, +/-Inf, +/-0, normal
magnitudes down to dtype minimum normal, integer bounds, and tf.GradientTape
gradients.
"""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests

_FLOAT_SAMPLE_VALUES = [
    -10.5,
    -2.0,
    -1.0,
    -0.5,
    -0.1,
    0.0,
    0.1,
    0.5,
    1.0,
    2.0,
    10.5,
]
_GRADIENT_VALUES = [-2.0, -0.5, 0.0, 0.5, 2.0]
_SPECIAL_VALUES = [float("nan"), float("inf"), float("-inf"), 0.0, -0.0]
_EXPECTED_SPECIAL = [float("nan"), 1.0, -1.0, 0.0, -0.0]
_SMALLEST_NORMAL = {
    tf.float32: 2.0**-126,
    tf.float64: 2.0**-1022,
    tf.bfloat16: 2.0**-126,
}
_FLOAT_SIGN_FUNCTIONS = (
    (tf.float32, gxtftests.SignFloat32),
    (tf.float64, gxtftests.SignFloat64),
    (tf.bfloat16, gxtftests.SignBFloat16),
)
_SIGNED_INT_SIGN_FUNCTIONS = (
    (np.int32, tf.int32, gxtftests.SignInt32),
    (np.int64, tf.int64, gxtftests.SignInt64),
)
_UNSIGNED_INT_SIGN_FUNCTIONS = (
    (np.uint32, tf.uint32, gxtftests.SignUint32),
    (np.uint64, tf.uint64, gxtftests.SignUint64),
)


class TfSignTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _run_modes(self, gx_function, tensor: tf.Tensor) -> list[tf.Tensor]:
    def call_gx(inputs):
      return gx_function(tf.shape(inputs), inputs)

    results = []
    for runner in (
        call_gx,
        tf.function(call_gx),
        tf.function(call_gx, jit_compile=True),
    ):
      result = runner(tensor)
      self.assertEqual(result.dtype, tensor.dtype)
      self.assertEqual(result.shape, tensor.shape)
      results.append(result)
    return results

  def _assert_matches_float_special(
      self,
      actual: tf.Tensor,
      expected: list[float],
      *,
      check_negative_zero: bool,
  ):
    actual_float64 = tf.cast(actual, tf.float64).numpy()
    expected_float64 = np.asarray(expected, dtype=np.float64)
    self.assertAllEqual(np.isnan(actual_float64), np.isnan(expected_float64))
    non_nan = ~np.isnan(expected_float64)
    self.assertAllEqual(actual_float64[non_nan], expected_float64[non_nan])
    positive_zeros = (expected_float64 == 0.0) & ~np.signbit(expected_float64)
    if np.any(positive_zeros):
      self.assertAllEqual(
          np.signbit(actual_float64[positive_zeros]),
          np.signbit(expected_float64[positive_zeros]),
      )
    if check_negative_zero:
      negative_zeros = (expected_float64 == 0.0) & np.signbit(expected_float64)
      if np.any(negative_zeros):
        self.assertAllEqual(
            np.signbit(actual_float64[negative_zeros]),
            np.signbit(expected_float64[negative_zeros]),
        )

  def test_sign_floats(self):
    for dtype, gx_function in _FLOAT_SIGN_FUNCTIONS:
      with self.subTest(dtype=dtype.name):
        smallest_normal = _SMALLEST_NORMAL[dtype]
        values = tf.constant(
            _FLOAT_SAMPLE_VALUES + [-smallest_normal, smallest_normal],
            dtype=dtype,
        )
        finite_inputs = (
            values,
            tf.reshape(values[:4], (1, 2, 2)),
            tf.constant(_FLOAT_SAMPLE_VALUES[0], dtype=dtype),
            tf.zeros((2, 0, 5), dtype=dtype),
        )
        for tensor in finite_inputs:
          expected = np.sign(tf.cast(tensor, tf.float64).numpy())
          for result in self._run_modes(gx_function, tensor):
            self.assertAllEqual(tf.cast(result, tf.float64), expected)

        special = tf.constant(_SPECIAL_VALUES, dtype=dtype)
        for result, check_negative_zero in zip(
            self._run_modes(gx_function, special), (False, False, True)
        ):
          self._assert_matches_float_special(
              result, _EXPECTED_SPECIAL, check_negative_zero=check_negative_zero
          )

  def test_sign_signed_integers(self):
    for np_dtype, tf_dtype, gx_function in _SIGNED_INT_SIGN_FUNCTIONS:
      with self.subTest(dtype=tf_dtype.name):
        info = np.iinfo(np_dtype)
        values = np.array(
            [
                info.min,
                info.min + 1,
                -100,
                -1,
                0,
                1,
                100,
                info.max - 1,
                info.max,
            ],
            dtype=np_dtype,
        )
        inputs = (
            tf.constant(values, dtype=tf_dtype),
            tf.constant(values.reshape(1, 3, 3), dtype=tf_dtype),
            tf.constant(info.min, dtype=tf_dtype),
            tf.constant(0, dtype=tf_dtype),
            tf.zeros((2, 0, 5), dtype=tf_dtype),
        )
        for tensor in inputs:
          expected = np.sign(tensor.numpy())
          for result in self._run_modes(gx_function, tensor):
            self.assertAllEqual(result, expected)

    for runner in (
        gxtftests.SignConstInt32,
        tf.function(gxtftests.SignConstInt32),
        tf.function(gxtftests.SignConstInt32, jit_compile=True),
    ):
      result = runner()
      self.assertEqual(result.dtype, tf.int32)
      self.assertAllEqual(result, np.array([-1, 0, 1], dtype=np.int32))

  def test_sign_unsigned_integers(self):
    for np_dtype, tf_dtype, gx_function in _UNSIGNED_INT_SIGN_FUNCTIONS:
      with self.subTest(dtype=tf_dtype.name):
        info = np.iinfo(np_dtype)
        high_bit = 1 << (info.bits - 1)
        values = np.array(
            [0, 1, 2, 42, high_bit, info.max],
            dtype=np_dtype,
        )
        inputs = (
            tf.constant(values, dtype=tf_dtype),
            tf.constant(values.reshape(2, 3), dtype=tf_dtype),
            tf.constant(0, dtype=tf_dtype),
            tf.constant(info.max, dtype=tf_dtype),
            tf.zeros((2, 0, 5), dtype=tf_dtype),
        )
        for tensor in inputs:
          expected = (tensor.numpy() > 0).astype(np_dtype)
          for result in self._run_modes(gx_function, tensor):
            self.assertAllEqual(result, expected)

        input_signature = [tf.TensorSpec(shape=[None, 3], dtype=tf_dtype)]

        def call_dynamic(inputs, gx_function=gx_function):
          return gx_function(tf.shape(inputs), inputs)

        batch = tf.constant(values.reshape(2, 3), dtype=tf_dtype)
        expected_batch = (batch.numpy() > 0).astype(np_dtype)
        for runner in (
            tf.function(call_dynamic, input_signature=input_signature),
            tf.function(
                call_dynamic, input_signature=input_signature, jit_compile=True
            ),
        ):
          result = runner(batch)
          self.assertEqual(result.dtype, tf_dtype)
          self.assertAllEqual(result, expected_batch)

    for runner in (
        gxtftests.SignConstUint32,
        tf.function(gxtftests.SignConstUint32),
        tf.function(gxtftests.SignConstUint32, jit_compile=True),
    ):
      result = runner()
      self.assertEqual(result.dtype, tf.uint32)
      self.assertAllEqual(result, np.array([0, 1, 1], dtype=np.uint32))

  def test_gradients(self):
    for dtype, gx_function in _FLOAT_SIGN_FUNCTIONS:
      with self.subTest(dtype=dtype.name):
        inputs = tf.constant(_GRADIENT_VALUES, dtype=dtype)
        expected_gradient = np.zeros_like(inputs.numpy())

        def compute_gradient(tensor, gx_function=gx_function):
          with tf.GradientTape() as tape:
            tape.watch(tensor)
            outputs = gx_function(tf.shape(tensor), tensor)
          return tape.gradient(outputs, tensor)

        for runner in (
            compute_gradient,
            tf.function(compute_gradient),
            tf.function(compute_gradient, jit_compile=True),
        ):
          gradient = runner(inputs)
          self.assertEqual(gradient.dtype, dtype)
          self.assertEqual(gradient.shape, inputs.shape)
          self.assertAllEqual(gradient, expected_gradient)


if __name__ == "__main__":
  absltest.main()
