"""Test GX math.Expm1 with a TensorFlow backend.

Covers float32, float64, and bfloat16 across eager, tf.function, and XLA
execution, including small-magnitude accuracy near zero, NaN, +/-Inf, +/-0 sign
bits, overflow/underflow, and tf.GradientTape gradients.
"""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests

_DTYPE_TOLERANCES = {
    tf.float32: (1e-5, 1e-5),
    tf.float64: (1e-12, 1e-12),
    tf.bfloat16: (1e-2, 1e-2),
}
_SAMPLE_VALUES = [-10.0, -2.0, -1.0, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0, 2.0, 5.0]
_SMALL_VALUES = {
    tf.float32: ([-1e-5, -1e-7, 1e-7, 1e-5], 1e-5),
    tf.float64: ([-1e-12, -1e-15, 1e-15, 1e-12], 1e-12),
    tf.bfloat16: ([-1e-3, -1e-4, 1e-4, 1e-3], 2e-2),
}
_GRADIENT_VALUES = [-2.0, -0.5, 0.0, 0.5, 2.0]
_SPECIAL_VALUES = [
    float("nan"),
    float("inf"),
    float("-inf"),
    0.0,
    -0.0,
    1000.0,
    -1000.0,
]
_EXPECTED_SPECIAL = [
    float("nan"),
    float("inf"),
    -1.0,
    0.0,
    -0.0,
    float("inf"),
    -1.0,
]
_EXPM1_FUNCTIONS = (
    (tf.float32, gxtftests.Expm1Float32),
    (tf.float64, gxtftests.Expm1Float64),
    (tf.bfloat16, gxtftests.Expm1BFloat16),
)


class TfExpm1Test(tf.test.TestCase):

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

  def _assert_matches_special(self, actual: tf.Tensor, expected: list[float]):
    actual_float64 = tf.cast(actual, tf.float64).numpy()
    expected_float64 = np.asarray(expected, dtype=np.float64)
    self.assertAllEqual(np.isnan(actual_float64), np.isnan(expected_float64))
    non_nan = ~np.isnan(expected_float64)
    self.assertAllEqual(actual_float64[non_nan], expected_float64[non_nan])
    zeros = expected_float64 == 0.0
    if np.any(zeros):
      self.assertAllEqual(
          np.signbit(actual_float64[zeros]),
          np.signbit(expected_float64[zeros]),
      )

  def test_expm1(self):
    for dtype, gx_function in _EXPM1_FUNCTIONS:
      relative_tolerance, absolute_tolerance = _DTYPE_TOLERANCES[dtype]
      with self.subTest(dtype=dtype.name):
        values = tf.constant(_SAMPLE_VALUES, dtype=dtype)
        finite_inputs = (
            values,
            tf.reshape(values[:4], (1, 2, 2)),
            tf.constant(_SAMPLE_VALUES[0], dtype=dtype),
            tf.zeros((2, 0, 5), dtype=dtype),
        )
        for tensor in finite_inputs:
          expected = np.expm1(tf.cast(tensor, tf.float64).numpy())
          for result in self._run_modes(gx_function, tensor):
            self.assertAllClose(
                tf.cast(result, tf.float64),
                expected,
                rtol=relative_tolerance,
                atol=absolute_tolerance,
            )

        small_values, small_relative_tolerance = _SMALL_VALUES[dtype]
        small = tf.constant(small_values, dtype=dtype)
        expected_small = np.expm1(tf.cast(small, tf.float64).numpy())
        for result in self._run_modes(gx_function, small):
          self.assertAllClose(
              tf.cast(result, tf.float64),
              expected_small,
              rtol=small_relative_tolerance,
              atol=0.0,
          )

        special = tf.constant(_SPECIAL_VALUES, dtype=dtype)
        for result in self._run_modes(gx_function, special):
          self._assert_matches_special(result, _EXPECTED_SPECIAL)

  def test_gradients(self):
    for dtype, gx_function in _EXPM1_FUNCTIONS:
      relative_tolerance, absolute_tolerance = _DTYPE_TOLERANCES[dtype]
      with self.subTest(dtype=dtype.name):
        inputs = tf.constant(_GRADIENT_VALUES, dtype=dtype)
        expected_gradient = np.exp(tf.cast(inputs, tf.float64).numpy())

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
          self.assertAllClose(
              tf.cast(gradient, tf.float64),
              expected_gradient,
              rtol=relative_tolerance,
              atol=absolute_tolerance,
          )


if __name__ == "__main__":
  absltest.main()
