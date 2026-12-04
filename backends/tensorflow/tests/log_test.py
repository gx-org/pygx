"""Test GX math.Log with a TensorFlow backend.

Covers float32, float64, and bfloat16 across eager, tf.function, and XLA
execution, including NaN, +/-Inf, +/-0, negative inputs, tf.GradientTape
gradients, and GX grad.Reverse(math.Log).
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
_SAMPLE_VALUES = [0.0625, 0.25, 0.5, 1.0, 2.0, np.e, 4.0, 16.0, 100.0]
_GRADIENT_VALUES = [0.25, 0.5, 1.0, 2.0, 4.0]
_SPECIAL_VALUES = [
    float("nan"),
    float("inf"),
    float("-inf"),
    0.0,
    -0.0,
    -1.0,
    1.0,
]
_EXPECTED_SPECIAL = [
    float("nan"),
    float("inf"),
    float("nan"),
    float("-inf"),
    float("-inf"),
    float("nan"),
    0.0,
]
_LOG_FUNCTIONS = (
    (tf.float32, gxtftests.LogFloat32),
    (tf.float64, gxtftests.LogFloat64),
    (tf.bfloat16, gxtftests.LogBFloat16),
)
_LOG_VJP_FUNCTIONS = (
    (tf.float32, gxtftests.LogVJPFloat32),
    (tf.float64, gxtftests.LogVJPFloat64),
    (tf.bfloat16, gxtftests.LogVJPBFloat16),
)


class TfLogTest(tf.test.TestCase):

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

  def _assert_matches_special(
      self, actual: tf.Tensor, expected: list[float]
  ):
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

  def test_log(self):
    for dtype, gx_function in _LOG_FUNCTIONS:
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
          expected = np.log(tf.cast(tensor, tf.float64).numpy())
          for result in self._run_modes(gx_function, tensor):
            self.assertAllClose(
                tf.cast(result, tf.float64),
                expected,
                rtol=relative_tolerance,
                atol=absolute_tolerance,
            )

        special = tf.constant(_SPECIAL_VALUES, dtype=dtype)
        for result in self._run_modes(gx_function, special):
          self._assert_matches_special(result, _EXPECTED_SPECIAL)

    for numerator, denominator in zip(
        self._run_modes(
            gxtftests.LogFloat64, tf.constant(16.0, dtype=tf.float64)
        ),
        self._run_modes(
            gxtftests.LogFloat64, tf.constant(2.0, dtype=tf.float64)
        ),
    ):
      self.assertAllClose(
          numerator / denominator, 4.0, rtol=1e-12, atol=1e-12
      )

  def test_gradients(self):
    for dtype, gx_function in _LOG_FUNCTIONS:
      relative_tolerance, absolute_tolerance = _DTYPE_TOLERANCES[dtype]
      with self.subTest(dtype=dtype.name):
        inputs = tf.constant(_GRADIENT_VALUES, dtype=dtype)
        expected_gradient = 1.0 / tf.cast(inputs, tf.float64).numpy()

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

  def test_gx_reverse_gradient(self):
    for dtype, vjp_function in _LOG_VJP_FUNCTIONS:
      relative_tolerance, absolute_tolerance = _DTYPE_TOLERANCES[dtype]
      with self.subTest(dtype=dtype.name):
        cases = (
            (tf.constant(1.0, dtype=dtype), tf.constant(1.0, dtype=dtype)),
            (
                tf.constant([0.5, 1.0, 2.0, 4.0], dtype=dtype),
                tf.constant([1.0, 2.0, -3.0, 4.0], dtype=dtype),
            ),
        )
        for inputs, cotangent in cases:
          inputs_float64 = tf.cast(inputs, tf.float64).numpy()
          cotangent_float64 = tf.cast(cotangent, tf.float64).numpy()
          expected_forward = np.log(inputs_float64)
          expected_gradient = cotangent_float64 / inputs_float64

          def call_reverse(
              values, cotangent_values, vjp_function=vjp_function
          ):
            return vjp_function(tf.shape(values), values, cotangent_values)

          for runner in (
              call_reverse,
              tf.function(call_reverse),
              tf.function(call_reverse, jit_compile=True),
          ):
            forward, gradient = runner(inputs, cotangent)
            self.assertEqual(forward.dtype, dtype)
            self.assertEqual(gradient.dtype, dtype)
            self.assertAllClose(
                tf.cast(forward, tf.float64),
                expected_forward,
                rtol=relative_tolerance,
                atol=absolute_tolerance,
            )
            self.assertAllClose(
                tf.cast(gradient, tf.float64),
                expected_gradient,
                rtol=relative_tolerance,
                atol=absolute_tolerance,
            )


if __name__ == "__main__":
  absltest.main()
