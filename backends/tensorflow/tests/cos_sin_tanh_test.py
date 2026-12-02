"""Test GX math.Cos, math.Sin, and math.Tanh with a TensorFlow backend.

Covers float32, float64, and bfloat16 across eager, tf.function, and XLA
execution, including NaN, +/-Inf, +/-0 sign bits, bfloat16 Cos examples, and
gradients.
"""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests

_FLOAT_DTYPES = (tf.float32, tf.float64, tf.bfloat16)
_DTYPE_TOLERANCES = {
    tf.float32: (1e-5, 1e-5),
    tf.float64: (1e-12, 1e-12),
    tf.bfloat16: (1e-2, 1e-2),
}
_SAMPLE_VALUES = [
    -10.0,
    -np.pi,
    -np.pi / 2.0,
    -1.0,
    -0.5,
    0.0,
    0.5,
    1.0,
    np.pi / 2.0,
    np.pi,
    10.0,
]
_GRADIENT_VALUES = [-2.0, -0.5, 0.0, 0.5, 2.0]
_SPECIAL_VALUES = [float("nan"), float("inf"), float("-inf"), 0.0, -0.0]

_OPERATIONS = (
    (
        "cos",
        (
            gxtftests.CosFloat32,
            gxtftests.CosFloat64,
            gxtftests.CosBFloat16,
        ),
        np.cos,
        lambda values: -np.sin(values),
    ),
    (
        "sin",
        (
            gxtftests.SinFloat32,
            gxtftests.SinFloat64,
            gxtftests.SinBFloat16,
        ),
        np.sin,
        np.cos,
    ),
    (
        "tanh",
        (
            gxtftests.TanhFloat32,
            gxtftests.TanhFloat64,
            gxtftests.TanhBFloat16,
        ),
        np.tanh,
        lambda values: 1.0 - np.tanh(values) ** 2,
    ),
)


class TfCosSinTanhTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _run_modes(self, gx_function, tensor: tf.Tensor) -> list[tf.Tensor]:
    call_gx = lambda inputs: gx_function(tf.shape(inputs), inputs)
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

  def _assert_matches_special(self, actual: tf.Tensor, expected: np.ndarray):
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

  def test_cos_sin_tanh(self):
    for operation_name, gx_functions, numpy_reference, _ in _OPERATIONS:
      for dtype, gx_function in zip(_FLOAT_DTYPES, gx_functions):
        relative_tolerance, absolute_tolerance = _DTYPE_TOLERANCES[dtype]
        with self.subTest(operation=operation_name, dtype=dtype.name):
          values = tf.constant(_SAMPLE_VALUES, dtype=dtype)
          finite_inputs = (
              values,
              tf.reshape(values[:4], (1, 2, 2)),
              tf.constant(_SAMPLE_VALUES[0], dtype=dtype),
              tf.zeros((2, 0, 5), dtype=dtype),
          )
          for tensor in finite_inputs:
            expected = numpy_reference(tf.cast(tensor, tf.float64).numpy())
            for result in self._run_modes(gx_function, tensor):
              self.assertAllClose(
                  tf.cast(result, tf.float64),
                  expected,
                  rtol=relative_tolerance,
                  atol=absolute_tolerance,
              )

          special = tf.constant(_SPECIAL_VALUES, dtype=dtype)
          with np.errstate(invalid="ignore"):
            expected_special = numpy_reference(
                tf.cast(special, tf.float64).numpy()
            )
          for result in self._run_modes(gx_function, special):
            self._assert_matches_special(result, expected_special)

  def test_bfloat16_cos_examples(self):
    atomic = tf.constant(42.0, dtype=tf.bfloat16)
    expected_atomic = tf.constant(-0.40039062, dtype=tf.bfloat16)
    for result in self._run_modes(gxtftests.CosBFloat16, atomic):
      self.assertAllEqual(result, expected_atomic)

    array = tf.constant([0.0, 3.15159], dtype=tf.bfloat16)
    expected_array = tf.constant([1.0, -1.0], dtype=tf.bfloat16)
    for result in self._run_modes(gxtftests.CosBFloat16, array):
      self.assertAllEqual(result, expected_array)

  def test_gradients(self):
    for operation_name, gx_functions, _, gradient_reference in _OPERATIONS:
      for dtype, gx_function in zip(_FLOAT_DTYPES, gx_functions):
        relative_tolerance, absolute_tolerance = _DTYPE_TOLERANCES[dtype]
        with self.subTest(operation=operation_name, dtype=dtype.name):
          inputs = tf.constant(_GRADIENT_VALUES, dtype=dtype)
          expected_gradient = gradient_reference(
              tf.cast(inputs, tf.float64).numpy()
          )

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
