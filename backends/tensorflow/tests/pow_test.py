"""Test GX floating-point math.Pow with a TensorFlow backend.

Covers float32, float64, and bfloat16 across eager, tf.function, and XLA
execution, including NaN, +/-Inf, +/-0 sign bits, scalar/array broadcasting,
dynamic shapes, compile-time constants, and tf.GradientTape gradients.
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
_FLOAT_BASE_SAMPLES = [
    0.25,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    -2.0,
    -0.5,
    0.0,
    2.5,
]
_FLOAT_EXPONENT_SAMPLES = [
    2.0,
    -1.0,
    0.5,
    0.0,
    -2.0,
    3.0,
    1.5,
    3.0,
    2.0,
    4.0,
    -0.5,
]
_GRADIENT_BASES = [0.5, 1.0, 2.0, 4.0]
_GRADIENT_EXPONENTS = [-1.5, 0.0, 0.5, 2.0]
_QUIET_NAN = float("nan")
_POSITIVE_INF = float("inf")
_NEGATIVE_INF = float("-inf")
_SPECIAL_CASES = (
    (1.0, _QUIET_NAN, 1.0),
    (1.0, _POSITIVE_INF, 1.0),
    (1.0, _NEGATIVE_INF, 1.0),
    (-1.0, _POSITIVE_INF, 1.0),
    (-1.0, _NEGATIVE_INF, 1.0),
    (_QUIET_NAN, 0.0, 1.0),
    (_QUIET_NAN, -0.0, 1.0),
    (_QUIET_NAN, 2.0, _QUIET_NAN),
    (2.0, _QUIET_NAN, _QUIET_NAN),
    (_QUIET_NAN, _QUIET_NAN, _QUIET_NAN),
    (0.0, 0.0, 1.0),
    (-0.0, 0.0, 1.0),
    (0.0, -0.0, 1.0),
    (-0.0, -0.0, 1.0),
    (0.0, 1.0, 0.0),
    (-0.0, 1.0, -0.0),
    (-0.0, 2.0, 0.0),
    (-0.0, 3.0, -0.0),
    (-0.0, 0.5, 0.0),
    (-0.0, 2.5, 0.0),
    (0.0, -1.0, _POSITIVE_INF),
    (-0.0, -1.0, _NEGATIVE_INF),
    (-0.0, -2.0, _POSITIVE_INF),
    (-0.0, -0.5, _POSITIVE_INF),
    (-0.0, -2.5, _POSITIVE_INF),
    (0.0, _POSITIVE_INF, 0.0),
    (-0.0, _POSITIVE_INF, 0.0),
    (0.0, _NEGATIVE_INF, _POSITIVE_INF),
    (-0.0, _NEGATIVE_INF, _POSITIVE_INF),
    (_POSITIVE_INF, 1.0, _POSITIVE_INF),
    (_POSITIVE_INF, -1.0, 0.0),
    (_POSITIVE_INF, 0.0, 1.0),
    (_POSITIVE_INF, -0.0, 1.0),
    (_POSITIVE_INF, _POSITIVE_INF, _POSITIVE_INF),
    (_POSITIVE_INF, _NEGATIVE_INF, 0.0),
    (_NEGATIVE_INF, 1.0, _NEGATIVE_INF),
    (_NEGATIVE_INF, 2.0, _POSITIVE_INF),
    (_NEGATIVE_INF, 3.0, _NEGATIVE_INF),
    (_NEGATIVE_INF, 0.5, _POSITIVE_INF),
    (_NEGATIVE_INF, 2.5, _POSITIVE_INF),
    (_NEGATIVE_INF, -1.0, -0.0),
    (_NEGATIVE_INF, -2.0, 0.0),
    (_NEGATIVE_INF, -3.0, -0.0),
    (_NEGATIVE_INF, -0.5, 0.0),
    (_NEGATIVE_INF, _POSITIVE_INF, _POSITIVE_INF),
    (_NEGATIVE_INF, _NEGATIVE_INF, 0.0),
    (-2.0, 0.5, _QUIET_NAN),
    (-2.0, -0.5, _QUIET_NAN),
    (0.5, _POSITIVE_INF, 0.0),
    (0.5, _NEGATIVE_INF, _POSITIVE_INF),
    (2.0, _POSITIVE_INF, _POSITIVE_INF),
    (2.0, _NEGATIVE_INF, 0.0),
    (-0.5, _POSITIVE_INF, 0.0),
    (-0.5, _NEGATIVE_INF, _POSITIVE_INF),
    (-2.0, _POSITIVE_INF, _POSITIVE_INF),
    (-2.0, _NEGATIVE_INF, 0.0),
)
_FLOAT_POW_FUNCTIONS = (
    (tf.float32, gxtftests.PowFloat32),
    (tf.float64, gxtftests.PowFloat64),
    (tf.bfloat16, gxtftests.PowBFloat16),
)


class TfPowTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _evaluate_modes(self, operation, *arguments) -> list[tf.Tensor]:
    return [
        operation(*arguments),
        tf.function(operation)(*arguments),
        tf.function(operation, jit_compile=True)(*arguments),
    ]

  def _run_modes(
      self, gx_function, base_tensor: tf.Tensor, exponent_tensor: tf.Tensor
  ) -> list[tf.Tensor]:
    def call_gx(bases, exponents):
      return gx_function(tf.shape(bases), bases, exponents)

    results = []
    for result in self._evaluate_modes(call_gx, base_tensor, exponent_tensor):
      self.assertEqual(result.dtype, base_tensor.dtype)
      self.assertEqual(result.shape, base_tensor.shape)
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

  def test_pow_floats(self):
    special_bases = [case[0] for case in _SPECIAL_CASES]
    special_exponents = [case[1] for case in _SPECIAL_CASES]
    special_expected = [case[2] for case in _SPECIAL_CASES]

    for dtype, gx_function in _FLOAT_POW_FUNCTIONS:
      relative_tolerance, absolute_tolerance = _DTYPE_TOLERANCES[dtype]
      with self.subTest(dtype=dtype.name):
        bases = tf.constant(_FLOAT_BASE_SAMPLES, dtype=dtype)
        exponents = tf.constant(_FLOAT_EXPONENT_SAMPLES, dtype=dtype)
        finite_inputs = (
            (bases, exponents),
            (
                tf.reshape(bases[:4], (1, 2, 2)),
                tf.reshape(exponents[:4], (1, 2, 2)),
            ),
            (
                tf.constant(_FLOAT_BASE_SAMPLES[0], dtype=dtype),
                tf.constant(_FLOAT_EXPONENT_SAMPLES[0], dtype=dtype),
            ),
            (
                tf.zeros((2, 0, 5), dtype=dtype),
                tf.zeros((2, 0, 5), dtype=dtype),
            ),
        )
        for base_tensor, exponent_tensor in finite_inputs:
          expected = np.power(
              tf.cast(base_tensor, tf.float64).numpy(),
              tf.cast(exponent_tensor, tf.float64).numpy(),
          )
          for result in self._run_modes(
              gx_function, base_tensor, exponent_tensor
          ):
            self.assertAllClose(
                tf.cast(result, tf.float64),
                expected,
                rtol=relative_tolerance,
                atol=absolute_tolerance,
            )

        special_base_tensor = tf.constant(special_bases, dtype=dtype)
        special_exponent_tensor = tf.constant(special_exponents, dtype=dtype)
        for result in self._run_modes(
            gx_function, special_base_tensor, special_exponent_tensor
        ):
          self._assert_matches_special(result, special_expected)

        input_signature = [
            tf.TensorSpec(shape=[None, 2], dtype=dtype),
            tf.TensorSpec(shape=[None, 2], dtype=dtype),
        ]

        def call_dynamic(
            dynamic_base_input,
            dynamic_exponent_input,
            gx_function=gx_function,
        ):
          return gx_function(
              tf.shape(dynamic_base_input),
              dynamic_base_input,
              dynamic_exponent_input,
          )

        dynamic_bases = tf.constant([[2.0, 3.0], [4.0, 0.5]], dtype=dtype)
        dynamic_exponents = tf.constant([[3.0, 2.0], [0.5, -1.0]], dtype=dtype)
        dynamic_expected = np.power(
            tf.cast(dynamic_bases, tf.float64).numpy(),
            tf.cast(dynamic_exponents, tf.float64).numpy(),
        )
        for runner in (
            tf.function(call_dynamic, input_signature=input_signature),
            tf.function(
                call_dynamic, input_signature=input_signature, jit_compile=True
            ),
        ):
          result = runner(dynamic_bases, dynamic_exponents)
          self.assertEqual(result.dtype, dtype)
          self.assertAllClose(
              tf.cast(result, tf.float64),
              dynamic_expected,
              rtol=relative_tolerance,
              atol=absolute_tolerance,
          )

  def test_pow_scalar_broadcast_and_constants(self):
    float32_array = tf.constant([[2.0, 3.0], [4.0, 5.0]], dtype=tf.float32)
    float32_scalar = tf.constant(2.0, dtype=tf.float32)
    for operation, arguments, expected_dtype, expected_output in (
        (
            lambda array, scalar: gxtftests.PowArrayScalarFloat32(
                tf.shape(array), array, scalar
            ),
            (float32_array, float32_scalar),
            tf.float32,
            [[4.0, 9.0], [16.0, 25.0]],
        ),
        (
            lambda scalar, array: gxtftests.PowScalarArrayFloat32(
                tf.shape(array), scalar, array
            ),
            (float32_scalar, float32_array),
            tf.float32,
            [[4.0, 8.0], [16.0, 32.0]],
        ),
        (
            lambda array, scalar: gxtftests.PowArrayScalarFloat32(
                tf.shape(array), array, scalar
            ),
            (tf.zeros((2, 0, 5), dtype=tf.float32), float32_scalar),
            tf.float32,
            np.zeros((2, 0, 5), dtype=np.float32),
        ),
        (gxtftests.PowConstantFloat64, (), tf.float64, np.float64(16.0)),
        (
            gxtftests.PowConstantArrayScalarFloat32,
            (),
            tf.float32,
            np.array([4.0, 9.0], dtype=np.float32),
        ),
    ):
      for result in self._evaluate_modes(operation, *arguments):
        self.assertEqual(result.dtype, expected_dtype)
        self.assertAllClose(result, expected_output)

  def test_gradients(self):
    for dtype, gx_function in _FLOAT_POW_FUNCTIONS:
      relative_tolerance, absolute_tolerance = _DTYPE_TOLERANCES[dtype]
      with self.subTest(dtype=dtype.name):
        bases = tf.constant(_GRADIENT_BASES, dtype=dtype)
        exponents = tf.constant(_GRADIENT_EXPONENTS, dtype=dtype)
        bases_float64 = tf.cast(bases, tf.float64).numpy()
        exponents_float64 = tf.cast(exponents, tf.float64).numpy()
        expected_base_gradient = exponents_float64 * np.power(
            bases_float64, exponents_float64 - 1.0
        )
        expected_exponent_gradient = np.power(
            bases_float64, exponents_float64
        ) * np.log(bases_float64)

        def compute_gradients(
            base_input, exponent_input, gx_function=gx_function
        ):
          with tf.GradientTape() as tape:
            tape.watch([base_input, exponent_input])
            outputs = gx_function(
                tf.shape(base_input), base_input, exponent_input
            )
          return tape.gradient(outputs, [base_input, exponent_input])

        for base_gradient, exponent_gradient in self._evaluate_modes(
            compute_gradients, bases, exponents
        ):
          self.assertEqual(base_gradient.dtype, dtype)
          self.assertEqual(exponent_gradient.dtype, dtype)
          self.assertAllClose(
              tf.cast(base_gradient, tf.float64),
              expected_base_gradient,
              rtol=relative_tolerance,
              atol=absolute_tolerance,
          )
          self.assertAllClose(
              tf.cast(exponent_gradient, tf.float64),
              expected_exponent_gradient,
              rtol=relative_tolerance,
              atol=absolute_tolerance,
          )

        zero_base = tf.constant(0.0, dtype=dtype)
        two_exponent = tf.constant(2.0, dtype=dtype)
        for base_gradient_at_zero, exponent_gradient_at_zero in (
            self._evaluate_modes(compute_gradients, zero_base, two_exponent)
        ):
          self.assertAllEqual(tf.cast(base_gradient_at_zero, tf.float64), 0.0)
          self.assertAllEqual(
              tf.cast(exponent_gradient_at_zero, tf.float64), 0.0
          )

  def test_pow_separate_shapes_dynamic_and_rank_mismatch(self):
    """Tests separate tf.shape args, broadcasts, and rank errors."""
    scalar_base = tf.constant(2.0, dtype=tf.float32)
    scalar_exponent = tf.constant(3.0, dtype=tf.float32)
    vector_base = tf.constant([2.0, 3.0, 4.0], dtype=tf.float32)
    vector_exponent = tf.constant([3.0, 2.0, 0.5], dtype=tf.float32)
    matrix_base = tf.constant([[1.0, 2.0], [3.0, 4.0]], dtype=tf.float32)
    matrix_exponent = tf.constant([[2.0, 3.0], [1.0, 0.5]], dtype=tf.float32)
    empty_tensor = tf.zeros((2, 0, 3), dtype=tf.float32)

    def call_two_shapes(base, exponent):
      return gxtftests.PowTwoShapesFloat32(
          tf.shape(base), tf.shape(exponent), base, exponent
      )

    def call_two_shapes_second(base, exponent):
      return gxtftests.PowTwoShapesSecondFloat32(
          tf.shape(base), tf.shape(exponent), base, exponent
      )

    def call_scalar_array(scalar, array):
      return gxtftests.PowScalarArrayFloat32(tf.shape(array), scalar, array)

    def call_same_shape(base, exponent):
      return gxtftests.PowFloat32(tf.shape(base), base, exponent)

    for operation, arguments in (
        (call_two_shapes, (scalar_base, scalar_exponent)),
        (call_two_shapes_second, (scalar_base, scalar_exponent)),
        (call_two_shapes, (vector_base, vector_exponent)),
        (call_two_shapes, (matrix_base, matrix_exponent)),
        (call_two_shapes, (empty_tensor, empty_tensor)),
        (call_two_shapes, (matrix_base, scalar_base)),
        (call_two_shapes_second, (scalar_base, matrix_base)),
    ):
      expected = np.power(arguments[0].numpy(), arguments[1].numpy())
      for result in self._evaluate_modes(operation, *arguments):
        self.assertEqual(result.dtype, tf.float32)
        self.assertEqual(result.shape, expected.shape)
        self.assertAllClose(result, expected)

    for operation, base_shape, exponent_shape, arguments in (
        (call_two_shapes, [None, 2], [None, 2], (matrix_base, matrix_exponent)),
        (call_two_shapes_second, (), [None, 2], (scalar_base, matrix_base)),
        (call_scalar_array, (), [None, 2], (scalar_base, matrix_base)),
        (
            call_same_shape,
            [None, None],
            [None, None],
            (matrix_base, matrix_exponent),
        ),
        (
            call_two_shapes,
            [None, None],
            [None, None],
            (matrix_base, matrix_exponent),
        ),
        (call_scalar_array, (), [None, None], (scalar_base, matrix_base)),
    ):
      signature = [
          tf.TensorSpec(shape=base_shape, dtype=tf.float32),
          tf.TensorSpec(shape=exponent_shape, dtype=tf.float32),
      ]
      expected = np.power(arguments[0].numpy(), arguments[1].numpy())
      for runner in (
          tf.function(operation, input_signature=signature),
          tf.function(operation, input_signature=signature, jit_compile=True),
      ):
        result = runner(*arguments)
        self.assertEqual(result.dtype, tf.float32)
        self.assertAllClose(result, expected)

    for runner in (call_two_shapes, tf.function(call_two_shapes)):
      with self.assertRaisesRegex(
          RuntimeError,
          "cannot use array of shape rank 1 as scalar or array of shape rank 2",
      ):
        runner(vector_base[:2], matrix_base)


if __name__ == "__main__":
  absltest.main()
