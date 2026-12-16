"""Test GX math.Pow with a TensorFlow backend.

Covers float32, float64, bfloat16, uint32, and uint64 across eager,
tf.function, and XLA execution, including NaN, +/-Inf, +/-0 sign bits, large
unsigned exponents, scalar/array broadcasting, dynamic shapes, compile-time
constants, and tf.GradientTape gradients.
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
_UNSIGNED_INT_POW_FUNCTIONS = (
    (np.uint32, tf.uint32, gxtftests.PowUint32),
    (np.uint64, tf.uint64, gxtftests.PowUint64),
)


def _expected_unsigned_pow(
    bases: np.ndarray, exponents: np.ndarray, np_dtype: type[np.unsignedinteger]
) -> np.ndarray:
  modulus = 1 << np.iinfo(np_dtype).bits
  broadcast_bases, broadcast_exponents = np.broadcast_arrays(bases, exponents)
  output = np.empty(broadcast_bases.shape, dtype=np_dtype)
  for index in np.ndindex(broadcast_bases.shape):
    base_value = int(broadcast_bases[index])
    exponent_value = int(broadcast_exponents[index])
    output[index] = np_dtype(pow(base_value, exponent_value, modulus))
  return output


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
    results = []
    for result in self._evaluate_modes(
        gx_function, base_tensor, exponent_tensor
    ):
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
        dynamic_bases = tf.constant([[2.0, 3.0], [4.0, 0.5]], dtype=dtype)
        dynamic_exponents = tf.constant([[3.0, 2.0], [0.5, -1.0]], dtype=dtype)
        dynamic_expected = np.power(
            tf.cast(dynamic_bases, tf.float64).numpy(),
            tf.cast(dynamic_exponents, tf.float64).numpy(),
        )
        for runner in (
            tf.function(gx_function, input_signature=input_signature),
            tf.function(
                gx_function, input_signature=input_signature, jit_compile=True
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
            gxtftests.PowArrayScalarFloat32,
            (float32_array, float32_scalar),
            tf.float32,
            [[4.0, 9.0], [16.0, 25.0]],
        ),
        (
            gxtftests.PowScalarArrayFloat32,
            (float32_scalar, float32_array),
            tf.float32,
            [[4.0, 8.0], [16.0, 32.0]],
        ),
        (
            gxtftests.PowArrayScalarFloat32,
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
                base_input, exponent_input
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

  def _check_unsigned_dynamic_pow(
      self,
      *,
      gx_function,
      np_dtype: type[np.unsignedinteger],
      tf_dtype: tf.DType,
      dynamic_bases: list[list[int]],
      dynamic_exponents: list[list[int]],
  ):
    input_signature = [
        tf.TensorSpec(shape=[None, 2], dtype=tf_dtype),
        tf.TensorSpec(shape=[None, 2], dtype=tf_dtype),
    ]

    for base_values, exponent_values in (
        (dynamic_bases, dynamic_exponents),
        (np.zeros((0, 2), dtype=np_dtype), np.zeros((0, 2), dtype=np_dtype)),
    ):
      dynamic_base_array = tf.constant(base_values, dtype=tf_dtype)
      dynamic_exponent_array = tf.constant(exponent_values, dtype=tf_dtype)
      dynamic_expected = _expected_unsigned_pow(
          dynamic_base_array.numpy(), dynamic_exponent_array.numpy(), np_dtype
      )
      for runner in (
          tf.function(gx_function, input_signature=input_signature),
          tf.function(
              gx_function, input_signature=input_signature, jit_compile=True
          ),
      ):
        result = runner(dynamic_base_array, dynamic_exponent_array)
        self.assertEqual(result.dtype, tf_dtype)
        self.assertEqual(result.shape, dynamic_expected.shape)
        self.assertAllEqual(result, dynamic_expected)

  def test_pow_unsigned_integers(self):
    for np_dtype, tf_dtype, gx_function in _UNSIGNED_INT_POW_FUNCTIONS:
      with self.subTest(dtype=tf_dtype.name):
        info = np.iinfo(np_dtype)
        high_bit = 1 << (info.bits - 1)
        bases = np.array(
            [0, 0, 7, 1, 2, 3, 2, 2, 3, 3, 5, 4, 6, 3, info.max],
            dtype=np_dtype,
        )
        exponents = np.array(
            [
                0,
                5,
                0,
                info.max,
                3,
                5,
                info.bits,
                64,
                64,
                high_bit,
                high_bit + 1,
                high_bit,
                65,
                info.max,
                info.max,
            ],
            dtype=np_dtype,
        )
        inputs = (
            (
                tf.constant(bases, dtype=tf_dtype),
                tf.constant(exponents, dtype=tf_dtype),
            ),
            (
                tf.constant(bases[:4].reshape(1, 2, 2), dtype=tf_dtype),
                tf.constant(exponents[:4].reshape(1, 2, 2), dtype=tf_dtype),
            ),
            (
                tf.constant(bases[0], dtype=tf_dtype),
                tf.constant(exponents[0], dtype=tf_dtype),
            ),
            (
                tf.zeros((2, 0, 5), dtype=tf_dtype),
                tf.zeros((2, 0, 5), dtype=tf_dtype),
            ),
        )
        for base_tensor, exponent_tensor in inputs:
          expected = _expected_unsigned_pow(
              base_tensor.numpy(), exponent_tensor.numpy(), np_dtype
          )
          for result in self._run_modes(
              gx_function, base_tensor, exponent_tensor
          ):
            self.assertAllEqual(result, expected)

        self._check_unsigned_dynamic_pow(
            gx_function=gx_function,
            np_dtype=np_dtype,
            tf_dtype=tf_dtype,
            dynamic_bases=[[2, 3], [4, 5]],
            dynamic_exponents=[[3, 64], [high_bit, high_bit + 1]],
        )

  def test_pow_unsigned_scalar_broadcast_and_constants(self):
    uint64_array = tf.constant([[0, 1], [3, 6]], dtype=tf.uint64)
    uint64_large_exponent = tf.constant(64, dtype=tf.uint64)
    for operation, arguments, expected_output in (
        (
            gxtftests.PowArrayScalarUint64,
            (uint64_array, uint64_large_exponent),
            np.array([[0, 1], [pow(3, 64, 1 << 64), 0]], dtype=np.uint64),
        ),
        (
            gxtftests.PowScalarArrayUint64,
            (
                tf.constant(3, dtype=tf.uint64),
                tf.constant([0, 1, 64, (1 << 63) + 1], dtype=tf.uint64),
            ),
            np.array(
                [1, 3, pow(3, 64, 1 << 64), pow(3, (1 << 63) + 1, 1 << 64)],
                dtype=np.uint64,
            ),
        ),
        (
            gxtftests.PowArrayScalarUint64,
            (tf.zeros((2, 0, 5), dtype=tf.uint64), uint64_large_exponent),
            np.zeros((2, 0, 5), dtype=np.uint64),
        ),
        (
            gxtftests.PowConstantUint64,
            (),
            np.uint64(pow(3, 64, 1 << 64)),
        ),
    ):
      for result in self._evaluate_modes(operation, *arguments):
        self.assertEqual(result.dtype, tf.uint64)
        self.assertAllEqual(result, expected_output)

    for gx_function, array_values, scalar_value, scalar_on_left in (
        (gxtftests.PowArrayScalarUint64, [[0, 1], [3, 6]], 64, False),
        (
            gxtftests.PowScalarArrayUint64,
            [[0, 1], [64, (1 << 63) + 1]],
            3,
            True,
        ),
    ):
      array_spec = tf.TensorSpec(shape=[None, 2], dtype=tf.uint64)
      scalar_spec = tf.TensorSpec(shape=[], dtype=tf.uint64)
      input_signature = (
          [scalar_spec, array_spec]
          if scalar_on_left
          else [array_spec, scalar_spec]
      )
      dynamic_array = tf.constant(array_values, dtype=tf.uint64)
      dynamic_scalar = tf.constant(scalar_value, dtype=tf.uint64)
      arguments = (
          (dynamic_scalar, dynamic_array)
          if scalar_on_left
          else (dynamic_array, dynamic_scalar)
      )
      expected = _expected_unsigned_pow(
          arguments[0].numpy(), arguments[1].numpy(), np.uint64
      )
      for runner in (
          tf.function(gx_function, input_signature=input_signature),
          tf.function(
              gx_function, input_signature=input_signature, jit_compile=True
          ),
      ):
        result = runner(*arguments)
        self.assertEqual(result.dtype, tf.uint64)
        self.assertEqual(result.shape, expected.shape)
        self.assertAllEqual(result, expected)


if __name__ == "__main__":
  absltest.main()
