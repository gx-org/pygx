"""Test GX math.Ceil, math.Floor, and math.Round with a TensorFlow backend.

Covers float32, float64, and bfloat16 across eager, tf.function, and XLA
execution, including half-to-even rounding ties and NaN, +/-Inf, and +/-0.
"""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests

_FLOAT_DTYPES = (tf.float32, tf.float64, tf.bfloat16)
_SAMPLE_VALUES = [
    -3.5,
    -2.5,
    -1.5,
    -0.5,
    0.0,
    0.25,
    0.5,
    0.6,
    1.5,
    1.75,
    2.5,
    3.5,
    4.0,
]
_SPECIAL_VALUES = [float("nan"), float("inf"), float("-inf"), 0.0, -0.0]

_ROUNDING_OPS = (
    (
        "ceil",
        (
            gxtftests.CeilFloat32,
            gxtftests.CeilFloat64,
            gxtftests.CeilBFloat16,
        ),
        np.ceil,
    ),
    (
        "floor",
        (
            gxtftests.FloorFloat32,
            gxtftests.FloorFloat64,
            gxtftests.FloorBFloat16,
        ),
        np.floor,
    ),
    (
        "round",
        (
            gxtftests.RoundFloat32,
            gxtftests.RoundFloat64,
            gxtftests.RoundBFloat16,
        ),
        np.rint,
    ),
)


class TfRoundingTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _run_modes(self, gx_func, tensor: tf.Tensor) -> list[tf.Tensor]:
    call_gx = lambda inputs: gx_func(tf.shape(inputs), inputs)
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

  def _assert_matches_reference(self, actual: tf.Tensor, expected: np.ndarray):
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

  def test_rounding_ops(self):
    for op_name, gx_funcs, numpy_ref in _ROUNDING_OPS:
      for dtype, gx_func in zip(_FLOAT_DTYPES, gx_funcs):
        with self.subTest(op=op_name, dtype=dtype.name):
          values = tf.constant(_SAMPLE_VALUES, dtype=dtype)
          inputs_to_check = (
              values,
              tf.reshape(values[:4], (1, 2, 2)),
              tf.constant(_SAMPLE_VALUES[0], dtype=dtype),
              tf.zeros((2, 0, 5), dtype=dtype),
              tf.constant(_SPECIAL_VALUES, dtype=dtype),
          )
          for tensor in inputs_to_check:
            expected = numpy_ref(tf.cast(tensor, tf.float64).numpy())
            for result in self._run_modes(gx_func, tensor):
              self._assert_matches_reference(result, expected)


if __name__ == "__main__":
  absltest.main()
