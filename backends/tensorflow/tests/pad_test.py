"""Test GX shape.Pad with a TensorFlow backend.

Covers edge, interior, negative, crop-all, partial, empty, scalar, high-rank,
and dynamic-axis padding across all numeric dtypes, execution modes (eager,
tf.function, jit_compile=True), and tf.GradientTape.
"""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfPadTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _eval_modes(self, func, *args):
    return [
        func(*args),
        tf.function(func)(*args),
        tf.function(func, jit_compile=True)(*args),
    ]

  def _check_all(self, func, x_tf, fill_tf, expected):
    for result in self._eval_modes(func, x_tf, fill_tf):
      self.assertEqual(result.dtype, x_tf.dtype)
      self.assertEqual(result.shape, expected.shape)
      self.assertAllEqual(result, expected)

  def test_edge_padding_floats(self):
    x_np = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    expected_np = np.array([0.0, 1.0, 2.0, 3.0, 0.0, 0.0], dtype=np.float32)
    for tf_dtype, gx_func in [
        (tf.float32, gxtftests.Pad1DEdgeFloat32),
        (tf.float64, gxtftests.Pad1DEdgeFloat64),
        (tf.bfloat16, gxtftests.Pad1DEdgeBFloat16),
    ]:
      with self.subTest(dtype=tf_dtype):
        self._check_all(
            gx_func,
            tf.cast(tf.constant(x_np), tf_dtype),
            tf.cast(tf.constant(0.0), tf_dtype),
            tf.cast(tf.constant(expected_np), tf_dtype),
        )

    x_2d = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    expected_2d = np.array(
        [
            [-1.0, -1.0, -1.0, -1.0],
            [-1.0, -1.0, 1.0, 2.0],
            [-1.0, -1.0, 3.0, 4.0],
            [-1.0, -1.0, -1.0, -1.0],
        ],
        dtype=np.float32,
    )
    self._check_all(
        gxtftests.Pad2DEdgeFloat32,
        tf.constant(x_2d),
        tf.constant(-1.0, dtype=tf.float32),
        expected_2d,
    )

  def test_interior_padding_ints_and_2d(self):
    for np_dtype, gx_func in [
        (np.int32, gxtftests.Pad1DInteriorInt32),
        (np.int64, gxtftests.Pad1DInteriorInt64),
        (np.uint32, gxtftests.Pad1DInteriorUint32),
        (np.uint64, gxtftests.Pad1DInteriorUint64),
    ]:
      with self.subTest(dtype=np_dtype):
        self._check_all(
            gx_func,
            tf.constant(np.array([1, 2, 3], dtype=np_dtype)),
            tf.constant(np_dtype(9)),
            np.array([1, 9, 2, 9, 3], dtype=np_dtype),
        )

    x_2d = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    expected_2d = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [3.0, 0.0, 0.0, 4.0, 0.0],
        ],
        dtype=np.float32,
    )
    self._check_all(
        gxtftests.Pad2DInteriorFloat32,
        tf.constant(x_2d),
        tf.constant(0.0, dtype=tf.float32),
        expected_2d,
    )

  def test_negative_interior_and_crop_all(self):
    self._check_all(
        gxtftests.Pad1DNegativeAndInteriorFloat32,
        tf.constant([10.0, 20.0, 30.0], dtype=tf.float32),
        tf.constant(-1.0, dtype=tf.float32),
        np.array([-1.0, 20.0, -1.0], dtype=np.float32),
    )
    self._check_all(
        gxtftests.Pad1DNegativeFloat32,
        tf.constant([10.0, 20.0, 30.0, 40.0, 50.0], dtype=tf.float32),
        tf.constant(0.0, dtype=tf.float32),
        np.array([20.0, 30.0, 40.0], dtype=np.float32),
    )
    self._check_all(
        gxtftests.Pad2DInteriorAndNegativeInt32,
        tf.constant([[1, 2, 3], [4, 5, 6]], dtype=tf.int32),
        tf.constant(9, dtype=tf.int32),
        np.array([[9, 9, 9, 9, 9], [9, 2, 9, 3, 9], [9, 9, 9, 9, 9]], np.int32),
    )
    self._check_all(
        gxtftests.Pad1DCropAllFromStartFloat32,
        tf.constant([1.0, 2.0, 3.0], dtype=tf.float32),
        tf.constant(7.0, dtype=tf.float32),
        np.array([7.0, 7.0], dtype=np.float32),
    )
    self._check_all(
        gxtftests.Pad1DCropAllFromEndFloat32,
        tf.constant([1.0, 2.0, 3.0], dtype=tf.float32),
        tf.constant(7.0, dtype=tf.float32),
        np.array([7.0, 7.0], dtype=np.float32),
    )
    self._check_all(
        gxtftests.Pad1DCropAllWithInteriorFloat32,
        tf.constant([1.0, 2.0, 3.0], dtype=tf.float32),
        tf.constant(5.0, dtype=tf.float32),
        np.full((6,), 5.0, dtype=np.float32),
    )
    self._check_all(
        gxtftests.Pad2DNegativeStartAndEndFloat32,
        tf.constant(
            [
                [1.0, 2.0, 3.0, 4.0],
                [5.0, 6.0, 7.0, 8.0],
                [9.0, 10.0, 11.0, 12.0],
            ],
            dtype=tf.float32,
        ),
        tf.constant(0.0, dtype=tf.float32),
        np.array(
            [[0.0, 5.0, 6.0], [0.0, 9.0, 10.0], [0.0, 0.0, 0.0]],
            np.float32,
        ),
    )

  def test_edge_cases_scalar_partial_empty_and_high_rank(self):
    self._check_all(
        gxtftests.PadSizeOneWithInteriorFloat32,
        tf.constant([5.0], dtype=tf.float32),
        tf.constant(0.0, dtype=tf.float32),
        np.array([0.0, 5.0, 0.0], dtype=np.float32),
    )
    self._check_all(
        gxtftests.Pad2DPartialConfigInt32,
        tf.constant([[1, 2], [3, 4], [5, 6]], dtype=tf.int32),
        tf.constant(0, dtype=tf.int32),
        np.array([[0, 0], [3, 4], [0, 0]], dtype=np.int32),
    )
    self._check_all(
        gxtftests.Pad2DEmptyConfigInt64,
        tf.constant([[1, 2], [3, 4]], dtype=tf.int64),
        tf.constant(0, dtype=tf.int64),
        np.array([[1, 2], [3, 4]], dtype=np.int64),
    )
    self._check_all(
        gxtftests.PadScalarFloat32,
        tf.constant(42.0, dtype=tf.float32),
        tf.constant(0.0, dtype=tf.float32),
        np.float32(42.0),
    )
    self._check_all(
        gxtftests.PadEmptyInputFloat32,
        tf.zeros((0,), dtype=tf.float32),
        tf.constant(3.0, dtype=tf.float32),
        np.array([3.0, 3.0, 3.0], dtype=np.float32),
    )
    self._check_all(
        gxtftests.PadEmptyOutputFloat32,
        tf.constant([1.0, 2.0, 3.0], dtype=tf.float32),
        tf.constant(9.0, dtype=tf.float32),
        np.zeros((0,), dtype=np.float32),
    )

    x_7d = np.array([[[[[[[10.0, 20.0]]]]]]], dtype=np.float32)
    expected_7d = np.full((2, 2, 2, 2, 2, 2, 4), -2.0, dtype=np.float32)
    expected_7d[1, 0, 1, 0, 1, 0, 1] = 10.0
    expected_7d[1, 0, 1, 0, 1, 0, 3] = 20.0
    self._check_all(
        gxtftests.Pad7DAllAxesFloat32,
        tf.constant(x_7d),
        tf.constant(-2.0, dtype=tf.float32),
        expected_7d,
    )

  def test_dynamic_untouched_axes(self):
    cases = [
        (
            "pad_axis1",
            gxtftests.PadDynamicBatchAxis1Float32,
            0,
            [None, 4],
            tf.float32,
            [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]],
            -1.0,
            [
                [-1.0, 1.0, 2.0, 3.0, 4.0, -1.0],
                [-1.0, 5.0, 6.0, 7.0, 8.0, -1.0],
            ],
        ),
        (
            "interior_crop",
            gxtftests.PadDynamicBatchInteriorCropFloat32,
            0,
            [None, 3],
            tf.float32,
            [[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]],
            -1.0,
            [[-1.0, 20.0, -1.0], [-1.0, 50.0, -1.0]],
        ),
        (
            "crop_all",
            gxtftests.PadDynamicBatchCropAllFloat32,
            0,
            [None, 3],
            tf.float32,
            [[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]],
            7.0,
            [[7.0, 7.0], [7.0, 7.0]],
        ),
        (
            "omitted_trailing",
            gxtftests.PadDynamicOmittedTrailingInt32,
            1,
            [2, None],
            tf.int32,
            [[1, 2, 3], [4, 5, 6]],
            5,
            [[5, 5, 5], [1, 2, 3], [4, 5, 6], [5, 5, 5]],
        ),
    ]
    for name, gx_func, dyn_axis, spec, dtype, raw_x, raw_fill, want in cases:
      with self.subTest(case=name):
        signature = [
            tf.TensorSpec(shape=spec, dtype=dtype),
            tf.TensorSpec(shape=[], dtype=dtype),
        ]

        def call_gx(operand, fill_value, axis=dyn_axis, fn=gx_func):
          axis_len = operand.shape.as_list()[axis]
          return fn(-1 if axis_len is None else axis_len, operand, fill_value)

        operand = tf.constant(raw_x, dtype=dtype)
        fill_value = tf.constant(raw_fill, dtype=dtype)
        expected = np.array(want, dtype=dtype.as_numpy_dtype)
        for traced in (
            tf.function(call_gx, input_signature=signature),
            tf.function(call_gx, input_signature=signature, jit_compile=True),
        ):
          self.assertAllEqual(traced(operand, fill_value), expected)

  def test_gradient(self):
    edge_weights = tf.constant([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], tf.float32)

    def edge_gradient(operand):
      with tf.GradientTape() as tape:
        tape.watch(operand)
        output = gxtftests.Pad1DEdgeFloat32(
            operand, tf.constant(0.0, dtype=tf.float32)
        )
        loss = tf.reduce_sum(output * edge_weights)
      return tape.gradient(loss, operand)

    operand = tf.constant([10.0, 20.0, 30.0], dtype=tf.float32)
    for gradient in self._eval_modes(edge_gradient, operand):
      self.assertAllClose(gradient, [2.0, 3.0, 4.0])

    crop_weights = tf.constant([10.0, 20.0, 30.0], dtype=tf.float32)

    def negative_interior_gradient(values):
      with tf.GradientTape() as tape:
        tape.watch(values)
        output = gxtftests.Pad1DNegativeAndInteriorFloat32(
            values, tf.constant(-1.0, dtype=tf.float32)
        )
        loss = tf.reduce_sum(output * crop_weights)
      return tape.gradient(loss, values)

    for gradient in self._eval_modes(negative_interior_gradient, operand):
      self.assertAllClose(gradient, [0.0, 20.0, 0.0])


if __name__ == "__main__":
  absltest.main()
