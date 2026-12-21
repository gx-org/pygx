"""Test GX shape.Gather with a TensorFlow backend.

Ported from GatherNdTest (testSimpleDtype,
testParamsRankLargerThanIndexSlices, testHigherRankParams) in
tensorflow/python/kernel_tests/array_ops/gather_nd_op_test.py.
"""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from pygx.backends.tensorflow import gxtf
from pygx.backends.tensorflow.tests import gxtftests


class TfGatherTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _eval(self, gx_func, params, indices):
    res = gx_func(params, indices)
    self.assertAllEqual(res, tf.function(gx_func)(params, indices))
    self.assertAllEqual(
        res, tf.function(gx_func, jit_compile=True)(params, indices)
    )
    return res

  def test_simple(self):
    params = tf.constant(np.array([8, 1, 2, 3, 7, 5], dtype=np.float32))
    indices = tf.constant([[4], [4], [0]], dtype=tf.int64)

    gather_nd_t = self._eval(gxtftests.GatherSimple, params, indices)

    self.assertAllEqual(np.array([7, 7, 8], dtype=np.float32), gather_nd_t)
    self.assertEqual([3], gather_nd_t.get_shape())

  def test_params_rank_larger_than_index_slices(self):
    params = np.array(
        [[-8, -1, -2, -3, -7, -5], [8, 1, 2, 3, 7, 5]], dtype=np.float32
    ).T
    indices = tf.constant([[4], [4], [0]], dtype=tf.int64)

    gather_nd_t = self._eval(
        gxtftests.GatherSlices, tf.constant(params), indices
    )

    self.assertEqual([3, 2], gather_nd_t.get_shape())
    self.assertAllEqual(np.array([[-7, 7], [-7, 7], [-8, 8]]), gather_nd_t)

  def test_higher_rank_params(self):
    shape = (10, 20, 5, 1, 17)
    params = np.random.rand(*shape).astype(np.float32)
    indices = np.vstack(
        [np.random.randint(0, s, size=2000) for s in shape]
    ).T.astype(np.int64)

    gather_nd_t = self._eval(
        gxtftests.GatherHigherRank, tf.constant(params), tf.constant(indices)
    )

    expected = params[tuple(indices.T)]
    self.assertAllEqual(expected, gather_nd_t)
    self.assertEqual([2000], gather_nd_t.get_shape())

  def test_out_of_range_simple(self):
    params = tf.constant(np.array([8, 1, 2, 3, 7, 5], dtype=np.float32))
    indices = tf.constant([[-10], [2], [99]], dtype=tf.int64)

    gathered = self._eval(gxtftests.GatherSimple, params, indices)

    self.assertAllEqual(np.array([8, 2, 5], dtype=np.float32), gathered)

  def test_out_of_range_slices(self):
    params = tf.constant(
        np.array(
            [[-8, -1, -2, -3, -7, -5], [8, 1, 2, 3, 7, 5]], dtype=np.float32
        ).T
    )
    indices = tf.constant([[-1], [6], [100]], dtype=tf.int64)

    gathered = self._eval(gxtftests.GatherSlices, params, indices)

    self.assertAllEqual(np.array([[-8, 8], [-5, 5], [-5, 5]]), gathered)

  def test_out_of_range_1d_index(self):
    params = tf.constant(np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32))

    for raw_index, expected in [(-5, [1, 2]), (1, [3, 4]), (10, [5, 6])]:
      indices = tf.constant([raw_index], dtype=tf.int64)
      gathered = self._eval(gxtftests.Gather1DIndex, params, indices)
      self.assertAllEqual(np.array(expected, dtype=np.float32), gathered)

  def test_out_of_range_multi_axis(self):
    params = tf.constant(np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32))
    indices = tf.constant(
        [[-1, 5], [10, -2], [1, 1], [-100, -100]], dtype=tf.int64
    )

    gathered = self._eval(gxtftests.Gather2DMultiAxis, params, indices)

    self.assertAllEqual(np.array([2, 5, 4, 1], dtype=np.float32), gathered)

  def test_out_of_range_gradient(self):
    params = tf.constant(np.array([8, 1, 2, 3, 7, 5], dtype=np.float32))
    indices = tf.constant([[-5], [-1], [100]], dtype=tf.int64)
    expected_gradient = np.array([2, 0, 0, 0, 0, 1], dtype=np.float32)

    for evaluate in (
        gxtftests.GatherSimple,
        tf.function(gxtftests.GatherSimple),
        tf.function(gxtftests.GatherSimple, jit_compile=True),
    ):
      with tf.GradientTape() as tape:
        tape.watch(params)
        gathered = evaluate(params, indices)
      self.assertAllEqual(np.array([8, 8, 5], dtype=np.float32), gathered)
      gradient = tf.convert_to_tensor(tape.gradient(gathered, params))
      self.assertAllEqual(expected_gradient, gradient)

  def test_dynamic_and_empty_trailing_dimensions(self):
    def gather_dynamic(params, indices):
      rows, columns = params.shape.as_list()
      return gxtftests.GatherGeneric2D(rows, columns, params, indices)

    signature = [
        tf.TensorSpec(shape=[None, None], dtype=tf.float32),
        tf.TensorSpec(shape=[1, 1], dtype=tf.int64),
    ]
    for compiled in (
        tf.function(gather_dynamic, input_signature=signature),
        tf.function(
            gather_dynamic, input_signature=signature, jit_compile=True
        ),
    ):
      matrix_a = tf.constant(
          [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=tf.float32
      )
      matrix_b = tf.constant(
          [[10.0, 20.0, 30.0, 40.0], [50.0, 60.0, 70.0, 80.0]],
          dtype=tf.float32,
      )
      self.assertAllEqual(
          np.array([[5.0, 6.0]], dtype=np.float32),
          compiled(matrix_a, tf.constant([[99]], dtype=tf.int64)),
      )
      self.assertAllEqual(
          np.array([[10.0, 20.0, 30.0, 40.0]], dtype=np.float32),
          compiled(matrix_b, tf.constant([[-2]], dtype=tf.int64)),
      )

    empty_gathered = self._eval(
        lambda params, indices: gxtftests.GatherGeneric2D(
            params.shape[0], params.shape[1], params, indices
        ),
        tf.zeros((3, 0), dtype=tf.float32),
        tf.constant([[5]], dtype=tf.int64),
    )
    self.assertEqual(empty_gathered.shape, (1, 0))

  def test_rank0_output_gradient(self):
    params = tf.constant([8.0, 1.0, 2.0, 3.0, 7.0, 5.0], dtype=tf.float32)
    for raw_index, expected_value, expected_gradient in [
        (-5, 8.0, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        (2, 2.0, [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        (100, 5.0, [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
    ]:
      indices = tf.constant([raw_index], dtype=tf.int64)
      for evaluate in (
          gxtftests.Gather1DScalar,
          tf.function(gxtftests.Gather1DScalar),
          tf.function(gxtftests.Gather1DScalar, jit_compile=True),
      ):
        with tf.GradientTape() as tape:
          tape.watch(params)
          gathered = evaluate(params, indices)
        self.assertEqual(gathered.shape, ())
        self.assertAllEqual(np.float32(expected_value), gathered)
        gradient = tf.convert_to_tensor(tape.gradient(gathered, params))
        self.assertAllEqual(
            np.array(expected_gradient, dtype=np.float32), gradient
        )

  def test_gather_slices_general_index_vector_axis(self):
    operand_3x3 = tf.constant(
        [[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=tf.float32
    )
    self.assertAllEqual(
        np.array([[7, 8, 9], [1, 2, 3]], dtype=np.float32),
        self._eval(
            gxtftests.GatherSlicesImplicitIndexVectorAxis,
            operand_3x3,
            tf.constant([2, 0], dtype=tf.int32),
        ),
    )

    operand_1d = tf.constant([10, 20, 30, 40], dtype=tf.float32)
    scalar_index = tf.constant(1, dtype=tf.int32)
    for evaluate in (
        gxtftests.GatherSlicesScalarIndices,
        tf.function(gxtftests.GatherSlicesScalarIndices),
        tf.function(gxtftests.GatherSlicesScalarIndices, jit_compile=True),
    ):
      row_result, scalar_result = evaluate(
          operand_3x3, operand_1d, scalar_index
      )
      self.assertAllEqual(np.array([4, 5, 6], dtype=np.float32), row_result)
      self.assertAllEqual(np.float32(20), scalar_result)

    matrix_operand = tf.constant(
        [[0, 1, 2, 3], [10, 11, 12, 13], [20, 21, 22, 23]], dtype=tf.int32
    )
    middle_indices = tf.constant(
        [[[0, 2], [1, 3]], [[1, 0], [2, 0]]], dtype=tf.int32
    )
    self.assertAllEqual(
        np.array([[1, 23], [12, 0]], dtype=np.int32),
        self._eval(
            gxtftests.GatherSlicesMiddleIndexVectorAxis,
            matrix_operand,
            middle_indices,
        ),
    )

  def test_gather_slices_offset_axes(self):
    operand_4x3 = tf.constant(
        [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]], dtype=tf.float32
    )
    self.assertAllEqual(
        np.array([[10, 4], [11, 5], [12, 6]], dtype=np.float32),
        self._eval(
            gxtftests.GatherSlicesIndexVectorAxisZeroAndLeadingOffset,
            operand_4x3,
            tf.constant([[3, 1]], dtype=tf.int32),
        ),
    )

  def test_gather_slices_uncollapsed_prefix(self):
    unit_operand = tf.constant([[1, 2], [3, 4], [5, 6]], dtype=tf.float32)
    self.assertAllEqual(
        np.array([[[5, 6], [1, 2]]], dtype=np.float32),
        self._eval(
            gxtftests.GatherSlicesUncollapsedUnitPrefix,
            unit_operand,
            tf.constant([[2], [0]], dtype=tf.int32),
        ),
    )

    two_unit_operand = tf.constant([[1, 2, 3], [4, 5, 6]], dtype=tf.float32)
    self.assertAllEqual(
        np.array([[[3]], [[4]]], dtype=np.float32),
        self._eval(
            gxtftests.GatherSlicesTwoUncollapsedUnitPrefixes,
            two_unit_operand,
            tf.constant([[0, 2], [1, 0]], dtype=tf.int32),
        ),
    )

  def test_gather_slices_non_prefix_start_index_map(self):
    self.assertAllEqual(
        np.array([12, 21], dtype=np.int32),
        self._eval(
            gxtftests.GatherSlicesReversedStartIndexMap,
            tf.constant([[10, 11, 12], [20, 21, 22]], dtype=tf.int32),
            tf.constant([[2, 0], [1, 1]], dtype=tf.int32),
        ),
    )

    operand = tf.constant(np.arange(48, dtype=np.float32).reshape(4, 3, 2, 2))
    indices = tf.constant(
        [
            [[0, 1], [0, 1], [0, 1]],
            [[0, 0], [0, 0], [1, 1]],
            [[0, 0], [1, 1], [0, 0]],
        ],
        dtype=tf.int32,
    )
    expected = np.array(
        [
            [[[0], [15]], [[4], [19]], [[8], [23]]],
            [[[1], [1]], [[5], [5]], [[9], [9]]],
            [[[2], [2]], [[6], [6]], [[10], [10]]],
        ],
        dtype=np.float32,
    )
    expected_gradient = np.zeros((4, 3, 2, 2), dtype=np.float32)
    expected_gradient[0, :, 0, 0] = 1
    expected_gradient[1, :, 1, 1] = 1
    expected_gradient[0, :, 0, 1] = 2
    expected_gradient[0, :, 1, 0] = 2
    for evaluate in (
        gxtftests.GatherSlicesComplex4D,
        tf.function(gxtftests.GatherSlicesComplex4D),
        tf.function(gxtftests.GatherSlicesComplex4D, jit_compile=True),
    ):
      with tf.GradientTape() as tape:
        tape.watch(operand)
        gathered = evaluate(operand, indices)
      self.assertAllEqual(expected, gathered)
      gradient = tf.convert_to_tensor(tape.gradient(gathered, operand))
      self.assertAllEqual(expected_gradient, gradient)

  def test_gather_slices_unindexed_slicing(self):
    operand = tf.constant(np.arange(15, dtype=np.float32).reshape(3, 5))
    indices = tf.constant([[2], [0]], dtype=tf.int32)
    self.assertAllEqual(
        np.array([10, 0], dtype=np.float32),
        self._eval(
            gxtftests.GatherSlicesCollapsedUnindexedAxis, operand, indices
        ),
    )
    self.assertAllEqual(
        np.array([[10, 11], [0, 1]], dtype=np.float32),
        self._eval(
            gxtftests.GatherSlicesSlicedUnindexedAxis, operand, indices
        ),
    )
    self.assertEqual(
        self._eval(
            gxtftests.GatherSlicesEmptyUnindexedAxis, operand, indices
        ).shape,
        (2, 0),
    )
    self.assertAllEqual(
        np.array([[10], [0]], dtype=np.float32),
        self._eval(
            gxtftests.GatherSlicesUncollapsedUnitUnindexedAxis, operand, indices
        ),
    )

  def test_gather_slices_multi_axis_empty_trailing_and_scalar_gradient(self):
    empty_trailing_result = self._eval(
        gxtftests.GatherSlicesEmptyTrailingMultiAxis,
        tf.zeros((3, 4, 0), dtype=tf.float32),
        tf.constant([[0, 1], [2, 3]], dtype=tf.int32),
    )
    self.assertEqual(empty_trailing_result.shape, (2, 0))

    scalar_operand = tf.constant(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=tf.float32
    )
    scalar_indices = tf.constant([99, -1], dtype=tf.int32)
    expected_gradient = np.array(
        [[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]], dtype=np.float32
    )
    for evaluate in (
        gxtftests.GatherSlices2DScalar,
        tf.function(gxtftests.GatherSlices2DScalar),
        tf.function(gxtftests.GatherSlices2DScalar, jit_compile=True),
    ):
      with tf.GradientTape() as tape:
        tape.watch(scalar_operand)
        scalar_output = evaluate(scalar_operand, scalar_indices)
      self.assertEqual(scalar_output.shape, ())
      self.assertAllEqual(np.float32(5.0), scalar_output)
      gradient = tf.convert_to_tensor(
          tape.gradient(scalar_output, scalar_operand)
      )
      self.assertAllEqual(expected_gradient, gradient)


if __name__ == "__main__":
  absltest.main()
