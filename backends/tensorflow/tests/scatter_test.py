# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Test GX shape.Scatter{Sum,Max,Min} with a TensorFlow backend."""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfScatterTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _eval_modes(self, fn, *args):
    return [
        fn(*args),
        tf.function(fn)(*args),
        tf.function(fn, jit_compile=True)(*args),
    ]

  def test_scatter_sum_overlapping_unique_and_empty(self):
    operand = tf.constant([1.0, 2.0, 3.0, 4.0, 5.0], dtype=tf.float32)
    indices = tf.constant([[3], [1], [1]], dtype=tf.int32)
    updates = tf.constant([10.0, 20.0, 30.0], dtype=tf.float32)
    for res in self._eval_modes(
        gxtftests.ScatterSum1DFloat32, operand, indices, updates
    ):
      self.assertEqual(res.dtype, tf.float32)
      self.assertAllEqual(res, [1.0, 52.0, 3.0, 14.0, 5.0])

    # Empty batch updates return operand unchanged.
    empty_idx = tf.constant(np.empty((0, 1), dtype=np.int32), dtype=tf.int32)
    empty_upd = tf.constant(np.empty((0,), dtype=np.float32), dtype=tf.float32)
    for res in self._eval_modes(
        gxtftests.ScatterSum1DFloat32, operand, empty_idx, empty_upd
    ):
      self.assertAllEqual(res, [1.0, 2.0, 3.0, 4.0, 5.0])

    operand2d = tf.constant([[1, 2], [3, 4], [5, 6]], dtype=tf.int32)
    indices2d = tf.constant([[0], [2]], dtype=tf.int64)
    updates2d = tf.constant([[10, 20], [30, 40]], dtype=tf.int32)
    for res in self._eval_modes(
        gxtftests.ScatterSum2DInt32, operand2d, indices2d, updates2d
    ):
      self.assertAllEqual(res, [[11, 22], [3, 4], [35, 46]])

  def test_scatter_max_and_min(self):
    op_max = tf.constant(
        [[1.0, 10.0, 3.0], [4.0, 5.0, 6.0], [-2.0, -1.0, 0.0]],
        dtype=tf.float32,
    )
    idx_max = tf.constant([[0], [2], [0]], dtype=tf.int32)
    upd_max = tf.constant(
        [[5.0, 2.0, 8.0], [-5.0, 3.0, -1.0], [2.0, 12.0, 1.0]],
        dtype=tf.float32,
    )
    for res in self._eval_modes(
        gxtftests.ScatterMax2DFloat32, op_max, idx_max, upd_max
    ):
      self.assertAllEqual(
          res, [[5.0, 12.0, 8.0], [4.0, 5.0, 6.0], [-2.0, 3.0, 0.0]]
      )

    op_bf16 = tf.constant([1.0, 5.0, 2.0], dtype=tf.bfloat16)
    idx_u32 = tf.constant([[0], [2]], dtype=tf.uint32)
    upd_bf16 = tf.constant([4.0, 1.0], dtype=tf.bfloat16)
    for res in self._eval_modes(
        gxtftests.ScatterMaxBFloat16Uint32Idx, op_bf16, idx_u32, upd_bf16
    ):
      self.assertEqual(res.dtype, tf.bfloat16)
      self.assertAllEqual(res, tf.constant([4.0, 5.0, 2.0], dtype=tf.bfloat16))

    op_min = tf.constant(
        [[10.0, -5.0], [3.0, 4.0], [1.0, 2.0]], dtype=tf.float64
    )
    idx_min = tf.constant([[1], [0], [1]], dtype=tf.int32)
    upd_min = tf.constant(
        [[5.0, 2.0], [2.0, -10.0], [-3.0, 10.0]], dtype=tf.float64
    )
    for res in self._eval_modes(
        gxtftests.ScatterMin2DFloat64, op_min, idx_min, upd_min
    ):
      self.assertAllEqual(res, [[2.0, -10.0], [-3.0, 2.0], [1.0, 2.0]])

    # Implicit trailing index vector axis (indexVectorAxis == indices.rank).
    op_1d = tf.constant([10, 20, 30, 40], dtype=tf.int64)
    idx_1d = tf.constant([2, 0], dtype=tf.int64)
    upd_1d = tf.constant([5, 25], dtype=tf.int64)
    for res in self._eval_modes(
        gxtftests.ScatterMin1DImplicitIndexAxis, op_1d, idx_1d, upd_1d
    ):
      self.assertAllEqual(res, [10, 20, 5, 40])

  def test_axis_layouts_scalar_multi_rank_and_partial_window(self):
    # Reordered scatterAxesToOperandAxes=[2, 0], indexVectorAxis=0,
    # updateWindowAxes=[0].
    op_reordered = tf.zeros((2, 3, 2), dtype=tf.int32)
    idx_reordered = tf.constant([[1, 0], [0, 1]], dtype=tf.int32)
    upd_reordered = tf.constant([[1, 10], [2, 20], [3, 30]], dtype=tf.int32)
    want_reordered = [
        [[0, 1], [0, 2], [0, 3]],
        [[10, 0], [20, 0], [30, 0]],
    ]
    for res in self._eval_modes(
        gxtftests.ScatterSumReorderedAxes,
        op_reordered,
        idx_reordered,
        upd_reordered,
    ):
      self.assertAllEqual(res, want_reordered)

    # Scalar index (rank-0 batch, indexVectorAxis=0).
    op_scalar = tf.constant([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], tf.float32)
    idx_scalar = tf.constant(1, dtype=tf.int32)
    upd_scalar = tf.constant([10.0, 20.0], dtype=tf.float32)
    for res in self._eval_modes(
        gxtftests.ScatterSumScalarIndex, op_scalar, idx_scalar, upd_scalar
    ):
      self.assertAllEqual(res, [[1.0, 2.0], [13.0, 24.0], [5.0, 6.0]])

    # Multi-rank batch dimensions [2, 1, 1].
    op_multi = tf.zeros((4, 2), dtype=tf.float32)
    idx_multi = tf.constant([[[[1]]], [[[3]]]], dtype=tf.int32)
    upd_multi = tf.constant([[[[10.0, 20.0]]], [[[30.0, 40.0]]]], tf.float32)
    for res in self._eval_modes(
        gxtftests.ScatterSumMultiRankBatch, op_multi, idx_multi, upd_multi
    ):
      self.assertAllEqual(
          res, [[0.0, 0.0], [10.0, 20.0], [0.0, 0.0], [30.0, 40.0]]
      )

    # General path: overlapping 2x2 partial windows scattered into 4x4 operand.
    op_patch = tf.zeros((4, 4), dtype=tf.float32)
    idx_patch = tf.constant([[0, 0], [1, 1]], dtype=tf.int32)
    upd_patch = tf.constant(
        [[[1.0, 2.0], [3.0, 4.0]], [[10.0, 20.0], [30.0, 40.0]]],
        dtype=tf.float32,
    )
    want_patch = [
        [1.0, 2.0, 0.0, 0.0],
        [3.0, 14.0, 20.0, 0.0],
        [0.0, 30.0, 40.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
    for res in self._eval_modes(
        gxtftests.ScatterSumPartialWindow, op_patch, idx_patch, upd_patch
    ):
      self.assertAllEqual(res, want_patch)

  def test_symbolic_and_gradient(self):
    op = tf.constant([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], dtype=tf.float32)
    idx = tf.constant([[0], [2]], dtype=tf.int32)
    upd = tf.constant([[10.0, 20.0], [30.0, 40.0]], dtype=tf.float32)
    for res in self._eval_modes(
        gxtftests.ScatterSumBatchSymbolic, op, idx, upd
    ):
      self.assertAllEqual(res, [[11.0, 21.0], [2.0, 2.0], [33.0, 43.0]])

    def grad_fn(a, u):
      with tf.GradientTape() as tape:
        tape.watch([a, u])
        y = tf.reduce_sum(gxtftests.ScatterSumBatchSymbolic(a, idx, u))
      return tape.gradient(y, [a, u])

    for grad_a, grad_u in self._eval_modes(grad_fn, op, upd):
      self.assertAllClose(grad_a, np.ones((3, 2), dtype=np.float32))
      self.assertAllClose(grad_u, np.ones((2, 2), dtype=np.float32))


if __name__ == "__main__":
  absltest.main()
