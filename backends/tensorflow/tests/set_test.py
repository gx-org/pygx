"""Tests GX set builtin (DynamicUpdateSlice) with the TensorFlow backend.

Covers in-range and out-of-range clamped indices, signed/unsigned and mixed
index dtypes, multi-axis updates, empty and dynamic shapes, and gradients across
eager execution, tf.function, and XLA compilation.
"""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfSetTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _eval_modes(self, fn, *args):
    result = fn(*args)
    self.assertAllEqual(result, tf.function(fn)(*args))
    self.assertAllEqual(result, tf.function(fn, jit_compile=True)(*args))
    return result

  def _assert_gradients(
      self,
      fn,
      operand,
      update,
      indices,
      weights,
      expected_operand_grad,
      expected_update_grad,
  ):
    for runner in (fn, tf.function(fn), tf.function(fn, jit_compile=True)):
      with tf.GradientTape() as tape:
        tape.watch([operand, update])
        loss = tf.reduce_sum(runner(operand, update, *indices) * weights)
      operand_grad, update_grad = tape.gradient(loss, [operand, update])
      self.assertAllEqual(expected_operand_grad, operand_grad)
      self.assertAllEqual(expected_update_grad, update_grad)

  def test_1d_clamping_and_index_dtypes(self):
    x = tf.constant([1.0, 5.0, 3.0], dtype=tf.float32)
    val = tf.constant(42.0, dtype=tf.float32)

    for gx_func, idx_dtype, raw_idx, expected in [
        (gxtftests.Set1DFloat32, tf.int64, -100, [42.0, 5.0, 3.0]),
        (gxtftests.Set1DFloat32, tf.int64, 1, [1.0, 42.0, 3.0]),
        (gxtftests.Set1DFloat32, tf.int64, 99, [1.0, 5.0, 42.0]),
        (gxtftests.Set1DInt32Index, tf.int32, -5, [42.0, 5.0, 3.0]),
        (gxtftests.Set1DInt32Index, tf.int32, 8, [1.0, 5.0, 42.0]),
        (gxtftests.Set1DUint64Index, tf.uint64, 0, [42.0, 5.0, 3.0]),
        (gxtftests.Set1DUint64Index, tf.uint64, 2**64 - 1, [1.0, 5.0, 42.0]),
    ]:
      with self.subTest(dtype=idx_dtype.name, idx=raw_idx):
        out = self._eval_modes(
            gx_func, x, val, tf.constant(raw_idx, dtype=idx_dtype)
        )
        self.assertAllEqual(np.array(expected, dtype=np.float32), out)

  def test_2d_updates_and_clamping(self):
    x = tf.constant([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=tf.float32)
    row = tf.constant([10.0, 20.0], dtype=tf.float32)
    for raw_idx, expected_row in [(-5, 0), (1, 1), (10, 2)]:
      expected = x.numpy().copy()
      expected[expected_row] = [10.0, 20.0]
      out = self._eval_modes(
          gxtftests.Set2DRow, x, row, tf.constant(raw_idx, dtype=tf.int64)
      )
      self.assertAllEqual(expected, out)

    val = tf.constant(99.0, dtype=tf.float32)
    for i_raw, j_raw, pos in [
        (-5, 10, (0, 1)),
        (10, -3, (2, 0)),
        (1, 1, (1, 1)),
    ]:
      expected = x.numpy().copy()
      expected[pos] = 99.0
      out = self._eval_modes(
          gxtftests.Set2DElement,
          x,
          val,
          tf.constant(i_raw, dtype=tf.int64),
          tf.constant(j_raw, dtype=tf.int64),
      )
      self.assertAllEqual(expected, out)

    mixed_expected = x.numpy().copy()
    mixed_expected[0, 1] = 99.0
    self.assertAllEqual(
        mixed_expected,
        self._eval_modes(
            gxtftests.Set2DElementMixedIndex,
            x,
            val,
            tf.constant(-2, dtype=tf.int32),
            tf.constant(2**64 - 1, dtype=tf.uint64),
        ),
    )
    self.assertAllEqual(
        np.array([[1.0, 2.0]], dtype=np.float32),
        self._eval_modes(
            gxtftests.SetSingleRow,
            tf.constant([[0.0, 0.0]], dtype=tf.float32),
            tf.constant([1.0, 2.0], dtype=tf.float32),
            tf.constant(5, dtype=tf.int64),
        ),
    )

  def test_empty_and_dynamic_shapes(self):
    empty_out = self._eval_modes(
        lambda a, r, i: gxtftests.Set2DRowGeneric(
            a.shape[0], a.shape[1], a, r, i
        ),
        tf.zeros((3, 0), dtype=tf.float32),
        tf.zeros((0,), dtype=tf.float32),
        tf.constant(5, dtype=tf.int64),
    )
    self.assertEqual(empty_out.shape, (3, 0))

    def set_dynamic(x, row, idx):
      m = -1 if x.shape[0] is None else x.shape[0]
      n = -1 if x.shape[1] is None else x.shape[1]
      return gxtftests.Set2DRowGeneric(m, n, x, row, idx)

    input_signature = [
        tf.TensorSpec(shape=[None, None], dtype=tf.float32),
        tf.TensorSpec(shape=[None], dtype=tf.float32),
        tf.TensorSpec(shape=[], dtype=tf.int64),
    ]
    compiled = tf.function(set_dynamic, input_signature=input_signature)
    x = tf.constant([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=tf.float32)
    row = tf.constant([8.0, 9.0], dtype=tf.float32)
    self.assertAllEqual(
        np.array([[1.0, 2.0], [3.0, 4.0], [8.0, 9.0]], dtype=np.float32),
        compiled(x, row, tf.constant(99, dtype=tf.int64)),
    )

  def test_gradients(self):
    x_1d = tf.constant([1.0, 5.0, 3.0], dtype=tf.float32)
    val = tf.constant(42.0, dtype=tf.float32)
    weights_1d = tf.constant([2.0, 3.0, 5.0], dtype=tf.float32)
    for raw_idx, expected_operand_grad, expected_update_grad in [
        (-5, [0.0, 3.0, 5.0], 2.0),
        (1, [2.0, 0.0, 5.0], 3.0),
        (100, [2.0, 3.0, 0.0], 5.0),
    ]:
      self._assert_gradients(
          gxtftests.Set1DFloat32,
          x_1d,
          val,
          [tf.constant(raw_idx, dtype=tf.int64)],
          weights_1d,
          np.array(expected_operand_grad, dtype=np.float32),
          np.float32(expected_update_grad),
      )

    x_2d = tf.constant([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=tf.float32)
    weights_2d = tf.constant(
        [[2.0, 3.0], [5.0, 7.0], [11.0, 13.0]], dtype=tf.float32
    )
    self._assert_gradients(
        gxtftests.Set2DRow,
        x_2d,
        tf.constant([10.0, 20.0], dtype=tf.float32),
        [tf.constant(99, dtype=tf.int64)],
        weights_2d,
        np.array([[2.0, 3.0], [5.0, 7.0], [0.0, 0.0]], dtype=np.float32),
        np.array([11.0, 13.0], dtype=np.float32),
    )
    self._assert_gradients(
        gxtftests.Set2DElement,
        x_2d,
        val,
        [tf.constant(-4, dtype=tf.int64), tf.constant(10, dtype=tf.int64)],
        weights_2d,
        np.array([[2.0, 0.0], [5.0, 7.0], [11.0, 13.0]], dtype=np.float32),
        np.float32(3.0),
    )
    self._assert_gradients(
        gxtftests.SetSingleRow,
        tf.constant([[float("nan"), 1.0]], dtype=tf.float32),
        tf.constant([4.0, 5.0], dtype=tf.float32),
        [tf.constant(5, dtype=tf.int64)],
        tf.constant([[7.0, 11.0]], dtype=tf.float32),
        np.zeros((1, 2), dtype=np.float32),
        np.array([7.0, 11.0], dtype=np.float32),
    )


if __name__ == "__main__":
  absltest.main()
