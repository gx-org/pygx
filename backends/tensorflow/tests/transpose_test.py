"""Test GX shape.Transpose and shape.TransposeAxes with a TensorFlow backend.

Covers rank-0 scalars, rank-1/2/3/4 permutations (identity, reversal, and
non-reversal), numeric dtypes (float32, float64, bfloat16, int32, int64,
uint32, uint64), empty dimensions, dynamic shapes, tf.GradientTape gradients,
and grad.Reverse(num.VecMatMul) across eager, tf.function, and XLA execution.
"""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfTransposeTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _eval_modes(self, func, *args):
    return [
        func(*args),
        tf.function(func)(*args),
        tf.function(func, jit_compile=True)(*args),
    ]

  def _eval_1d(self, gx_func, x_tensor):
    return self._eval_modes(lambda a: gx_func(a.shape[0], a), x_tensor)

  def _eval_2d(self, gx_func, x_tensor):
    return self._eval_modes(
        lambda a: gx_func(a.shape[0], a.shape[1], a), x_tensor
    )

  def _eval_3d(self, gx_func, x_tensor):
    return self._eval_modes(
        lambda a: gx_func(a.shape[0], a.shape[1], a.shape[2], a), x_tensor
    )

  def _eval_4d(self, gx_func, x_tensor):
    return self._eval_modes(
        lambda a: gx_func(a.shape[0], a.shape[1], a.shape[2], a.shape[3], a),
        x_tensor,
    )

  def test_ranks_and_permutations(self):
    scalar = tf.constant(7.5, dtype=tf.float32)
    for result in self._eval_modes(gxtftests.TransposeScalarFloat32, scalar):
      self.assertEqual(result.dtype, tf.float32)
      self.assertEqual(result.shape, ())
      self.assertAllEqual(result, np.float32(7.5))

    x_1d = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    for gx_func in (gxtftests.Transpose1DFloat32, gxtftests.TransposeAxes1D):
      for result in self._eval_1d(gx_func, tf.constant(x_1d)):
        self.assertEqual(result.dtype, tf.float32)
        self.assertAllEqual(result, x_1d)

    x_2d = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    for result in self._eval_2d(
        gxtftests.Transpose2DFloat32, tf.constant(x_2d)
    ):
      self.assertEqual(result.dtype, tf.float32)
      self.assertEqual(result.shape, (3, 2))
      self.assertAllEqual(result, x_2d.T)

    for result in self._eval_2d(
        gxtftests.TransposeAxes2DIdentity, tf.constant(x_2d)
    ):
      self.assertEqual(result.shape, (2, 3))
      self.assertAllEqual(result, x_2d)

    x_3d = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    for gx_func, perm in [
        (gxtftests.Transpose3DFloat32, (2, 1, 0)),
        (gxtftests.TransposeAxes3DPerm201, (2, 0, 1)),
    ]:
      with self.subTest(perm=perm):
        expected = np.transpose(x_3d, perm)
        for result in self._eval_3d(gx_func, tf.constant(x_3d)):
          self.assertEqual(result.shape, expected.shape)
          self.assertAllEqual(result, expected)

    x_4d = np.arange(2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5)
    expected_4d = np.transpose(x_4d, (0, 3, 1, 2))
    for result in self._eval_4d(
        gxtftests.TransposeAxes4DPerm0312, tf.constant(x_4d)
    ):
      self.assertEqual(result.shape, expected_4d.shape)
      self.assertAllEqual(result, expected_4d)

  def test_dtypes(self):
    base = np.array([[1, 2, 3], [4, 5, 6]])
    for tf_dtype, np_dtype, gx_func in [
        (tf.float64, np.float64, gxtftests.Transpose2DFloat64),
        (tf.int32, np.int32, gxtftests.Transpose2DInt32),
        (tf.int64, np.int64, gxtftests.Transpose2DInt64),
        (tf.uint32, np.uint32, gxtftests.Transpose2DUint32),
        (tf.uint64, np.uint64, gxtftests.Transpose2DUint64),
    ]:
      with self.subTest(dtype=tf_dtype.name):
        arr = base.astype(np_dtype)
        for result in self._eval_2d(gx_func, tf.constant(arr)):
          self.assertEqual(result.dtype, tf_dtype)
          self.assertEqual(result.shape, (3, 2))
          self.assertAllEqual(result, arr.T)

    x_bfloat16 = tf.constant([[1.5, -2.5, 3.5], [4.5, -5.5, 6.5]], tf.bfloat16)
    expected_bfloat16 = tf.transpose(x_bfloat16, perm=[1, 0])
    for result in self._eval_2d(gxtftests.Transpose2DBFloat16, x_bfloat16):
      self.assertEqual(result.dtype, tf.bfloat16)
      self.assertEqual(result.shape, (3, 2))
      self.assertAllEqual(result, expected_bfloat16)

  def test_empty_and_dynamic_shapes(self):
    empty_2d = np.zeros((0, 3), dtype=np.float32)
    for result in self._eval_2d(
        gxtftests.Transpose2DFloat32, tf.constant(empty_2d)
    ):
      self.assertEqual(result.shape, (3, 0))
      self.assertAllEqual(result, empty_2d.T)

    empty_3d = np.zeros((2, 0, 4), dtype=np.float32)
    for result in self._eval_3d(
        gxtftests.TransposeAxes3DPerm201, tf.constant(empty_3d)
    ):
      self.assertEqual(result.shape, (4, 2, 0))
      self.assertAllEqual(result, np.transpose(empty_3d, (2, 0, 1)))

    def transpose_2d_dynamic(a):
      return gxtftests.Transpose2DFloat32(a.shape[0], a.shape[1], a)

    sig_2d = [tf.TensorSpec(shape=[None, None], dtype=tf.float32)]
    for compiled in (
        tf.function(transpose_2d_dynamic, input_signature=sig_2d),
        tf.function(
            transpose_2d_dynamic, input_signature=sig_2d, jit_compile=True
        ),
    ):
      mat_a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
      self.assertAllEqual(compiled(tf.constant(mat_a)), mat_a.T)
      mat_b = np.array([[7.0, 8.0]], dtype=np.float32)
      self.assertAllEqual(compiled(tf.constant(mat_b)), mat_b.T)

    def transpose_3d_dynamic(a):
      return gxtftests.TransposeAxes3DPerm201(
          a.shape[0], a.shape[1], a.shape[2], a
      )

    sig_3d = [tf.TensorSpec(shape=[None, 3, None], dtype=tf.float32)]
    for compiled in (
        tf.function(transpose_3d_dynamic, input_signature=sig_3d),
        tf.function(
            transpose_3d_dynamic, input_signature=sig_3d, jit_compile=True
        ),
    ):
      tensor_a = np.arange(12, dtype=np.float32).reshape(2, 3, 2)
      self.assertAllEqual(
          compiled(tf.constant(tensor_a)), np.transpose(tensor_a, (2, 0, 1))
      )
      tensor_b = np.arange(9, dtype=np.float32).reshape(1, 3, 3)
      self.assertAllEqual(
          compiled(tf.constant(tensor_b)), np.transpose(tensor_b, (2, 0, 1))
      )

  def test_gradients_and_vec_mat_mul_vjp(self):
    x_2d = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=tf.float32)
    weights_2d = tf.constant(
        [[2.0, 3.0], [5.0, 7.0], [11.0, 13.0]], dtype=tf.float32
    )

    def weighted_2d_grad(a):
      with tf.GradientTape() as tape:
        tape.watch(a)
        transposed = gxtftests.Transpose2DFloat32(a.shape[0], a.shape[1], a)
        loss = tf.reduce_sum(transposed * weights_2d)
      return tape.gradient(loss, a)

    for grad_result in self._eval_modes(weighted_2d_grad, x_2d):
      self.assertAllClose(grad_result, tf.transpose(weights_2d, perm=[1, 0]))

    x_3d = tf.constant(
        np.arange(1, 25, dtype=np.float32).reshape(2, 3, 4)
    )
    weights_3d = tf.constant(
        np.arange(101, 125, dtype=np.float32).reshape(4, 2, 3)
    )

    def weighted_3d_grad(a):
      with tf.GradientTape() as tape:
        tape.watch(a)
        transposed = gxtftests.TransposeAxes3DPerm201(
            a.shape[0], a.shape[1], a.shape[2], a
        )
        loss = tf.reduce_sum(transposed * weights_3d)
      return tape.gradient(loss, a)

    expected_3d_grad = tf.transpose(weights_3d, perm=[1, 2, 0])
    for grad_result in self._eval_modes(weighted_3d_grad, x_3d):
      self.assertAllClose(grad_result, expected_3d_grad)

    vec_x = np.array([2.0, 3.0, 5.0], dtype=np.float64)
    mat_y = np.array(
        [[7.0, 11.0], [13.0, 17.0], [19.0, 23.0]], dtype=np.float64
    )
    cotangent = np.array([29.0, 31.0], dtype=np.float64)
    for forward, grad_x, grad_y in self._eval_modes(
        gxtftests.VecMatMulVJPFloat64,
        tf.constant(vec_x),
        tf.constant(mat_y),
        tf.constant(cotangent),
    ):
      self.assertAllClose(forward, vec_x @ mat_y)
      self.assertAllClose(grad_x, mat_y @ cotangent)
      self.assertAllClose(grad_y, np.outer(vec_x, cotangent))


if __name__ == "__main__":
  absltest.main()
