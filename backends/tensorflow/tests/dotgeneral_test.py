"""Test GX DotGeneral operations with a TensorFlow backend.

Covers num.MatMul, num.Dot, num.MatVecMul, num.VecMatMul, num.Einsum, GX einsum
expressions, and their reverse-mode VJPs across eager execution, tf.function,
and XLA compilation (jit_compile=True).
"""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfDotGeneralTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _eval_modes(self, func, *args):
    return [
        func(*args),
        tf.function(func)(*args),
        tf.function(func, jit_compile=True)(*args),
    ]

  def _check_float(self, func, x_tf, y_tf, expected, expected_grads=None):
    tolerance = 1e-2 if x_tf.dtype == tf.bfloat16 else 1e-5
    for mode_func in (
        func,
        tf.function(func),
        tf.function(func, jit_compile=True),
    ):
      with tf.GradientTape() as tape:
        tape.watch([x_tf, y_tf])
        result = mode_func(x_tf, y_tf)
      self.assertEqual(result.dtype, x_tf.dtype)
      self.assertEqual(result.shape, expected.shape)
      self.assertAllClose(result, expected, rtol=tolerance, atol=tolerance)
      if expected_grads is not None:
        grads = tape.gradient(result, [x_tf, y_tf])
        for grad, expected_grad in zip(grads, expected_grads):
          self.assertEqual(grad.dtype, x_tf.dtype)
          self.assertAllClose(
              grad, expected_grad, rtol=tolerance, atol=tolerance
          )

  def _check_int(self, func, x_tf, y_tf, expected):
    for result in self._eval_modes(func, x_tf, y_tf):
      self.assertEqual(result.dtype, x_tf.dtype)
      self.assertEqual(result.shape, expected.shape)
      self.assertAllEqual(result, expected)

  def _matmul_fn(self, gx_func):
    return lambda a, b: gx_func(
        tf.shape(a)[0], tf.shape(a)[1], tf.shape(b)[1], a, b
    )

  def _check_vjp(self, gx_func, args, expected):
    tf_args = [tf.constant(arg) for arg in args]
    for outputs in self._eval_modes(gx_func, *tf_args):
      for got, want in zip(outputs, expected):
        self.assertAllClose(got, want)

  def test_matmul_floats(self):
    x_float64 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
    y_float64 = np.array(
        [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]], dtype=np.float64
    )
    expected_float64 = x_float64 @ y_float64
    ones_output = np.ones_like(expected_float64)
    expected_grad_x = ones_output @ y_float64.T
    expected_grad_y = x_float64.T @ ones_output

    for tf_dtype, gx_func in [
        (tf.float32, gxtftests.MatMulFloat32),
        (tf.float64, gxtftests.MatMulFloat64),
        (tf.bfloat16, gxtftests.MatMulBFloat16),
    ]:
      with self.subTest(dtype=tf_dtype):
        self._check_float(
            self._matmul_fn(gx_func),
            tf.cast(tf.constant(x_float64), tf_dtype),
            tf.cast(tf.constant(y_float64), tf_dtype),
            tf.cast(expected_float64, tf_dtype),
            expected_grads=(
                tf.cast(expected_grad_x, tf_dtype),
                tf.cast(expected_grad_y, tf_dtype),
            ),
        )

  def test_matmul_ints(self):
    for np_dtype, gx_func in [
        (np.int32, gxtftests.MatMulInt32),
        (np.int64, gxtftests.MatMulInt64),
        (np.uint32, gxtftests.MatMulUint32),
        (np.uint64, gxtftests.MatMulUint64),
    ]:
      with self.subTest(dtype=np_dtype):
        if np.issubdtype(np_dtype, np.signedinteger):
          x = np.array([[-1, 2, -3], [4, -5, 6]], dtype=np_dtype)
          y = np.array([[7, -8], [-9, 10], [11, 12]], dtype=np_dtype)
        else:
          high = np.iinfo(np_dtype).max
          x = np.array([[1, 2, high], [high - 1, 3, 5]], dtype=np_dtype)
          y = np.array([[2, 3], [high, 1], [4, high - 2]], dtype=np_dtype)
        self._check_int(
            self._matmul_fn(gx_func), tf.constant(x), tf.constant(y), x @ y
        )

  def test_matmul_empty_and_dynamic_shape(self):
    for tf_dtype, gx_func in [
        (tf.float32, gxtftests.MatMulFloat32),
        (tf.uint32, gxtftests.MatMulUint32),
    ]:
      with self.subTest(dtype=tf_dtype):
        matmul_func = self._matmul_fn(gx_func)
        check = self._check_float if tf_dtype.is_floating else self._check_int
        check(
            matmul_func,
            tf.zeros((2, 0), dtype=tf_dtype),
            tf.zeros((0, 3), dtype=tf_dtype),
            tf.zeros((2, 3), dtype=tf_dtype),
        )
        check(
            matmul_func,
            tf.zeros((0, 3), dtype=tf_dtype),
            tf.ones((3, 4), dtype=tf_dtype),
            tf.zeros((0, 4), dtype=tf_dtype),
        )

    def dynamic_matmul(a, b):
      num_rows = a.shape.as_list()[0]
      return gxtftests.MatMulFloat32(
          -1 if num_rows is None else num_rows,
          a.shape.as_list()[1],
          b.shape.as_list()[1],
          a,
          b,
      )

    input_signature = [
        tf.TensorSpec(shape=[None, 3], dtype=tf.float32),
        tf.TensorSpec(shape=[3, 2], dtype=tf.float32),
    ]
    x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    y = np.array([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]], dtype=np.float32)
    for compiled in (
        tf.function(dynamic_matmul, input_signature=input_signature),
        tf.function(
            dynamic_matmul, input_signature=input_signature, jit_compile=True
        ),
    ):
      self.assertAllClose(compiled(tf.constant(x), tf.constant(y)), x @ y)

  def test_rank1_operands(self):
    vector_x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    vector_y = np.array([10.0, 11.0, 12.0], dtype=np.float32)
    self._check_float(
        lambda a, b: gxtftests.DotFloat32(tf.shape(a)[0], a, b),
        tf.constant(vector_x),
        tf.constant(vector_y),
        np.dot(vector_x, vector_y),
        expected_grads=(vector_y, vector_x),
    )

    matrix = np.array(
        [[10.0, 20.0], [11.0, 21.0], [12.0, 22.0]], dtype=np.float32
    )
    vector = np.array([1.0, 2.0], dtype=np.float32)
    self._check_float(
        lambda a, b: gxtftests.MatVecMulFloat32(
            tf.shape(a)[0], tf.shape(a)[1], a, b
        ),
        tf.constant(matrix),
        tf.constant(vector),
        matrix @ vector,
        expected_grads=(
            np.outer(np.ones(3, dtype=np.float32), vector),
            matrix.T @ np.ones(3, dtype=np.float32),
        ),
    )

    vecmat_matrix = np.array(
        [[10.0, 11.0, 12.0], [20.0, 21.0, 22.0]], dtype=np.float32
    )
    self._check_float(
        lambda a, b: gxtftests.VecMatMulFloat32(
            tf.shape(b)[0], tf.shape(b)[1], a, b
        ),
        tf.constant(vector),
        tf.constant(vecmat_matrix),
        vector @ vecmat_matrix,
        expected_grads=(
            vecmat_matrix @ np.ones(3, dtype=np.float32),
            np.outer(vector, np.ones(3, dtype=np.float32)),
        ),
    )

  def test_multiple_batch_contracting_and_degenerate_axes(self):
    rng = np.random.default_rng(42)
    lhs = rng.standard_normal((2, 3, 4, 5, 6)).astype(np.float32)
    rhs = rng.standard_normal((4, 6, 3, 2, 7)).astype(np.float32)
    self._check_float(
        gxtftests.DotGeneralMultiBatchContractFloat32,
        tf.constant(lhs),
        tf.constant(rhs),
        np.einsum("badec,dcabf->abef", lhs, rhs),
    )

    scalar = np.float32(3.5)
    matrix = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    self._check_float(
        gxtftests.DotGeneralScalarMulFloat32,
        tf.constant(scalar),
        tf.constant(matrix),
        scalar * matrix,
    )

  def test_gx_einsum_and_vjps(self):
    batch_a = np.arange(1, 25, dtype=np.float32).reshape(2, 3, 4)
    batch_b = np.arange(1, 41, dtype=np.float32).reshape(2, 4, 5)
    self._check_float(
        gxtftests.EinsumBatchMatMulFloat32,
        tf.constant(batch_a),
        tf.constant(batch_b),
        np.einsum("bij,bjk->bik", batch_a, batch_b),
    )
    self._check_int(
        gxtftests.EinsumCrossInt32,
        tf.constant([2, 4], dtype=tf.int32),
        tf.constant([6, 8], dtype=tf.int32),
        np.array([[12, 16], [24, 32]], dtype=np.int32),
    )

    matmul_x = np.array(
        [[2.0, 3.0, 5.0], [7.0, 11.0, 13.0]], dtype=np.float64
    )
    matmul_y = np.arange(1.0, 16.0, dtype=np.float64).reshape(3, 5)
    matmul_cotangent = np.arange(2.0, 12.0, dtype=np.float64).reshape(2, 5)
    self._check_vjp(
        gxtftests.MatMulVJPFloat64,
        (matmul_x, matmul_y, matmul_cotangent),
        (
            matmul_x @ matmul_y,
            matmul_cotangent @ matmul_y.T,
            matmul_x.T @ matmul_cotangent,
        ),
    )

    matvec_x = np.array(
        [[2.0, 3.0], [5.0, 7.0], [11.0, 13.0]], dtype=np.float64
    )
    matvec_y = np.array([17.0, 19.0], dtype=np.float64)
    matvec_cotangent = np.array([23.0, 29.0, 31.0], dtype=np.float64)
    self._check_vjp(
        gxtftests.MatVecMulVJPFloat64,
        (matvec_x, matvec_y, matvec_cotangent),
        (
            matvec_x @ matvec_y,
            np.outer(matvec_cotangent, matvec_y),
            matvec_x.T @ matvec_cotangent,
        ),
    )

    vecmat_x = np.array([2.0, 3.0, 5.0], dtype=np.float64)
    vecmat_y = np.array(
        [[7.0, 11.0], [13.0, 17.0], [19.0, 23.0]], dtype=np.float64
    )
    vecmat_cotangent = np.array([29.0, 31.0], dtype=np.float64)
    self._check_vjp(
        gxtftests.VecMatMulVJPXFloat64,
        (vecmat_x, vecmat_y, vecmat_cotangent),
        (vecmat_x @ vecmat_y, vecmat_y @ vecmat_cotangent),
    )

    dot_x = np.array([2.0, 3.0, 5.0], dtype=np.float64)
    dot_y = np.array([7.0, 11.0, 13.0], dtype=np.float64)
    dot_cotangent = np.float64(17.0)
    self._check_vjp(
        gxtftests.DotVJPFloat64,
        (dot_x, dot_y, dot_cotangent),
        (
            np.dot(dot_x, dot_y),
            dot_y * dot_cotangent,
            dot_x * dot_cotangent,
        ),
    )


if __name__ == "__main__":
  absltest.main()
