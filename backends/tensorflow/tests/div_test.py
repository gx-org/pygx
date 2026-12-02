"""Test GX division with a TensorFlow backend.

Verifies Go/XLA truncating integer division (signed and unsigned), float true
division, and dynamic py.Obj division across eager, tf.function, and XLA modes.
"""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfDivTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _check_modes(self, fn, args, expected, dtype):
    for f in (fn, tf.function(fn), tf.function(fn, jit_compile=True)):
      res = f(*args)
      self.assertEqual(res.dtype, dtype)
      self.assertAllEqual(res, expected)

  def test_div_signed_integers(self):
    for np_dtype, tf_dtype, gx_func in [
        (np.int32, tf.int32, gxtftests.DivInt32),
        (np.int64, tf.int64, gxtftests.DivInt64),
    ]:
      with self.subTest(dtype=tf_dtype):
        info = np.iinfo(np_dtype)
        x = tf.constant(
            [-7, 7, -7, 7, 0, -6, info.min, info.max], dtype=tf_dtype
        )
        y = tf.constant([2, -2, -2, 2, -3, 3, 2, -2], dtype=tf_dtype)
        expected = np.array(
            [-3, -3, 3, 3, 0, -2, info.min // 2, -(info.max // 2)],
            dtype=np_dtype,
        )
        fn = lambda a, b, gf=gx_func: gf(tf.shape(a), a, b)
        self._check_modes(fn, (x, y), expected, tf_dtype)

  def test_div_unsigned_integers(self):
    for np_dtype, tf_dtype, gx_func, x_vals, y_vals, want in [
        (
            np.uint32,
            tf.uint32,
            gxtftests.DivUint32,
            [0, 7, 0x80000000, 0xFFFFFFFF, 0xFFFFFFFF],
            [5, 2, 3, 2, 0x80000000],
            [0, 3, 0x2AAAAAAA, 0x7FFFFFFF, 1],
        ),
        (
            np.uint64,
            tf.uint64,
            gxtftests.DivUint64,
            [0, 7, 0x8000000000000000, 0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF],
            [5, 2, 3, 2, 0x8000000000000000],
            [0, 3, 0x2AAAAAAAAAAAAAAA, 0x7FFFFFFFFFFFFFFF, 1],
        ),
    ]:
      with self.subTest(dtype=tf_dtype):
        fn = lambda a, b, gf=gx_func: gf(tf.shape(a), a, b)
        self._check_modes(
            fn,
            (tf.constant(x_vals, tf_dtype), tf.constant(y_vals, tf_dtype)),
            np.array(want, dtype=np_dtype),
            tf_dtype,
        )

  def test_div_const_and_scalar(self):
    self._check_modes(
        gxtftests.DivInt32ConstLHS,
        (tf.constant([2, -2, -2, 2], tf.int32),),
        np.array([-3, -3, 3, 3], dtype=np.int32),
        tf.int32,
    )
    self._check_modes(
        gxtftests.DivInt32ByTwo,
        (tf.constant(-7, tf.int32),),
        np.int32(-3),
        tf.int32,
    )

  def test_div_floats_and_py_obj(self):
    x = tf.constant([-7.0, 7.0], tf.float32)
    y = tf.constant([2.0, -2.0], tf.float32)
    fn = lambda a, b: gxtftests.DivFloat32(tf.shape(a), a, b)
    for f in (fn, tf.function(fn), tf.function(fn, jit_compile=True)):
      with tf.GradientTape() as tape:
        tape.watch([x, y])
        res = f(x, y)
      self.assertEqual(res.dtype, tf.float32)
      self.assertAllClose(res, [-3.5, -3.5])
      dx, dy = tape.gradient(res, [x, y])
      self.assertAllClose(dx, 1.0 / y)
      self.assertAllClose(dy, -x / (y * y))

    fn64 = lambda a, b: gxtftests.DivFloat64(tf.shape(a), a, b)
    self._check_modes(
        fn64,
        (tf.constant([-7.0], tf.float64), tf.constant([2.0], tf.float64)),
        np.array([-3.5], dtype=np.float64),
        tf.float64,
    )
    self.assertAllClose(gxtftests.DivObj(7, 2), 3.5)
    self.assertAllClose(gxtftests.DivObj(7.0, 2.0), 3.5)


if __name__ == "__main__":
  absltest.main()
