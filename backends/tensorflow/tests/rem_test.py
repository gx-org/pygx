"""Test GX remainder (%) with a TensorFlow backend.

Verifies Go/XLA truncating remainder semantics for signed integers (int32,
int64), unsigned integers (uint32, uint64), and floating-point tensors
(float32, float64, bfloat16 via py.Obj) across eager, tf.function, and XLA
modes.
"""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfRemTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _check_modes(self, fn, args, expected, dtype):
    for runner in (fn, tf.function(fn), tf.function(fn, jit_compile=True)):
      res = runner(*args)
      self.assertEqual(res.dtype, dtype)
      self.assertEqual(res.shape, expected.shape)
      self.assertAllEqual(res, expected)

  def test_rem_signed_integers(self):
    for np_dtype, tf_dtype, gx_func in [
        (np.int32, tf.int32, gxtftests.RemInt32),
        (np.int64, tf.int64, gxtftests.RemInt64),
    ]:
      with self.subTest(dtype=tf_dtype.name):
        info = np.iinfo(np_dtype)
        x = tf.constant(
            [
                -7,
                7,
                -7,
                7,
                0,
                -6,
                info.min,
                info.min + 1,
                info.min,
                info.min,
                info.max,
                info.min,
            ],
            dtype=tf_dtype,
        )
        y = tf.constant(
            [2, -2, -2, 2, -3, 3, 2, 2, -3, -1, -2, info.max],
            dtype=tf_dtype,
        )
        expected = np.array(
            [-1, 1, -1, 1, 0, 0, 0, -1, -2, 0, 1, -1],
            dtype=np_dtype,
        )
        fn = lambda a, b, gf=gx_func: gf(tf.shape(a), a, b)
        self._check_modes(fn, (x, y), expected, tf_dtype)

        x2d = tf.reshape(x[:6], (2, 3))
        y2d = tf.reshape(y[:6], (2, 3))
        self._check_modes(fn, (x2d, y2d), expected[:6].reshape(2, 3), tf_dtype)
        empty = tf.zeros((0,), dtype=tf_dtype)
        self._check_modes(
            fn, (empty, empty), np.zeros((0,), dtype=np_dtype), tf_dtype
        )

  def test_rem_unsigned_integers(self):
    for np_dtype, tf_dtype, gx_func, x_vals, y_vals, want in [
        (
            np.uint32,
            tf.uint32,
            gxtftests.RemUint32,
            [0, 7, 0x80000000, 0xFFFFFFFF, 0xFFFFFFFF, 0x80000000],
            [5, 2, 3, 2, 0x80000000, 0xFFFFFFFF],
            [0, 1, 2, 1, 0x7FFFFFFF, 0x80000000],
        ),
        (
            np.uint64,
            tf.uint64,
            gxtftests.RemUint64,
            [
                0,
                7,
                0x8000000000000000,
                0xFFFFFFFFFFFFFFFF,
                0xFFFFFFFFFFFFFFFF,
                0xFFFFFFFFFFFFFFFF,
                0x8000000000000000,
            ],
            [
                5,
                2,
                3,
                2,
                3,
                0x8000000000000000,
                0xFFFFFFFFFFFFFFFF,
            ],
            [
                0,
                1,
                2,
                1,
                0,
                0x7FFFFFFFFFFFFFFF,
                0x8000000000000000,
            ],
        ),
    ]:
      with self.subTest(dtype=tf_dtype.name):
        fn = lambda a, b, gf=gx_func: gf(tf.shape(a), a, b)
        self._check_modes(
            fn,
            (tf.constant(x_vals, tf_dtype), tf.constant(y_vals, tf_dtype)),
            np.array(want, dtype=np_dtype),
            tf_dtype,
        )
        empty = tf.zeros((0,), dtype=tf_dtype)
        self._check_modes(
            fn, (empty, empty), np.zeros((0,), dtype=np_dtype), tf_dtype
        )

  def test_rem_const_broadcast_and_scalar(self):
    self._check_modes(
        gxtftests.RemInt32ConstLHS,
        (tf.constant([2, -2, -2, 2], tf.int32),),
        np.array([-1, 1, -1, 1], dtype=np.int32),
        tf.int32,
    )
    self._check_modes(
        gxtftests.RemInt32ArrayArray,
        (),
        np.array([0, 1, 2], dtype=np.int32),
        tf.int32,
    )
    self._check_modes(
        gxtftests.RemInt32ArrayAtomic,
        (),
        np.array([0, 1, 2], dtype=np.int32),
        tf.int32,
    )
    self._check_modes(
        gxtftests.RemInt32AtomicArray,
        (),
        np.array([2, 6, 4], dtype=np.int32),
        tf.int32,
    )
    self._check_modes(
        lambda a, s: gxtftests.RemInt32ArrayScalar(tf.shape(a), a, s),
        (tf.constant([-7, 7, -6], tf.int32), tf.constant(2, tf.int32)),
        np.array([-1, 1, 0], dtype=np.int32),
        tf.int32,
    )
    self._check_modes(
        lambda s, b: gxtftests.RemInt32ScalarArray(tf.shape(b), s, b),
        (tf.constant(-20, tf.int32), tf.constant([6, -7, 8], tf.int32)),
        np.array([-2, -6, -4], dtype=np.int32),
        tf.int32,
    )
    self._check_modes(
        gxtftests.RemInt32ByTwo,
        (tf.constant(-7, tf.int32),),
        np.array(-1, dtype=np.int32),
        tf.int32,
    )
    for runner in (
        gxtftests.DivRemInt32ByTwo,
        tf.function(gxtftests.DivRemInt32ByTwo),
        tf.function(gxtftests.DivRemInt32ByTwo, jit_compile=True),
    ):
      quo, rem = runner(tf.constant(-7, tf.int32))
      self.assertEqual(quo.dtype, tf.int32)
      self.assertEqual(rem.dtype, tf.int32)
      self.assertAllEqual(quo, np.int32(-3))
      self.assertAllEqual(rem, np.int32(-1))

  def test_rem_floats_via_obj(self):
    x_vals = [-7.5, 7.5, -7.5, 7.5, 0.0, -6.0, -0.75, 0.75, 3.5, -3.5]
    y_vals = [
        2.0,
        -2.0,
        -2.0,
        2.0,
        -3.0,
        3.0,
        0.5,
        -0.5,
        float("inf"),
        float("inf"),
    ]
    expected = np.array(
        [-1.5, 1.5, -1.5, 1.5, 0.0, -0.0, -0.25, 0.25, 3.5, -3.5],
        dtype=np.float64,
    )
    for tf_dtype in (tf.float32, tf.float64, tf.bfloat16):
      with self.subTest(dtype=tf_dtype.name):
        x = tf.constant(x_vals, dtype=tf_dtype)
        y = tf.constant(y_vals, dtype=tf_dtype)
        for runner in (
            gxtftests.RemObj,
            tf.function(gxtftests.RemObj),
            tf.function(gxtftests.RemObj, jit_compile=True),
        ):
          res = runner(x, y)
          self.assertEqual(res.dtype, tf_dtype)
          res_f64 = tf.cast(res, tf.float64).numpy()
          self.assertAllEqual(res_f64, expected)
          zeros = expected == 0.0
          self.assertAllEqual(
              np.signbit(res_f64[zeros]), np.signbit(expected[zeros])
          )

        lhs = tf.constant([[-7.5], [7.5]], dtype=tf_dtype)
        rhs = tf.constant([[2.0, -2.0, 4.0]], dtype=tf_dtype)
        want_bcast = np.array(
            [[-1.5, -1.5, -3.5], [1.5, 1.5, 3.5]], dtype=np.float64
        )
        for runner in (
            gxtftests.RemObj,
            tf.function(gxtftests.RemObj),
            tf.function(gxtftests.RemObj, jit_compile=True),
        ):
          res = runner(lhs, rhs)
          self.assertEqual(res.dtype, tf_dtype)
          self.assertEqual(res.shape, (2, 3))
          self.assertAllEqual(tf.cast(res, tf.float64), want_bcast)


if __name__ == "__main__":
  absltest.main()
