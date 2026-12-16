"""Test GX num.Iota with a TensorFlow backend.

Ported from RangeTest (testLimitOnly, testEmpty) in
third_party/tensorflow/python/kernel_tests/array_ops/init_ops_test.py.
GX iota generalizes tf.range to arrays with several axes.
"""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfIotaTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _eval(self, gx_func):
    res = gx_func()
    self.assertAllEqual(res, tf.function(gx_func)())
    self.assertAllEqual(res, tf.function(gx_func, jit_compile=True)())
    return res

  def test_limit_only(self):
    result = self._eval(gxtftests.Iota5)

    self.assertEqual(result.dtype, tf.int64)
    self.assertAllEqual(result, np.arange(5))

  def test_empty(self):
    result = self._eval(gxtftests.Iota0)

    self.assertEqual(result.dtype, tf.int64)
    self.assertAllEqual(result.shape, [0])

  def test_axis0(self):
    result = self._eval(gxtftests.IotaAxis0)

    self.assertEqual(result.dtype, tf.int64)
    self.assertAllEqual(
        result, np.broadcast_to(np.arange(4).reshape(4, 1), [4, 3])
    )

  def test_axis1(self):
    result = self._eval(gxtftests.IotaAxis1)

    self.assertEqual(result.dtype, tf.int64)
    self.assertAllEqual(
        result, np.broadcast_to(np.arange(3).reshape(1, 3), [4, 3])
    )

  def test_unsigned_1d(self):
    for np_dtype, tf_dtype, gx_func in (
        (np.uint32, tf.uint32, gxtftests.IotaUint32),
        (np.uint64, tf.uint64, gxtftests.IotaUint64),
    ):
      with self.subTest(dtype=tf_dtype.name):
        result = self._eval(gx_func)
        self.assertEqual(result.dtype, tf_dtype)
        self.assertAllEqual(result, np.arange(5, dtype=np_dtype))

  def test_unsigned_empty(self):
    for tf_dtype, gx_func in (
        (tf.uint32, gxtftests.IotaUint32Empty),
        (tf.uint64, gxtftests.IotaUint64Empty),
    ):
      with self.subTest(dtype=tf_dtype.name):
        result = self._eval(gx_func)
        self.assertEqual(result.dtype, tf_dtype)
        self.assertAllEqual(result.shape, [0])

  def test_unsigned_multi_axis(self):
    cases = (
        (
            "uint32_axis0",
            tf.uint32,
            gxtftests.IotaUint32Axis0,
            np.broadcast_to(
                np.arange(4, dtype=np.uint32).reshape(4, 1), [4, 3]
            ),
        ),
        (
            "uint32_axis1",
            tf.uint32,
            gxtftests.IotaUint32Axis1,
            np.broadcast_to(
                np.arange(3, dtype=np.uint32).reshape(1, 3), [2, 3]
            ),
        ),
        (
            "uint64_axis0",
            tf.uint64,
            gxtftests.IotaUint64Axis0,
            np.broadcast_to(
                np.arange(4, dtype=np.uint64).reshape(4, 1), [4, 3]
            ),
        ),
        (
            "uint64_axis1",
            tf.uint64,
            gxtftests.IotaUint64Axis1,
            np.broadcast_to(
                np.arange(3, dtype=np.uint64).reshape(1, 3), [2, 3]
            ),
        ),
    )
    for name, tf_dtype, gx_func, expected in cases:
      with self.subTest(case=name):
        result = self._eval(gx_func)
        self.assertEqual(result.dtype, tf_dtype)
        self.assertAllEqual(result, expected)


if __name__ == "__main__":
  absltest.main()
