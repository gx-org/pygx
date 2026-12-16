"""Test GX num.Identity with a TensorFlow backend."""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfIdentityTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _eval_modes(self, fn, *args):
    return [
        fn(*args),
        tf.function(fn)(*args),
        tf.function(fn, jit_compile=True)(*args),
    ]

  def test_scalars_and_arrays(self):
    cases = [
        (gxtftests.IdentityBFloat16, tf.constant(7.0, dtype=tf.bfloat16)),
        (gxtftests.IdentityFloat32, tf.constant(-2.5, dtype=tf.float32)),
        (gxtftests.IdentityFloat64, tf.constant(3.25, dtype=tf.float64)),
        (gxtftests.IdentityInt32, tf.constant(42, dtype=tf.int32)),
        (
            gxtftests.IdentityFloat32,
            tf.constant([1.0, -2.0, 3.5], dtype=tf.float32),
        ),
        (
            gxtftests.IdentityInt64,
            tf.constant([[1, 2], [3, 4]], dtype=tf.int64),
        ),
        (gxtftests.IdentityUint32, tf.constant([5, 6], dtype=tf.uint32)),
        (
            gxtftests.IdentityUint64,
            tf.constant([0, (1 << 63) + 7], dtype=tf.uint64),
        ),
    ]
    for gx_fn, x in cases:
      with self.subTest(dtype=x.dtype, shape=x.shape):
        for res in self._eval_modes(gx_fn, x):
          self.assertEqual(res.dtype, x.dtype)
          self.assertEqual(res.shape, x.shape)
          self.assertAllEqual(res, x)

  def test_gradient(self):
    def grad_fn(x):
      with tf.GradientTape() as tape:
        tape.watch(x)
        return tape.gradient(gxtftests.IdentityFloat32(x), x)

    x = tf.constant([1.5, -2.0, 4.0], dtype=tf.float32)
    expected = np.ones((3,), dtype=np.float32)
    for grad in self._eval_modes(grad_fn, x):
      self.assertAllClose(grad, expected)


if __name__ == "__main__":
  absltest.main()
