"""Tests GX control.While on the TensorFlow backend.

Eager execution evaluates runtime conditions on the host via ToHostArray(),
constant conditions via Engine.EvalCond (which also unrolls inside tf.function),
and symbolic or non-scalar conditions return a host-evaluation error.
"""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfWhileTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def test_constant_conditions(self):
    self.assertAllEqual(gxtftests.WhileConstCount(), np.int32(10))

    pow_state = gxtftests.WhileConstPow()
    self.assertAllEqual(pow_state.Count, np.int32(10))
    self.assertAllEqual(pow_state.Limit, np.int32(10))
    self.assertAllEqual(pow_state.Out, np.int32(1024))

    x = tf.constant([1.5, -2.0], dtype=tf.float32)
    expected = np.array([12.0, -16.0], dtype=np.float32)
    self.assertAllClose(gxtftests.WhileConstArray(x), expected)
    self.assertAllClose(tf.function(gxtftests.WhileConstArray)(x), expected)
    self.assertAllClose(
        tf.function(gxtftests.WhileConstArray, jit_compile=True)(x), expected
    )

  def test_eager_runtime_conditions(self):
    self.assertAllEqual(
        gxtftests.WhileCount(
            tf.constant(2, dtype=tf.int32), tf.constant(7, dtype=tf.int32)
        ),
        np.int32(7),
    )
    self.assertAllEqual(
        gxtftests.WhileCount(
            tf.constant(7, dtype=tf.int32), tf.constant(7, dtype=tf.int32)
        ),
        np.int32(7),
    )

    zero_state = gxtftests.WhilePow(
        tf.constant(0, dtype=tf.int32), tf.constant(3, dtype=tf.int32)
    )
    self.assertAllEqual(zero_state.Count, np.int32(0))
    self.assertAllEqual(zero_state.Limit, np.int32(0))
    self.assertAllEqual(zero_state.Out, np.int32(3))

    pow_state = gxtftests.WhilePow(
        tf.constant(5, dtype=tf.int32), tf.constant(3, dtype=tf.int32)
    )
    self.assertAllEqual(pow_state.Count, np.int32(5))
    self.assertAllEqual(pow_state.Limit, np.int32(5))
    self.assertAllEqual(pow_state.Out, np.int32(96))

    acc = gxtftests.WhileArrayAccum(
        tf.constant([1.0, -2.0], dtype=tf.float32),
        tf.constant([0.5, 3.0], dtype=tf.float32),
        tf.constant(4, dtype=tf.int32),
    )
    self.assertAllClose(acc, np.array([3.0, 10.0], dtype=np.float32))

    self.assertAllEqual(
        gxtftests.WhileNested(
            tf.constant(3, dtype=tf.int32), tf.constant(4, dtype=tf.int32)
        ),
        np.int32(150),
    )

  def test_eager_gradient(self):
    acc = tf.constant([1.0, 2.0], dtype=tf.float32)
    delta = tf.constant([0.5, -1.0], dtype=tf.float32)
    steps = tf.constant(4, dtype=tf.int32)
    with tf.GradientTape() as tape:
      tape.watch([acc, delta])
      out = tf.reduce_sum(gxtftests.WhileArrayAccum(acc, delta, steps))
    acc_grad, delta_grad = tape.gradient(out, [acc, delta])
    self.assertAllClose(acc_grad, np.array([1.0, 1.0], dtype=np.float32))
    self.assertAllClose(delta_grad, np.array([4.0, 4.0], dtype=np.float32))

  def test_symbolic_condition_error_in_tf_function(self):
    for jit_compile in (False, True):
      with self.subTest(jit_compile=jit_compile):
        fn = tf.function(gxtftests.WhileCount, jit_compile=jit_compile)
        with self.assertRaisesRegex(
            RuntimeError, "cannot evaluate control.While condition on the host"
        ):
          fn(tf.constant(0, dtype=tf.int32), tf.constant(5, dtype=tf.int32))

  def test_non_scalar_condition_error(self):
    with self.assertRaisesRegex(
        RuntimeError, "cannot evaluate control.While condition on the host"
    ):
      gxtftests.WhilePassThroughCond(tf.constant([True, False], dtype=tf.bool))


if __name__ == "__main__":
  absltest.main()
