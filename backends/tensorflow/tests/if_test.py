"""Tests GX control.If on the TensorFlow backend.

Eager execution evaluates runtime conditions on the host via ToAtom(),
constant conditions via constants.ConvertOk (which also evaluates inside
tf.function), and symbolic or non-scalar conditions return a host-evaluation
error.
"""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfIfTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def test_constant_conditions(self):
    true_value, false_value = gxtftests.IfConstScalar()
    self.assertAllEqual(true_value, np.int32(7))
    self.assertAllEqual(false_value, np.int32(9))

    values = tf.constant([1.5, -2.0], dtype=tf.float32)
    expected = np.array([3.0, -4.0], dtype=np.float32)
    self.assertAllClose(gxtftests.IfConstArray(values), expected)
    self.assertAllClose(tf.function(gxtftests.IfConstArray)(values), expected)
    self.assertAllClose(
        tf.function(gxtftests.IfConstArray, jit_compile=True)(values), expected
    )

    self.assertAllEqual(
        gxtftests.IfConstShortCircuit(tf.constant(False, dtype=tf.bool)),
        np.int32(42),
    )
    self.assertAllEqual(
        tf.function(gxtftests.IfConstShortCircuit)(
            tf.constant(False, dtype=tf.bool)
        ),
        np.int32(42),
    )
    self.assertAllEqual(
        tf.function(gxtftests.IfConstShortCircuit, jit_compile=True)(
            tf.constant(False, dtype=tf.bool)
        ),
        np.int32(42),
    )

  def test_eager_runtime_conditions(self):
    for predicate in (True, tf.constant(True, dtype=tf.bool)):
      self.assertAllEqual(gxtftests.IfScalar(predicate), np.int32(11))
    for predicate in (False, tf.constant(False, dtype=tf.bool)):
      self.assertAllEqual(gxtftests.IfScalar(predicate), np.int32(22))

    values = tf.constant([1.5, -2.0], dtype=tf.float32)
    true_count, true_array = gxtftests.IfMultiReturn(
        tf.constant(True, dtype=tf.bool), values
    )
    self.assertAllEqual(true_count, np.int32(10))
    self.assertAllClose(true_array, np.array([3.0, -4.0], dtype=np.float32))
    false_count, false_array = gxtftests.IfMultiReturn(
        tf.constant(False, dtype=tf.bool), values
    )
    self.assertAllEqual(false_count, np.int32(20))
    self.assertAllClose(false_array, np.array([2.5, -1.0], dtype=np.float32))

    true_result = gxtftests.IfStruct(tf.constant(True, dtype=tf.bool), values)
    self.assertAllEqual(true_result.Count, np.int32(1))
    self.assertAllClose(
        true_result.Values, np.array([3.0, -4.0], dtype=np.float32)
    )
    false_result = gxtftests.IfStruct(tf.constant(False, dtype=tf.bool), values)
    self.assertAllEqual(false_result.Count, np.int32(2))
    self.assertAllClose(
        false_result.Values, np.array([2.5, -1.0], dtype=np.float32)
    )

    larger_pair = tf.constant([1.0, 5.0], dtype=tf.float32)
    smaller_pair = tf.constant([2.0, 2.0], dtype=tf.float32)
    self.assertAllClose(
        gxtftests.IfComputedPredicate(larger_pair, smaller_pair),
        np.array([1.0, 5.0], dtype=np.float32),
    )
    self.assertAllClose(
        gxtftests.IfComputedPredicate(smaller_pair, larger_pair),
        np.array([1.0, 5.0], dtype=np.float32),
    )

    self.assertAllEqual(
        gxtftests.IfNested(
            tf.constant(True, dtype=tf.bool),
            tf.constant(False, dtype=tf.bool),
            tf.constant(10, dtype=tf.int32),
        ),
        np.int32(12),
    )
    self.assertAllEqual(
        gxtftests.IfNested(
            tf.constant(False, dtype=tf.bool),
            tf.constant(True, dtype=tf.bool),
            tf.constant(10, dtype=tf.int32),
        ),
        np.int32(13),
    )

    self.assertAllEqual(
        gxtftests.IfWithWhile(tf.constant(5, dtype=tf.int32)), np.int32(32)
    )

    non_scalar_predicate = tf.constant([True, False], dtype=tf.bool)
    self.assertAllEqual(
        gxtftests.IfShortCircuit(
            tf.constant(True, dtype=tf.bool), non_scalar_predicate
        ),
        np.int32(42),
    )
    with self.assertRaisesRegex(
        RuntimeError, "cannot evaluate control.If condition on the host"
    ):
      gxtftests.IfShortCircuit(
          tf.constant(False, dtype=tf.bool), non_scalar_predicate
      )

    self.assertAllEqual(
        gxtftests.IfSlice(tf.constant(True, dtype=tf.bool)),
        [np.int32(1), np.int32(2), np.int32(3)],
    )
    self.assertAllEqual(
        gxtftests.IfSlice(tf.constant(False, dtype=tf.bool)),
        [np.int32(4), np.int32(5)],
    )

    self.assertAllClose(
        gxtftests.IfNamedScalar(
            tf.constant(True, dtype=tf.bool), tf.constant(4.0, dtype=tf.float32)
        ),
        np.float32(10.0),
    )
    self.assertAllClose(
        gxtftests.IfNamedScalar(
            tf.constant(False, dtype=tf.bool),
            tf.constant(4.0, dtype=tf.float32),
        ),
        np.float32(2.0),
    )

    self.assertAllClose(
        gxtftests.IfGeneric(
            values.shape[0], tf.constant(False, dtype=tf.bool), values
        ),
        np.array([2.5, -1.0], dtype=np.float32),
    )

  def test_eager_gradient(self):
    left = tf.constant([1.0, 2.0], dtype=tf.float32)
    right = tf.constant([3.0, 4.0], dtype=tf.float32)

    for predicate, expected_left_gradient, expected_right_gradient in (
        (True, [2.0, 2.0], [1.0, 1.0]),
        (False, [1.0, 1.0], [3.0, 3.0]),
    ):
      with self.subTest(predicate=predicate):
        with tf.GradientTape() as tape:
          tape.watch([left, right])
          output = tf.reduce_sum(
              gxtftests.IfSelectArray(
                  tf.constant(predicate, dtype=tf.bool), left, right
              )
          )
        left_gradient, right_gradient = tape.gradient(output, [left, right])
        self.assertAllClose(
            left_gradient, np.array(expected_left_gradient, dtype=np.float32)
        )
        self.assertAllClose(
            right_gradient, np.array(expected_right_gradient, dtype=np.float32)
        )

    def constant_gradient(values):
      with tf.GradientTape() as tape:
        tape.watch(values)
        output = tf.reduce_sum(gxtftests.IfConstArray(values))
      return tape.gradient(output, values)

    for runner in (
        constant_gradient,
        tf.function(constant_gradient),
        tf.function(constant_gradient, jit_compile=True),
    ):
      self.assertAllClose(runner(left), np.array([2.0, 2.0], dtype=np.float32))

  def test_symbolic_condition_error_in_tf_function(self):
    for jit_compile in (False, True):
      with self.subTest(jit_compile=jit_compile):
        traced_scalar = tf.function(gxtftests.IfScalar, jit_compile=jit_compile)
        with self.assertRaisesRegex(
            RuntimeError, "cannot evaluate control.If condition on the host"
        ):
          traced_scalar(tf.constant(True, dtype=tf.bool))

        traced_computed = tf.function(
            gxtftests.IfComputedPredicate, jit_compile=jit_compile
        )
        with self.assertRaisesRegex(
            RuntimeError, "cannot evaluate control.If condition on the host"
        ):
          traced_computed(
              tf.constant([1.0, 5.0], dtype=tf.float32),
              tf.constant([2.0, 2.0], dtype=tf.float32),
          )

  def test_non_scalar_condition_error(self):
    with self.assertRaisesRegex(
        RuntimeError, "cannot evaluate control.If condition on the host"
    ):
      gxtftests.IfScalar(tf.constant([True, False], dtype=tf.bool))


if __name__ == "__main__":
  absltest.main()
