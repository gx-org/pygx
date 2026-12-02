"""Tests GX constant array indexing and range loops on TensorFlow tensors."""

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx import cgx
from google3.third_party.gxlang.pygx import dyngx
from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


class TfIndexTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def _eval(self, func, *args):
    eager_result = func(*args)
    graph_result = tf.function(func)(*args)
    xla_result = tf.function(func, jit_compile=True)(*args)
    if isinstance(eager_result, tuple):
      for eager_item, graph_item, xla_item in zip(
          eager_result, graph_result, xla_result, strict=True
      ):
        self.assertAllEqual(eager_item, graph_item)
        self.assertAllEqual(eager_item, xla_item)
    else:
      self.assertAllEqual(eager_result, graph_result)
      self.assertAllEqual(eager_result, xla_result)
    return eager_result

  def test_const_index_1d_and_2d(self):
    values_1d = tf.constant([10.0, 20.0, 30.0, 40.0], dtype=tf.float32)
    first, last = self._eval(gxtftests.IndexConst1D, values_1d)
    self.assertEqual(first.shape, ())
    self.assertAllEqual(first, np.float32(10.0))
    self.assertAllEqual(last, np.float32(40.0))

    values_2d = tf.constant(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=tf.float32
    )
    row, scalar = self._eval(gxtftests.IndexConst2D, values_2d)
    self.assertEqual(row.shape, (2,))
    self.assertEqual(scalar.shape, ())
    self.assertAllEqual(row, np.array([3.0, 4.0], dtype=np.float32))
    self.assertAllEqual(scalar, np.float32(6.0))

  def test_const_index_out_of_range_and_dynamic_shape(self):
    with self.assertRaisesRegex(RuntimeError, "out of range"):
      gxtftests.IndexConstGeneric(1, tf.constant([10.0], dtype=tf.float32))

    def index_dynamic(tensor):
      return gxtftests.IndexConstGeneric(tensor.shape.as_list()[0], tensor)

    signature = [tf.TensorSpec(shape=[None], dtype=tf.float32)]
    values = tf.constant([10.0, 20.0, 30.0], dtype=tf.float32)
    for compiled in (
        tf.function(index_dynamic, input_signature=signature),
        tf.function(index_dynamic, input_signature=signature, jit_compile=True),
    ):
      self.assertAllEqual(compiled(values), np.float32(20.0))

  def test_range_loops(self):
    values_1d = tf.constant([2, 3, 5, 7], dtype=tf.int32)
    self.assertAllEqual(
        self._eval(gxtftests.RangeSumIndex1D, values_1d), np.int32(17)
    )
    self.assertAllEqual(
        self._eval(gxtftests.RangeSumValue1D, values_1d), np.int32(17)
    )

    values_2d = tf.constant(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=tf.float32
    )
    row_sum = self._eval(gxtftests.RangeSum2D, values_2d)
    self.assertEqual(row_sum.shape, (2,))
    self.assertAllEqual(row_sum, np.array([9.0, 12.0], dtype=np.float32))

  def test_indexed_ir_types(self):
    runtime = gxtf.new_runtime()
    package = dyngx.build_package(
        runtime.device(0),
        "google3/third_party/gxlang/pygx/backends/tensorflow/tests/gxtftests",
    ).build()
    values = cgx.Value.from_object(
        tf.constant([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=tf.float32)
    )
    results = (
        package.find_function("IndexConst2D").run([values]).return_values()
    )
    self.assertEqual(str(results[0].get_type(package)), "[2]float32")
    self.assertEqual(str(results[1].get_type(package)), "float32")


if __name__ == "__main__":
  absltest.main()
