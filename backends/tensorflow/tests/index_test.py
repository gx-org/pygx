"""Tests GX array indexing and range loops on TensorFlow tensors."""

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

  def test_runtime_index_1d_dtypes_and_clamping(self):
    values = tf.constant([10.0, 20.0, 30.0, 40.0], dtype=tf.float32)
    cases = [
        (gxtftests.IndexRuntime1D, tf.int64, -10, 10.0),
        (gxtftests.IndexRuntime1D, tf.int64, 0, 10.0),
        (gxtftests.IndexRuntime1D, tf.int64, 2, 30.0),
        (gxtftests.IndexRuntime1D, tf.int64, 99, 40.0),
        (gxtftests.IndexRuntime1DInt32, tf.int32, -5, 10.0),
        (gxtftests.IndexRuntime1DInt32, tf.int32, 1, 20.0),
        (gxtftests.IndexRuntime1DInt32, tf.int32, 100, 40.0),
        (gxtftests.IndexRuntime1DUint32, tf.uint32, 0, 10.0),
        (gxtftests.IndexRuntime1DUint32, tf.uint32, 2, 30.0),
        (gxtftests.IndexRuntime1DUint32, tf.uint32, 2**32 - 1, 40.0),
        (gxtftests.IndexRuntime1DUint64, tf.uint64, 0, 10.0),
        (gxtftests.IndexRuntime1DUint64, tf.uint64, 1, 20.0),
        (gxtftests.IndexRuntime1DUint64, tf.uint64, 2**64 - 1, 40.0),
    ]
    for gx_function, index_dtype, raw_index, expected in cases:
      with self.subTest(dtype=index_dtype.name, index=raw_index):
        result = self._eval(
            gx_function, values, tf.constant(raw_index, dtype=index_dtype)
        )
        self.assertEqual(result.shape, ())
        self.assertAllEqual(result, np.float32(expected))

  def test_runtime_index_2d_and_indirect(self):
    values_2d = tf.constant(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=tf.float32
    )
    for raw_row_index, raw_column_index, expected_row, expected_scalar in [
        (-5, 10, [1.0, 2.0], 2.0),
        (1, 0, [3.0, 4.0], 3.0),
        (99, -3, [5.0, 6.0], 5.0),
    ]:
      with self.subTest(row=raw_row_index, column=raw_column_index):
        row, scalar = self._eval(
            gxtftests.IndexRuntime2D,
            values_2d,
            tf.constant(raw_row_index, dtype=tf.int64),
            tf.constant(raw_column_index, dtype=tf.int64),
        )
        self.assertEqual(row.shape, (2,))
        self.assertEqual(scalar.shape, ())
        self.assertAllEqual(row, np.array(expected_row, dtype=np.float32))
        self.assertAllEqual(scalar, np.float32(expected_scalar))

    values_1d = tf.constant([10, 11, 12], dtype=tf.int64)
    indices = tf.constant([-1, 2, 5], dtype=tf.int64)
    first, second, third = self._eval(
        gxtftests.IndexRuntimeFromArray, values_1d, indices
    )
    self.assertAllEqual(first, np.int64(10))
    self.assertAllEqual(second, np.int64(12))
    self.assertAllEqual(third, np.int64(12))

  def test_runtime_index_3d(self):
    expected = np.arange(12, dtype=np.float32).reshape(2, 3, 2)
    values_3d = tf.constant(expected)
    for raw_index, expected_slice in [
        (-1, expected[0]),
        (0, expected[0]),
        (1, expected[1]),
        (5, expected[1]),
    ]:
      with self.subTest(index=raw_index):
        result = self._eval(
            gxtftests.IndexRuntime3D,
            values_3d,
            tf.constant(raw_index, dtype=tf.int64),
        )
        self.assertEqual(result.shape, (3, 2))
        self.assertAllEqual(result, expected_slice)

  def test_runtime_index_dynamic_and_empty_shapes(self):
    def index_dynamic(values, index):
      rows, columns = values.shape.as_list()
      return gxtftests.IndexRuntimeGeneric2D(rows, columns, values, index)

    signature = [
        tf.TensorSpec(shape=[None, None], dtype=tf.float32),
        tf.TensorSpec(shape=(), dtype=tf.int64),
    ]
    matrix_a = tf.constant(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=tf.float32
    )
    matrix_b = tf.constant(
        [[10.0, 20.0, 30.0, 40.0], [50.0, 60.0, 70.0, 80.0]],
        dtype=tf.float32,
    )
    for compiled in (
        tf.function(index_dynamic, input_signature=signature),
        tf.function(index_dynamic, input_signature=signature, jit_compile=True),
    ):
      self.assertAllEqual(
          compiled(matrix_a, tf.constant(99, dtype=tf.int64)),
          np.array([5.0, 6.0], dtype=np.float32),
      )
      self.assertAllEqual(
          compiled(matrix_b, tf.constant(-2, dtype=tf.int64)),
          np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32),
      )

    empty_row = self._eval(
        lambda values, index: gxtftests.IndexRuntimeGeneric2D(
            values.shape[0], values.shape[1], values, index
        ),
        tf.zeros((3, 0), dtype=tf.float32),
        tf.constant(5, dtype=tf.int64),
    )
    self.assertEqual(empty_row.shape, (0,))

  def test_runtime_index_gradients(self):
    values = tf.constant([10.0, 20.0, 30.0, 40.0], dtype=tf.float32)
    for raw_index, expected_value, expected_gradient in [
        (-5, 10.0, [1.0, 0.0, 0.0, 0.0]),
        (2, 30.0, [0.0, 0.0, 1.0, 0.0]),
        (99, 40.0, [0.0, 0.0, 0.0, 1.0]),
    ]:
      index = tf.constant(raw_index, dtype=tf.int64)
      for evaluate in (
          gxtftests.IndexRuntime1D,
          tf.function(gxtftests.IndexRuntime1D),
          tf.function(gxtftests.IndexRuntime1D, jit_compile=True),
      ):
        with tf.GradientTape() as tape:
          tape.watch(values)
          indexed = evaluate(values, index)
        self.assertEqual(indexed.shape, ())
        self.assertAllEqual(indexed, np.float32(expected_value))
        gradient = tf.convert_to_tensor(tape.gradient(indexed, values))
        self.assertAllEqual(
            gradient, np.array(expected_gradient, dtype=np.float32)
        )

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

    runtime_results = (
        package.find_function("IndexRuntime2D")
        .run([
            values,
            cgx.Value.from_object(tf.constant(1, dtype=tf.int64)),
            cgx.Value.from_object(tf.constant(0, dtype=tf.int64)),
        ])
        .return_values()
    )
    self.assertEqual(str(runtime_results[0].get_type(package)), "[2]float32")
    self.assertEqual(str(runtime_results[1].get_type(package)), "float32")

    values_3d = cgx.Value.from_object(
        tf.constant(np.arange(12, dtype=np.float32).reshape(2, 3, 2))
    )
    runtime_3d_results = (
        package.find_function("IndexRuntime3D")
        .run([values_3d, cgx.Value.from_object(tf.constant(1, dtype=tf.int64))])
        .return_values()
    )
    self.assertEqual(
        str(runtime_3d_results[0].get_type(package)), "[3][2]float32"
    )


if __name__ == "__main__":
  absltest.main()
