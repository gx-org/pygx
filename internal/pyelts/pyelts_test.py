import ctypes
import sys

import ml_dtypes
import numpy as np
import tensorflow as tf

from google3.testing.pybase import googletest
from google3.third_party.gxlang.pygx import cgx
from google3.third_party.gxlang.pygx import dyngx
from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf

_c_lib = ctypes.CDLL(None)
_c_lib.pygx_wrap_py_object.argtypes = [ctypes.c_void_p]
_c_lib.pygx_wrap_py_object.restype = ctypes.c_uint64


def _rank3(dtype_name: str, row0: str, row1: str) -> str:
  return f"[1][2][2]{dtype_name}{{\n\t{{\n\t\t{{{row0}}},\n\t\t{{{row1}}},\n\t}},\n}}"


class PyEltsHostArrayTest(googletest.TestCase):

  STRUCTS_PKG = "github.com/gx-org/pygx/tests/structs"

  def test_tf_tensors_all_dtypes_and_ranks(self):
    cases = [
        (
            "bool",
            tf.bool,
            True,
            "bool(true)",
            [True, False],
            "[2]bool{true, false}",
            [[[True, False], [False, True]]],
            _rank3("bool", "true, false", "false, true"),
        ),
        (
            "bfloat16",
            tf.bfloat16,
            42,
            "bfloat16(42)",
            [1.0, 2.5],
            "[2]bfloat16{1, 2.5}",
            [[[1.0, -2.0], [0.5, 4.0]]],
            _rank3("bfloat16", "1, -2", "0.5, 4"),
        ),
        (
            "float32",
            tf.float32,
            1.5,
            "float32(1.5)",
            [1.0, 2.0],
            "[2]float32{1, 2}",
            [[[1.0, 2.5], [-3.0, 4.25]]],
            _rank3("float32", "1, 2.5", "-3, 4.25"),
        ),
        (
            "float64",
            tf.float64,
            -3.75,
            "float64(-3.75)",
            [1.25, -2.5],
            "[2]float64{1.25, -2.5}",
            [[[1.0, 2.0], [3.0, 4.0]]],
            _rank3("float64", "1, 2", "3, 4"),
        ),
        (
            "int32",
            tf.int32,
            -42,
            "int32(-42)",
            [-1, 2],
            "[2]int32{-1, 2}",
            [[[-1, 0], [1, 2]]],
            _rank3("int32", "-1, 0", "1, 2"),
        ),
        (
            "int64",
            tf.int64,
            -9223372036854775808,
            "int64(-9223372036854775808)",
            [10, -20],
            "[2]int64{10, -20}",
            [[[1, 2], [3, 4]]],
            _rank3("int64", "1, 2", "3, 4"),
        ),
        (
            "uint32",
            tf.uint32,
            4294967295,
            "uint32(4294967295)",
            [1, 2],
            "[2]uint32{1, 2}",
            [[[1, 2], [3, 4]]],
            _rank3("uint32", "1, 2", "3, 4"),
        ),
        (
            "uint64",
            tf.uint64,
            18446744073709551615,
            "uint64(18446744073709551615)",
            [1, 18446744073709551615],
            "[2]uint64{1, 18446744073709551615}",
            [[[1, 2], [3, 4]]],
            _rank3("uint64", "1, 2", "3, 4"),
        ),
    ]
    for name, tf_dtype, r0, want_r0, r1, want_r1, r3, want_r3 in cases:
      for rank, val, want in (
          (0, r0, want_r0),
          (1, r1, want_r1),
          (3, r3, want_r3),
      ):
        with self.subTest(dtype=name, rank=rank):
          tensor = tf.constant(val, dtype=tf_dtype)
          self.assertEqual(str(cgx.Value.from_object(tensor)), want)
    self.assertEqual(
        str(cgx.Value.from_object(tf.constant(False, dtype=tf.bool))),
        "bool(false)",
    )

  def test_numpy_arrays_and_scalars(self):
    cases = [
        ("bool_scalar", np.bool_(True), "bool(true)"),
        ("bfloat16_scalar", ml_dtypes.bfloat16(42), "bfloat16(42)"),
        (
            "uint64_scalar",
            np.uint64(18446744073709551615),
            "uint64(18446744073709551615)",
        ),
        (
            "bfloat16_rank1",
            np.array([1.0, 2.5], dtype=ml_dtypes.bfloat16),
            "[2]bfloat16{1, 2.5}",
        ),
        (
            "non_contiguous_transpose",
            np.arange(6, dtype=np.float32).reshape(2, 3).T,
            "[3][2]float32{\n\t{0, 3},\n\t{1, 4},\n\t{2, 5},\n}",
        ),
        (
            "zero_size_tensor",
            tf.zeros([0], dtype=tf.float32),
            "[0]float32{}",
        ),
    ]
    for name, obj, want in cases:
      with self.subTest(name=name):
        self.assertEqual(str(cgx.Value.from_object(obj)), want)

  def test_tensorflow_runtime_typed_elements(self):
    runtime = gxtf.new_runtime()
    dev = runtime.device(0)
    structs = dyngx.build_package(dev, self.STRUCTS_PKG)
    pkg = structs.build()

    composite = structs.NewComposite(np.int32(5))
    self.assertEqual(
        str(composite.value.get_field("Constant")), "[2]int32{1, 2}"
    )
    self.assertEqual(
        str(composite.value.get_field("Dynamic")), "[2]int32{8, 9}"
    )
    self.assertEqual(
        str(composite.Nested.value.get_field("B")), "[3]float32{5, 6, 7}"
    )
    self.assertEqual(str(composite.value.get_field("Items")), "[]int32{10, 5}")
    self.assertIsInstance(composite.Constant, tf.Tensor)
    np.testing.assert_array_equal(
        composite.Constant, np.array([1, 2], dtype=np.int32)
    )

    unnamed_fn = composite.value.get_type(pkg).find_method("UnnamedReceiver")
    unnamed_val = unnamed_fn.run_method(
        composite.value, [cgx.Value.from_int32(dev, 7)]
    ).return_values()[0]
    self.assertEqual(str(unnamed_val), "int32(7)")

    vec = structs.NewVec(np.int32(5))
    self.assertEqual(str(vec.value), "structs.Vec([2]int32{6, 7})")

  def test_fallback_to_pyobject(self):
    for name, obj in (
        ("dict", {"hello": [1, 2, 3]}),
        ("none", None),
        ("py_int", 42),
        ("tf_int8", tf.constant([1, 2], dtype=tf.int8)),
        ("tf_float16", tf.constant([1.0, 2.0], dtype=tf.float16)),
        ("tf_complex64", tf.constant([1.0 + 2.0j], dtype=tf.complex64)),
        ("tf_string", tf.constant("hi", dtype=tf.string)),
        ("dynamic_spec", tf.TensorSpec(shape=[None, 2], dtype=tf.float32)),
    ):
      with self.subTest(name=name):
        self.assertEqual(str(cgx.Value.from_object(obj)), "PyObject*")

    captured = []

    @tf.function
    def capture_symbolic(x):
      captured.append(str(cgx.Value.from_object(x)))
      return x

    capture_symbolic(tf.constant([1.0, 2.0], dtype=tf.float32))
    self.assertEqual(captured, ["PyObject*"])

    nil_val = cgx.Value(_c_lib.pygx_wrap_py_object(None))
    self.assertEqual(str(nil_val), "PyObject*")

  def test_refcount_stability(self):
    for obj in (
        tf.constant([1.0, 2.0], dtype=tf.float32),
        np.array([1.0, 2.0], dtype=np.float32),
    ):
      val = cgx.Value.from_object(obj)
      before = sys.getrefcount(obj)
      for _ in range(10):
        self.assertEqual(str(val), "[2]float32{1, 2}")
      self.assertEqual(sys.getrefcount(obj), before)


if __name__ == "__main__":
  googletest.main()
