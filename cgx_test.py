# Copyright 2024 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import ctypes
import gc
import importlib
import sys
from unittest import mock

import numpy as np

from absl.testing import absltest
from pygx import cgx
from pygx.testing import pygxtesting


class _CgxRuntimeNewResult(ctypes.Structure):
  """Mirrors struct cgx_runtime_new_result defined in cgx.h."""

  _fields_ = [
      ("runtime", ctypes.c_uint64),
      ("error", ctypes.c_uint64),
  ]


class _CgxDeviceGetResult(ctypes.Structure):
  """Mirrors struct cgx_device_get_result defined in cgx.go."""

  _fields_ = [
      ("device", ctypes.c_uint64),
      ("error", ctypes.c_uint64),
  ]


# The cgx C API and pygxtestdeps_graph_runtime (exported by
# github.com/gx-org/pygx/testing/pygxtestdeps) are linked into the binary.
_c_lib = ctypes.CDLL(None)

_c_lib.cgx_release_reference.argtypes = [ctypes.c_uint64]
_c_lib.cgx_release_reference.restype = ctypes.c_size_t

_c_lib.cgx_device_get.argtypes = [ctypes.c_uint64, ctypes.c_int64]
_c_lib.cgx_device_get.restype = _CgxDeviceGetResult

_c_lib.pygxtestdeps_graph_runtime.argtypes = []
_c_lib.pygxtestdeps_graph_runtime.restype = _CgxRuntimeNewResult

_c_lib.pygx_wrap_py_object.argtypes = [ctypes.c_void_p]
_c_lib.pygx_wrap_py_object.restype = ctypes.c_uint64


class CgxTest(absltest.TestCase):
  BASIC_PACKAGE = "github.com/gx-org/gx/tests/bindings/basic"
  GENERICS_PACKAGE = (
      "github.com/gx-org/gx/tests/bindings/generics"
  )
  PARAMETERS_PACKAGE = (
      "github.com/gx-org/gx/tests/bindings/parameters"
  )
  PKGVARS_PACKAGE = (
      "github.com/gx-org/gx/tests/bindings/pkgvars"
  )
  STRUCTS_PACKAGE = "github.com/gx-org/pygx/tests/structs"
  TRACE_PACKAGE = "github.com/gx-org/pygx/tests/trace"
  UNEXPORTED_PACKAGE = (
      "github.com/gx-org/gx/tests/bindings/unexported"
  )

  def _new_runtime_handle(self) -> int:
    """Returns a new raw cgx_runtime handle obtained with ctypes."""
    result = _c_lib.pygxtestdeps_graph_runtime()
    self.assertEqual(result.error, 0)
    return result.runtime

  def testRuntime_FromHandle(self):
    handle = self._new_runtime_handle()
    runtime = cgx.Runtime(handle)
    self.assertEqual(runtime.handle, handle)
    device = runtime.get_device(0)
    data = np.array([4.2, 42], dtype=np.float32)
    np.testing.assert_array_equal(
        cgx.Value.from_ndarray(device, data).to_ndarray(), data
    )

  def testRuntime_FinalizedWithItsDevices(self):
    gc.collect()
    handle_count = cgx.handle_count()
    runtime = cgx.Runtime(self._new_runtime_handle())
    device = runtime.get_device(0)
    # Device of the runtime which does not keep the runtime alive.
    result = _c_lib.cgx_device_get(runtime.handle, 0)
    self.assertEqual(result.error, 0)
    detached_device = cgx.Device(result.device)
    data = np.array([4.2, 42], dtype=np.float32)

    del runtime

    # The device keeps the runtime alive: values can be sent to the device.
    np.testing.assert_array_equal(
        cgx.Value.from_ndarray(detached_device, data).to_ndarray(), data
    )

    del device

    # The backend has been finalized: values cannot be sent to the device.
    with self.assertRaises(RuntimeError):
      cgx.Value.from_ndarray(detached_device, data)
    del detached_device
    gc.collect()
    self.assertEqual(cgx.handle_count(), handle_count)

  def testRuntime_FromZeroHandle(self):
    with self.assertRaisesRegex(ValueError, "invalid GX runtime handle"):
      cgx.Runtime(0)

  def testRuntime_FromReleasedHandle(self):
    handle = self._new_runtime_handle()
    _c_lib.cgx_release_reference(handle)
    with self.assertRaisesRegex(ValueError, "invalid GX runtime handle"):
      cgx.Runtime(handle)

  def testRuntime_FromShapeHandle(self):
    shape = cgx.Shape.new(cgx.Kind.CGX_FLOAT32, ())
    with self.assertRaisesRegex(ValueError, "invalid GX runtime handle"):
      cgx.Runtime(shape.handle)

  def testGetDevice(self):
    runtime = pygxtesting.new_graph_runtime()
    dev = runtime.get_device(0)
    self.assertNotEqual(dev.handle, 0)
    runtime.device(0)

  def testLoadPackage(self):
    runtime = pygxtesting.new_graph_runtime()
    pkg = runtime.load(self.BASIC_PACKAGE)
    self.assertEqual(pkg.name(), "basic")
    self.assertEqual(pkg.fullname(), self.BASIC_PACKAGE)

  def testBuildPackage_NotFound(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    with self.assertRaisesRegex(RuntimeError, "gx/fake"):
      device.build_package("gx/fake")
    with self.assertRaisesRegex(cgx.Error, "gx/fake"):
      device.build("gx/fake")
    self.assertEqual(str(cgx.Error(" \ta\tb\n")), "a  b")

  def testPackage_ListInterfaces(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.BASIC_PACKAGE)
    self.assertEqual(package.ir().name(), "basic")
    ifaces = package.list_interfaces()
    wants = [
        "Empty",
        "Basic",
    ]
    self.assertLen(ifaces, len(wants))
    for i, vr in enumerate(ifaces):
      self.assertEqual(vr.name(), wants[i])

  def testPackage_ListStaticVars(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.PKGVARS_PACKAGE)
    staticvars = package.list_static_vars()
    wants = [
        "Var1",
        "Size",
    ]
    self.assertLen(staticvars, len(wants))
    for i, vr in enumerate(staticvars):
      self.assertEqual(vr.name(), wants[i])

  def testFindStaticVar(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.PKGVARS_PACKAGE)
    self.assertTrue(package.has_static_var("Var1"))
    static_var = package.find_static_var("Var1")
    self.assertEqual(static_var.name(), "Var1")

  def testFindStaticVar_NotFound(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.PKGVARS_PACKAGE)
    self.assertFalse(package.has_static_var("Fake"))
    with self.assertRaises(RuntimeError):
      package.find_static_var("Fake")

  def testSetStaticVar(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.PKGVARS_PACKAGE)
    static_var = package.find_static_var("Var1")
    static_var.set_value(42)
    function = package.find_function("ReturnVar1")
    result = function.run([])
    values = result.return_values()
    self.assertEqual(values[0].int32_value(), 42)

  def testPackage_ListFunctions(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.BASIC_PACKAGE)
    funcs = package.list_functions()
    wants = [
        "ReturnFloat32",
        "ReturnArrayFloat32",
        "ReturnMultiple",
        "New",
        "AddPrivate",
    ]
    self.assertLen(funcs, len(wants))
    for i, fn in enumerate(funcs):
      self.assertEqual(fn.name(), wants[i])

  def testFindFunction(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.BASIC_PACKAGE)
    self.assertTrue(package.has_function("ReturnArrayFloat32"))
    function = package.find_function("ReturnArrayFloat32")
    self.assertEqual(function.name(), "ReturnArrayFloat32")
    self.assertEqual(
        function.doc(), "ReturnArrayFloat32 returns a float32 tensor.\n"
    )
    self.assertEqual(
        str(function),
        "func ReturnArrayFloat32() [2]float32 {\n\treturn [2]float32{4.2,"
        " 42}\n}",
    )
    self.assertEqual(function.num_params(), 0)

  def testFindFunction_Signature(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.PARAMETERS_PACKAGE)
    function = package.find_function("AddInt")
    signature = function.signature()
    self.assertLen(signature.parameters(), 2)
    self.assertEqual(signature.parameters()[0].name, "x")
    self.assertEqual(signature.parameters()[0].kind, cgx.Kind.CGX_INT64)
    self.assertEqual(signature.parameters()[1].name, "y")
    self.assertEqual(signature.parameters()[1].kind, cgx.Kind.CGX_INT64)
    self.assertLen(signature.results(), 1)
    self.assertEqual(signature.results()[0].name, "")
    self.assertEqual(signature.results()[0].kind, cgx.Kind.CGX_INT64)

  def testFindFunction_NotFound(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.BASIC_PACKAGE)
    self.assertFalse(package.has_function("Fake"))
    with self.assertRaises(RuntimeError):
      package.find_function("Fake")

  def testFindInterface_NotFound(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.BASIC_PACKAGE)
    with self.assertRaises(RuntimeError):
      package.find_interface("Complicated")

  def testRunFunction_ReturnFloat32(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.BASIC_PACKAGE)
    function = package.find_function("ReturnFloat32")
    result = function.run([])

    values = result.return_values()
    self.assertLen(values, 1)
    self.assertEqual(values[0].kind(), cgx.Kind.CGX_FLOAT32)
    self.assertAlmostEqual(values[0].float32_value(), 4.2, places=6)

  def testRunFunction_ReturnArrayFloat32(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.BASIC_PACKAGE)
    function = package.find_function("ReturnArrayFloat32")
    result = function.run([])

    values = result.return_values()
    self.assertLen(values, 1)
    self.assertEqual(values[0].kind(), cgx.Kind.CGX_ARRAY)
    self.assertEqual(str(values[0].get_type(package)), "[2]float32")
    self.assertEqual(
        str(values[0]),
        "DeviceArray{DeviceID: 0}: [2]float32{4.2, 42}",
    )

    shape = values[0].shape()
    self.assertEqual(shape.size(), 2)
    self.assertSequenceEqual(shape.axes(), [2])

    array = values[0].to_ndarray()
    self.assertTrue(array.flags.writeable)
    np.testing.assert_array_equal(array, np.array([4.2, 42], dtype=np.float32))

  def testRunFunction_ReturnMultiple(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.BASIC_PACKAGE)
    function = package.find_function("ReturnMultiple")
    result = function.run([])

    values = result.return_values()
    self.assertLen(values, 3)
    self.assertEqual(values[0].kind(), cgx.Kind.CGX_INT32)
    self.assertAlmostEqual(values[0].int32_value(), 0, places=6)
    self.assertEqual(values[1].kind(), cgx.Kind.CGX_FLOAT32)
    self.assertAlmostEqual(values[1].float32_value(), 1, places=6)
    self.assertEqual(values[2].kind(), cgx.Kind.CGX_FLOAT64)
    self.assertAlmostEqual(values[2].float64_value(), 2.71828, places=6)

  def testRunFunction_AddInt(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.PARAMETERS_PACKAGE)
    function = package.find_function("AddInt")
    self.assertEqual(function.num_params(), 2)
    self.assertEqual(function.param_dtype(0), cgx.Kind.CGX_INT64)
    self.assertEqual(function.param_dtype(1), cgx.Kind.CGX_INT64)
    result = function.run(
        [
            cgx.Value.from_int64(device, 100),
            cgx.Value.from_int64(device, 200),
        ],
    )

    values = result.return_values()
    self.assertLen(values, 1)
    self.assertEqual(values[0].kind(), cgx.Kind.CGX_INT64)
    self.assertEqual(values[0].int64_value(), 300)

  def testRunFunction_MissingParameters(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.PARAMETERS_PACKAGE)
    function = package.find_function("AddInt")
    with self.assertRaises(RuntimeError):
      function.run([])

  def testNewShape_Float32Array(self):
    shape = cgx.Shape.new(cgx.Kind.CGX_FLOAT32, (3, 4))
    self.assertEqual(shape.size(), 3 * 4)
    self.assertSequenceEqual(shape.axes(), (3, 4))
    self.assertEqual(shape.element_kind(), cgx.Kind.CGX_FLOAT32)

  def testNewValue_FromNdarray(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    data = np.array([4.2, 42], dtype=np.float32)
    value = cgx.Value.from_ndarray(device, data)

    shape = value.shape()
    self.assertEqual(shape.size(), 2)
    self.assertSequenceEqual(shape.axes(), [2])

    np.testing.assert_array_equal(value.to_ndarray(), data)

  def testRunMethod_AddPrivate(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.BASIC_PACKAGE)
    new_func = package.find_function("New")
    new_result = new_func.run([]).return_values()
    basic_interface = new_result[0].get_type(package)
    self.assertIsNotNone(basic_interface)
    self.assertEqual(self.BASIC_PACKAGE, basic_interface.package_name())
    self.assertEqual("Basic", basic_interface.name())
    add_func = basic_interface.find_method("AddPrivate")
    add_result = add_func.run_method(new_result[0], []).return_values()
    self.assertEqual(add_result[0].int32_value(), 6)

  def testRunMethod_FindInterface(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.BASIC_PACKAGE)
    basic_interface = package.find_interface("Basic")
    new_func = package.find_function("New")
    new_result = new_func.run([]).return_values()
    self.assertIsNotNone(basic_interface)
    add_func = basic_interface.find_method("AddPrivate")
    add_result = add_func.run_method(new_result[0], []).return_values()
    self.assertEqual(add_result[0].int32_value(), 6)

  def testInterface_ListMethods(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.BASIC_PACKAGE)
    basic = package.find_interface("Basic")
    funcs = basic.list_methods()
    wants = ["Add", "AddPrivate", "SetFloat"]
    self.assertLen(funcs, len(wants))
    for i, fn in enumerate(funcs):
      self.assertEqual(fn.name(), wants[i])

  def testStruct_GetField(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.BASIC_PACKAGE)
    new_func = package.find_function("New")
    new_result = new_func.run([]).return_values()
    struct_value = new_result[0]
    self.assertIsNotNone(struct_value)
    value = struct_value.get_field("Int")
    self.assertEqual(value.kind(), cgx.Kind.CGX_INT32)
    self.assertEqual(value.int32_value(), 42)

  def testStruct_SetField(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.BASIC_PACKAGE)
    new_func = package.find_function("New")
    new_result = new_func.run([]).return_values()
    struct_value = new_result[0]
    self.assertIsNotNone(struct_value)
    struct_value.set_field("Int", cgx.Value.from_int32(device, 24))
    value = struct_value.get_field("Int")
    self.assertEqual(value.kind(), cgx.Kind.CGX_INT32)
    self.assertEqual(value.int32_value(), 24)

  def testStruct_ListFields(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.BASIC_PACKAGE)
    new_func = package.find_function("New")
    new_result = new_func.run([]).return_values()
    struct_value = new_result[0]
    self.assertIsNotNone(struct_value)
    fields = struct_value.get_type(package).list_fields()
    self.assertEqual(fields, ["Int", "Float", "Array"])

  def testUnexportedStructure(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.UNEXPORTED_PACKAGE)
    unexported_struct = package.find_function("New").run([]).return_values()[0]
    method_a = unexported_struct.get_type(package).find_method("A")
    got = method_a.run_method(unexported_struct, []).return_values()[0]
    self.assertEqual(got.float32_value(), 42)

  def testPyObjectWrapUnwrap(self):
    obj = {"hello": [1, 2, 3]}
    val = cgx.Value.from_object(obj)
    self.assertTrue(val.is_pyobject())
    self.assertEqual(val.kind(), cgx.Kind.CGX_UNKNOWN)
    before_refs = sys.getrefcount(obj)
    self.assertIs(val.unwrap_pyobject(), obj)
    self.assertEqual(sys.getrefcount(obj), before_refs)

  def testPyObjectWrapUnwrap_RepeatedUnwrapPreservesRefCount(self):
    obj = {"hello": [1, 2, 3]}
    val = cgx.Value.from_object(obj)
    before_refs = sys.getrefcount(obj)
    for _ in range(10):
      unwrapped = val.unwrap_pyobject()
      self.assertIs(unwrapped, obj)
      del unwrapped
    self.assertEqual(sys.getrefcount(obj), before_refs)

  def testPyObjectWrapUnwrap_OutlivesValue(self):
    obj = {"hello": [1, 2, 3]}
    val = cgx.Value.from_object(obj)
    unwrapped = val.unwrap_pyobject()
    del val, obj
    gc.collect()
    cgx.run_go_gc()
    self.assertEqual(unwrapped, {"hello": [1, 2, 3]})

  def testPyObjectUnwrap_NonObjectValue(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    val = cgx.Value.from_int64(device, 42)
    self.assertFalse(val.is_pyobject())
    with self.assertRaisesRegex(ValueError, "does not wrap a Python object"):
      val.unwrap_pyobject()

    package = device.build_package(self.BASIC_PACKAGE)
    struct_value = package.find_function("New").run([]).return_values()[0]
    self.assertFalse(struct_value.is_pyobject())
    with self.assertRaisesRegex(ValueError, "does not wrap a Python object"):
      struct_value.unwrap_pyobject()

  def testPyObjectUnwrap_InvalidHandle(self):
    zero = cgx.Value(0, owned=False)
    self.assertFalse(zero.is_pyobject())
    with self.assertRaisesRegex(ValueError, "does not wrap a Python object"):
      zero.unwrap_pyobject()
    val = cgx.Value.from_object({"hello": [1, 2, 3]})
    stale = cgx.Value(val.handle, owned=False)
    del val
    gc.collect()
    self.assertFalse(stale.is_pyobject())
    with self.assertRaisesRegex(ValueError, "does not wrap a Python object"):
      stale.unwrap_pyobject()

  def testPyObjectUnwrap_NilPyObject(self):
    val = cgx.Value(_c_lib.pygx_wrap_py_object(None))
    self.assertTrue(val.is_pyobject())
    with self.assertRaisesRegex(ValueError, "wrapped Python object is nil"):
      val.unwrap_pyobject()

  def testValueFromPyObj_UnknownKind(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    wrapped_int = cgx.value_from_pyobj(device, 42, cgx.Kind.CGX_UNKNOWN)
    self.assertEqual(wrapped_int.unwrap_pyobject(), 42)
    wrapped_none = cgx.value_from_pyobj(device, None, cgx.Kind.CGX_UNKNOWN)
    self.assertIsNone(wrapped_none.unwrap_pyobject())

  def testValueFromPyObj_NoneAsDynamicDim(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    none_int = cgx.value_from_pyobj(device, None, cgx.Kind.CGX_INT)
    self.assertEqual(none_int.int64_value(), -1)
    none_list = cgx.value_from_pyobj(device, [None, 4], cgx.Kind.CGX_INT)
    np.testing.assert_array_equal(none_list.to_ndarray(), np.array([-1, 4]))

  def testStaticBuilder(self):
    bld = cgx.static_builder()
    self.assertNotEqual(bld.handle, 0)

  def testTraceCallback(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.TRACE_PACKAGE)
    fn = package.find_function("TraceInt")
    message_from_trace = None
    value_from_trace = None

    def trace(*args):
      nonlocal message_from_trace, value_from_trace
      message_from_trace = args[0]
      value_from_trace = args[1].to_host()

    cgx.set_trace_callback(trace)
    try:
      fn.run([cgx.Value.from_int64(device, 42)])
    finally:
      importlib.reload(cgx)

    self.assertEqual(message_from_trace, "hello")
    self.assertEqual(value_from_trace, 42)

    with mock.patch("builtins.print") as mock_print:
      fn.run([cgx.Value.from_int64(device, 42)])
    self.assertEqual(mock_print.call_count, 2)

  def testValueGet_Errors(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.BASIC_PACKAGE)
    gc.collect()
    before = cgx.handle_count()

    struct_value = package.find_function("New").run([]).return_values()[0]
    with self.assertRaisesRegex(
        RuntimeError,
        r"cannot convert \*elements\.NamedType to \*hostio\.DeviceArray",
    ):
      struct_value.int32_value()

    py_value = cgx.Value.from_object({"hello": 1})
    with self.assertRaisesRegex(RuntimeError, "cannot convert"):
      py_value.int32_value()

    f32_value = cgx.Value.from_float32(device, 4.2)
    with self.assertRaisesRegex(RuntimeError, "want scalar of type Int32"):
      f32_value.int32_value()

    arr_value = cgx.Value.from_ndarray(
        device, np.array([1.0, 2.0], dtype=np.float32)
    )
    with self.assertRaisesRegex(RuntimeError, "want scalar of type Float32"):
      arr_value.float32_value()

    del struct_value, py_value, f32_value, arr_value
    gc.collect()
    self.assertEqual(cgx.handle_count(), before)

  def testHandleRelease(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    gc.collect()
    before = cgx.handle_count()
    for _ in range(20):
      v = cgx.Value.from_float32(device, 1.25)
      _ = v.float32_value()
    arr_val = cgx.Value.from_ndarray(
        device, np.array([1.0, 2.0], dtype=np.float32)
    )
    arr = arr_val.to_ndarray()
    with self.assertRaises(RuntimeError):
      device.build_package("gx/fake")
    del v, arr, arr_val
    gc.collect()
    after = cgx.handle_count()
    self.assertEqual(before, after)

  def testSliceElements(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.STRUCTS_PACKAGE)
    gc.collect()
    before = cgx.handle_count()

    empty_val = package.find_function("EmptySlice").run([]).return_values()[0]
    self.assertEqual(empty_val.kind(), cgx.Kind.CGX_SLICE)
    self.assertEqual(empty_val.slice_elements(), [])
    self.assertEqual(
        cgx.python_value_from_gx_value(device, package, empty_val), []
    )

    five = cgx.Value.from_int32(device, 5)
    composite_val = (
        package.find_function("NewComposite").run([five]).return_values()[0]
    )
    items_val = composite_val.get_field("Items")
    self.assertEqual(items_val.kind(), cgx.Kind.CGX_SLICE)
    self.assertEqual(
        [el.int32_value() for el in items_val.slice_elements()], [10, 5]
    )
    py_items = cgx.python_value_from_gx_value(device, package, items_val)
    self.assertIsInstance(py_items, list)
    assert isinstance(py_items, list)
    self.assertEqual([el.to_host() for el in py_items], [10, 5])

    nested_val = (
        package.find_function("NestedSlice").run([five]).return_values()[0]
    )
    self.assertEqual(nested_val.kind(), cgx.Kind.CGX_SLICE)
    for dev_arg, pkg_arg in ((device, package), (None, None)):
      py_nested = cgx.python_value_from_gx_value(dev_arg, pkg_arg, nested_val)
      self.assertIsInstance(py_nested, list)
      assert isinstance(py_nested, list)
      self.assertEqual(
          [[el.to_host() for el in sub] for sub in py_nested],
          [[1, 2], [], [5]],
      )

    one = cgx.Value.from_int32(device, 1)
    structs_val = (
        package.find_function("SliceOfStructs").run([one]).return_values()[0]
    )
    self.assertEqual(structs_val.kind(), cgx.Kind.CGX_SLICE)
    py_structs = cgx.python_value_from_gx_value(device, package, structs_val)
    self.assertIsInstance(py_structs, list)
    assert isinstance(py_structs, list)
    self.assertLen(py_structs, 2)
    self.assertIsInstance(py_structs[0], cgx.Interface)
    self.assertEqual(py_structs[0].interface.name(), "SB")
    np.testing.assert_array_equal(
        py_structs[1].receiver.get_field("B").to_ndarray(),
        np.array([5.0, 6.0, 7.0], dtype=np.float32),
    )
    py_structs_raw = cgx.python_value_from_gx_value(None, None, structs_val)
    self.assertIsInstance(py_structs_raw, list)
    assert isinstance(py_structs_raw, list)
    self.assertLen(py_structs_raw, 2)
    self.assertIsInstance(py_structs_raw[0], cgx.Value)
    self.assertEqual(py_structs_raw[0].kind(), cgx.Kind.CGX_STRUCT)

    del empty_val, five, composite_val, items_val, py_items
    del nested_val, py_nested, one, structs_val, py_structs, py_structs_raw
    gc.collect()
    self.assertEqual(cgx.handle_count(), before)

  def testSliceElements_Errors(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    gc.collect()
    before = cgx.handle_count()

    with self.assertRaisesRegex(RuntimeError, "invalid handle 0"):
      cgx.Value(0, owned=False).slice_elements()

    released = cgx.Value.from_int64(device, 7)
    stale = cgx.Value(released.handle, owned=False)
    del released
    gc.collect()
    with self.assertRaisesRegex(RuntimeError, "invalid handle"):
      stale.slice_elements()

    int_val = cgx.Value.from_int64(device, 42)
    with self.assertRaisesRegex(RuntimeError, "cannot convert"):
      int_val.slice_elements()

    py_val = cgx.Value.from_object([1, 2])
    with self.assertRaisesRegex(RuntimeError, "cannot convert"):
      py_val.slice_elements()

    del int_val, py_val
    gc.collect()
    self.assertEqual(cgx.handle_count(), before)

  def testGenericStruct_MetadataAndMethods(self):
    runtime = pygxtesting.new_graph_runtime()
    device = runtime.get_device(0)
    package = device.build_package(self.GENERICS_PACKAGE)
    gc.collect()
    before = cgx.handle_count()

    new_st_vec = package.find_function("NewStVec")
    size_3 = cgx.Value.from_int64(device, 3)
    init_vec = cgx.Value.from_ndarray(device, np.array([1, 2, 3], np.float32))
    st_vec = new_st_vec.run([size_3, init_vec]).return_values()[0]
    st_vec_type = st_vec.get_type(package)
    self.assertEqual(st_vec_type.package_name(), self.GENERICS_PACKAGE)
    self.assertEqual(st_vec_type.name(), "StVec")
    self.assertEqual(str(st_vec_type), "generics.StVec[3]")
    self.assertEqual(st_vec_type.list_fields(), ["Val"])
    st_vec_methods = [fn.name() for fn in st_vec_type.list_methods()]
    self.assertEqual(st_vec_methods, ["Scaled", "ScaleByFirst"])

    scaled_fn = st_vec_type.find_method("Scaled")
    self.assertEqual(scaled_fn.num_params(), 1)
    self.assertEqual(scaled_fn.param_dtype(0), cgx.Kind.CGX_FLOAT32)
    two_f32 = cgx.Value.from_float32(device, 2.0)
    got_scaled = scaled_fn.run_method(st_vec, [two_f32]).return_values()[0]
    np.testing.assert_array_equal(got_scaled.to_ndarray(), [2, 4, 6])

    scale_by_first = st_vec_type.find_method("ScaleByFirst")
    self.assertEqual(scale_by_first.num_params(), 2)
    self.assertEqual(scale_by_first.param_dtype(0), cgx.Kind.CGX_INT)
    self.assertEqual(scale_by_first.param_dtype(1), cgx.Kind.CGX_FLOAT32)
    two = cgx.Value.from_int64(device, 2)
    scale_vec = cgx.Value.from_ndarray(device, np.array([3, 9], np.float32))
    spec_fn = scale_by_first.spec(two)
    infer_fn = scale_by_first.infer([scale_vec])
    got_direct = scale_by_first.run_method(
        st_vec, [two, scale_vec]
    ).return_values()[0]
    got_spec = spec_fn.run_method(st_vec, [scale_vec]).return_values()[0]
    got_infer = infer_fn.run_method(st_vec, [scale_vec]).return_values()[0]
    np.testing.assert_array_equal(got_direct.to_ndarray(), [3, 6, 9])
    np.testing.assert_array_equal(got_spec.to_ndarray(), [3, 6, 9])
    np.testing.assert_array_equal(got_infer.to_ndarray(), [3, 6, 9])

    pair_val = package.find_function("NewVecPairF32").run([]).return_values()[0]
    pair_type = pair_val.get_type(package)
    self.assertEqual(pair_type.package_name(), self.GENERICS_PACKAGE)
    self.assertEqual(pair_type.name(), "VecPair")
    self.assertEqual(str(pair_type), "generics.VecPair[float32, 2]")
    self.assertEqual(pair_type.list_fields(), ["First", "Second"])
    self.assertEqual([fn.name() for fn in pair_type.list_methods()], ["Add"])
    add_fn = pair_type.find_method("Add")
    self.assertEqual(add_fn.num_params(), 1)
    self.assertEqual(add_fn.param_dtype(0), cgx.Kind.CGX_FLOAT32)
    x_arg = cgx.value_from_pyobj(device, [10.0, 20.0], add_fn.param_dtype(0))
    got_pair = add_fn.run_method(pair_val, [x_arg]).return_values()[0]
    np.testing.assert_array_equal(got_pair.to_ndarray(), [14, 26])

    pkg_st_vec = package.find_interface("StVec")
    self.assertEqual(pkg_st_vec.package_name(), self.GENERICS_PACKAGE)
    self.assertEqual(pkg_st_vec.name(), "StVec")
    self.assertEqual(str(pkg_st_vec), "generics.StVec")
    self.assertEqual(pkg_st_vec.list_fields(), ["Val"])
    pkg_scale_by_first = pkg_st_vec.find_method("ScaleByFirst")
    self.assertEqual(pkg_scale_by_first.num_params(), 2)
    self.assertEqual(pkg_scale_by_first.param_dtype(0), cgx.Kind.CGX_INT)
    self.assertEqual(pkg_scale_by_first.param_dtype(1), cgx.Kind.CGX_FLOAT32)

    pkg_pair = package.find_interface("VecPair")
    self.assertEqual(str(pkg_pair), "generics.VecPair")
    self.assertEqual([fn.name() for fn in pkg_pair.list_methods()], ["Add"])
    pkg_pair_add = pkg_pair.find_method("Add")
    self.assertEqual(pkg_pair_add.num_params(), 1)
    self.assertEqual(pkg_pair_add.param_dtype(0), cgx.Kind.CGX_INTERFACE)

    for method, recv, run_args, spec_arg, infer_arg in (
        (pkg_scale_by_first, st_vec, [two, scale_vec], two, scale_vec),
        (pkg_pair_add, pair_val, [scale_vec], two, scale_vec),
    ):
      with self.assertRaisesRegex(RuntimeError, "unspecialised type"):
        method.spec(spec_arg)
      with self.assertRaisesRegex(RuntimeError, "unspecialised type"):
        method.infer([infer_arg])
      with self.assertRaisesRegex(RuntimeError, "unspecialised type"):
        method.run_method(recv, run_args)

    del method, recv, run_args, spec_arg, infer_arg, new_st_vec, size_3
    del init_vec, st_vec, st_vec_type, scaled_fn, two_f32, got_scaled
    del scale_by_first, two, scale_vec, spec_fn, infer_fn, got_direct
    del got_spec, got_infer
    del pair_val, pair_type, add_fn, x_arg, got_pair, pkg_st_vec
    del pkg_scale_by_first, pkg_pair, pkg_pair_add
    gc.collect()
    self.assertEqual(cgx.handle_count(), before)


if __name__ == "__main__":
  absltest.main()
