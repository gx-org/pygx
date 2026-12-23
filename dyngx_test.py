"""Test GX dynamic bindings."""

import gc

import numpy as np

from absl.testing import absltest
from pygx import cgx
from pygx import dyngx
from pygx.testing import pygxtesting


class PygxTest(absltest.TestCase):
  BASIC_PACKAGE = "github.com/gx-org/gx/tests/bindings/basic"
  CARTPOLE_PACKAGE = (
      "github.com/gx-org/gx/tests/bindings/cartpole"
  )
  GENERIC_PACKAGE = (
      "github.com/gx-org/gx/tests/bindings/generics"
  )
  PARAMETERS_PACKAGE = (
      "github.com/gx-org/gx/tests/bindings/parameters"
  )
  PKGVARS_PACKAGE = (
      "github.com/gx-org/gx/tests/bindings/pkgvars"
  )
  STRUCTS_PACKAGE = "github.com/gx-org/pygx/tests/structs"

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self._runtime = pygxtesting.new_graph_runtime()
    self._dev = self._runtime.device(0)
    self._basic = dyngx.build_package(self._dev, self.BASIC_PACKAGE)
    self._generic = dyngx.build_package(self._dev, self.GENERIC_PACKAGE)
    self._params = dyngx.build_package(self._dev, self.PARAMETERS_PACKAGE)
    self._pkgvars = dyngx.build_package(self._dev, self.PKGVARS_PACKAGE)
    self._structs = dyngx.build_package(self._dev, self.STRUCTS_PACKAGE)
    self.assertIsNotNone(self._basic)
    self.assertIsNotNone(self._generic)
    self.assertIsNotNone(self._params)
    self.assertIsNotNone(self._pkgvars)
    self.assertIsNotNone(self._structs)

  def testPackage_ListFunctions(self):
    attrs = dir(self._basic)
    wants = [
        "AddPrivate",
        "New",
        "ReturnArrayFloat32",
        "ReturnFloat32",
        "ReturnMultiple",
    ]
    self.assertSequenceEqual(attrs, wants)

  def testPackage_PkgVarsDir(self):
    attrs = dir(self._pkgvars)
    wants = ["NewTwiceSize", "ReturnVar1", "Size", "Var1"]
    self.assertSequenceEqual(attrs, wants)

  def testStaticVar_Set(self):
    self._pkgvars.Var1.set(42)
    self.assertEqual(42, self._pkgvars.ReturnVar1().to_host())

  def testInterface_ListFunctions(self):
    iface = self._basic.New()
    self.assertEqual(
        str(iface),
        """basic.Basic{
	Int: DeviceArray{DeviceID: 0}: int32(42),
	Float: DeviceArray{DeviceID: 0}: float32(4.2),
	Array: DeviceArray{DeviceID: 0}: [2]float32{4.2, 42},
	privateA: DeviceArray{DeviceID: 0}: int32(2),
	privateB: DeviceArray{DeviceID: 0}: int32(4),
	length: DeviceArray{DeviceID: 0}: int(4),
	index: DeviceArray{DeviceID: 0}: int(2),
}""",
    )
    attrs = dir(iface)
    wants = ["Add", "AddPrivate", "Array", "Float", "Int", "SetFloat"]
    self.assertSequenceEqual(attrs, wants)

  def testReturnNumpyArray(self):
    device_array = self._basic.ReturnArrayFloat32()
    array = device_array.to_host()
    np.testing.assert_array_equal(array, np.array([4.2, 42], dtype=np.float32))

  def testReturnFloat32(self):
    device_value = self._basic.ReturnFloat32()
    value = device_value.to_host()
    self.assertAlmostEqual(value, 4.2, places=6)

  def testPassInt64s(self):
    device_value = self._params.AddInt(100, 200)
    self.assertEqual(300, device_value.to_host())

  def testWrongNumberOfArgs(self):
    with self.assertRaisesRegex(
        TypeError, "got 1 arguments but AddInt want 2 arguments"
    ):
      self._params.AddInt(100)

  def testPassFloat32Arrays(self):
    self._params.Size.set(3)
    device_value = self._params.AddFloat32s(
        np.array([1, 2, 3], dtype=np.float32),
        np.array([10, 20, 30], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        device_value.to_host(), np.array([11, 22, 33], dtype=np.float32)
    )
    device_value = self._params.AddFloat32s(device_value, device_value)
    np.testing.assert_array_equal(
        device_value.to_host(), np.array([22, 44, 66], dtype=np.float32)
    )

  def testStatefulCartpoleStructure(self):
    cartpole_pkg = dyngx.build_package(self._dev, self.CARTPOLE_PACKAGE)
    cartpole = cartpole_pkg.New()
    cartpole = cartpole.Reset()
    for _ in range(5):
      cartpole = cartpole.Step(1.0)
    state = cartpole.State()
    np.testing.assert_allclose(
        state.to_host(),
        np.array([0.039032, 0.976364, -0.058719, -1.481532], dtype=np.float32),
        atol=0.00001,
    )

  def testInstances(self):
    a = self._basic.New()
    b = self._basic.New()
    self.assertEqual(4, a.Add(b).to_host())

  def testGeneric(self):
    a = self._generic.ZeroVecF32(3)
    np.testing.assert_equal(a.to_host(), np.array([0, 0, 0], dtype=np.float32))

  def testGenericSlice(self):
    a = self._generic.ZeroArrayF32([2, 3])
    np.testing.assert_equal(
        a.to_host(), np.array([[0, 0, 0], [0, 0, 0]], dtype=np.float32)
    )

  def testGenericSpec(self):
    cst_vec = self._generic.CstVecF32.spec(3)
    np.testing.assert_equal(
        cst_vec(2).to_host(), np.array([2, 2, 2], dtype=np.float32)
    )

  def testGenericSpec_MultipleArgs(self):
    x = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    identity = self._generic.IdentityArray2DF32.spec(2, 3)
    np.testing.assert_equal(identity(x).to_host(), x)

  def testGenericSpec_RemainingGenericArgs(self):
    # The values of the generic parameters not set by spec are passed first.
    x = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    identity_rows = self._generic.IdentityArray2DF32.spec(2)
    np.testing.assert_equal(identity_rows(3, x).to_host(), x)

  def testGenericSpec_TooManyArgs(self):
    with self.assertRaisesRegex(
        RuntimeError, "all their values have already been set"
    ):
      self._generic.CstVecF32.spec(3, 4)

  def testGenericInfer(self):
    x = np.array([1, 2, 3], dtype=np.float32)
    y = np.array([2, 2, 2], dtype=np.float32)
    vec = self._generic.AddVecF32(x, y)
    np.testing.assert_equal(
        vec.to_host(), np.array([3, 4, 5], dtype=np.float32)
    )

  def testGenericInfer_AfterSpec(self):
    x = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    identity_rows = self._generic.IdentityArray2DF32.spec(2)
    np.testing.assert_equal(identity_rows(x).to_host(), x)

  def testGenericStruct_Box(self):
    data_2x3 = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    box = self._generic.NewBox([2, 3], data_2x3)
    self.assertIsInstance(box, dyngx.Instance)
    self.assertEqual(
        dir(box),
        ["Add", "Data", "Double", "Eval", "Fill", "Scaled", "Shift", "Zero"],
    )
    np.testing.assert_array_equal(box.Data.to_host(), data_2x3)
    np.testing.assert_array_equal(box.Scaled(2.0).to_host(), data_2x3 * 2.0)
    np.testing.assert_array_equal(box.Double().Data.to_host(), data_2x3 * 2.0)
    np.testing.assert_array_equal(
        box.Zero().Data.to_host(), np.zeros_like(data_2x3)
    )
    np.testing.assert_array_equal(box.Shift(1.5).Data.to_host(), data_2x3 + 1.5)

    other = self._generic.NewBox(np.ones((2, 3), dtype=np.float32))
    np.testing.assert_array_equal(box.Add(other).Data.to_host(), data_2x3 + 1.0)
    np.testing.assert_array_equal(
        other.Scaled(3.0).to_host(), np.full((2, 3), 3.0, dtype=np.float32)
    )

    # Distinct receiver specialisations must not collide in the method cache.
    data_4 = np.array([10, 20, 30, 40], dtype=np.float32)
    box_4 = self._generic.NewBox(data_4)
    np.testing.assert_array_equal(box_4.Scaled(0.5).to_host(), data_4 * 0.5)

    for bound_method, args in (
        (box.Scaled, ()),
        (box.Scaled, ([2, 3], 2.0)),
        (box.Double, (1.0,)),
    ):
      with self.assertRaises(TypeError):
        bound_method(*args)
    with self.assertRaisesRegex(RuntimeError, "cannot use"):
      box.Add(box_4)

  def testGenericStruct_StVecAndVecPair(self):
    static_vector_3 = self._generic.NewStVec(
        np.array([1, 2, 3], dtype=np.float32)
    )
    static_vector_2 = self._generic.NewStVec(np.array([4, 5], dtype=np.float32))
    self.assertIsInstance(static_vector_3, dyngx.Instance)
    self.assertEqual(dir(static_vector_3), ["ScaleByFirst", "Scaled", "Val"])
    np.testing.assert_array_equal(static_vector_3.Val.to_host(), [1, 2, 3])
    np.testing.assert_array_equal(
        static_vector_3.Scaled(2.0).to_host(), [2, 4, 6]
    )
    np.testing.assert_array_equal(
        static_vector_2.Scaled(2.0).to_host(), [8, 10]
    )

    pair = self._generic.NewVecPairF32()
    self.assertIsInstance(pair, dyngx.Instance)
    self.assertEqual(dir(pair), ["Add", "First", "Second"])
    np.testing.assert_array_equal(pair.First.to_host(), [1, 2])
    np.testing.assert_array_equal(pair.Second.to_host(), [3, 4])
    np.testing.assert_array_equal(pair.Add([10.0, 20.0]).to_host(), [14, 26])
    with self.assertRaisesRegex(
        TypeError, "got 0 arguments but Add want 1 arguments"
    ):
      pair.Add()

  def testGenericStruct_GenericMethods(self):
    box_2x3 = self._generic.NewBox(
        np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    )
    box_4 = self._generic.NewBox(np.array([1, 2, 3, 4], dtype=np.float32))
    static_vector = self._generic.NewStVec(
        np.array([1, 2, 3], dtype=np.float32)
    )

    np.testing.assert_array_equal(
        box_2x3.Fill(2, 3.0).to_host(),
        np.full((2, 2, 3), 3.0, dtype=np.float32),
    )
    np.testing.assert_array_equal(
        box_2x3.Fill(4, -1.0).to_host(),
        np.full((4, 2, 3), -1.0, dtype=np.float32),
    )
    np.testing.assert_array_equal(
        box_4.Fill(3, 2.5).to_host(),
        np.full((3, 4), 2.5, dtype=np.float32),
    )

    scale_vector = np.array([3.0, 9.0], dtype=np.float32)
    np.testing.assert_array_equal(
        static_vector.ScaleByFirst(2, scale_vector).to_host(), [3.0, 6.0, 9.0]
    )
    np.testing.assert_array_equal(
        static_vector.ScaleByFirst(scale_vector).to_host(), [3.0, 6.0, 9.0]
    )

    vector_observations = np.array([10.0, 20.0], dtype=np.float32)
    matrix_observations = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    indices_2x3 = np.array([[5, 6, 7], [8, 9, 10]], dtype=np.int32)
    indices_1x2 = np.array([[3, 4]], dtype=np.int32)
    np.testing.assert_array_equal(
        box_2x3.Eval([2], 2, 3, vector_observations, indices_2x3).to_host(),
        vector_observations * 2.0 + 5.0,
    )
    np.testing.assert_array_equal(
        box_2x3.Eval([2, 2], 1, 2, matrix_observations, indices_1x2).to_host(),
        matrix_observations * 2.0 + 3.0,
    )
    np.testing.assert_array_equal(
        box_2x3.Eval(matrix_observations, indices_2x3).to_host(),
        matrix_observations * 2.0 + 5.0,
    )
    np.testing.assert_array_equal(
        box_4.Eval(vector_observations, indices_1x2).to_host(),
        vector_observations * 1.0 + 3.0,
    )

    bound_fill = box_2x3.Fill
    self.assertIs(bound_fill.spec(), bound_fill)
    fill_two = box_2x3.Fill.spec(2)
    np.testing.assert_array_equal(
        fill_two(3.0).to_host(), np.full((2, 2, 3), 3.0, dtype=np.float32)
    )
    np.testing.assert_array_equal(
        fill_two(-2.0).to_host(), np.full((2, 2, 3), -2.0, dtype=np.float32)
    )

    eval_with_shape = box_2x3.Eval.spec([2, 2])
    np.testing.assert_array_equal(
        eval_with_shape(2, 3, matrix_observations, indices_2x3).to_host(),
        matrix_observations * 2.0 + 5.0,
    )
    np.testing.assert_array_equal(
        eval_with_shape.spec(2)(matrix_observations, indices_2x3).to_host(),
        matrix_observations * 2.0 + 5.0,
    )
    np.testing.assert_array_equal(
        box_2x3.Eval.spec([2, 2], 2, 3)(
            matrix_observations, indices_2x3
        ).to_host(),
        matrix_observations * 2.0 + 5.0,
    )

    with self.assertRaisesRegex(RuntimeError, "cannot infer"):
      box_2x3.Fill(3.0)
    with self.assertRaisesRegex(
        RuntimeError, "all their values have already been set"
    ):
      box_2x3.Fill.spec(2, 3)
    with self.assertRaisesRegex(
        RuntimeError, "all their values have already been set"
    ):
      box_2x3.Scaled.spec(2)
    for bound_method, args in (
        (box_2x3.Fill, ()),
        (box_2x3.Fill, (2, 1.0, 2.0)),
        (box_2x3.Eval, ([2], vector_observations, indices_1x2)),
    ):
      with self.assertRaises(TypeError):
        bound_method(*args)

  def testGenericStruct_GenericMethodHandleCount(self):
    dyngx.clear_all_cache()
    gc.collect()
    before = cgx.handle_count()

    box = self._generic.NewBox(
        np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
    )
    box.Fill(2, 1.0).to_host()
    box.Fill(3, 2.0).to_host()
    box.Fill.spec(2)(4.0).to_host()

    del box
    dyngx.clear_all_cache()
    gc.collect()
    self.assertEqual(cgx.handle_count(), before)

  def testReturnSlices(self):
    self.assertEqual(self._structs.EmptySlice(), [])

    composite = self._structs.NewComposite(np.int32(5))
    self.assertIsInstance(composite.Items, list)
    self.assertEqual([el.to_host() for el in composite.Items], [10, 5])

    nested = self._structs.NestedSlice(np.int32(5))
    self.assertIsInstance(nested, list)
    self.assertEqual(
        [[el.to_host() for el in sub] for sub in nested],
        [[1, 2], [], [5]],
    )

    structs_slice = self._structs.SliceOfStructs(np.int32(1))
    self.assertIsInstance(structs_slice, list)
    self.assertLen(structs_slice, 2)
    self.assertIsInstance(structs_slice[0], dyngx.Instance)
    np.testing.assert_array_equal(
        structs_slice[0].B.to_host(), np.array([1, 2, 3], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        structs_slice[1].B.to_host(), np.array([5, 6, 7], dtype=np.float32)
    )


if __name__ == "__main__":
  absltest.main()
