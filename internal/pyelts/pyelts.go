// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Package pyelts provides Python elements for the GX interpreter.
package pyelts

import (
	"fmt"
	"go/token"
	"runtime"
	"slices"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gx-org/gx/api/hostio"
	"github.com/gx-org/gx/build/ir"
	"github.com/gx-org/gx/build/ir/irkind"
	"github.com/gx-org/gx/cgx/handle"
	"github.com/gx-org/gx/internal/base/cast"
	"github.com/gx-org/gx/internal/togo"
	"github.com/gx-org/gx/interp/elements"
	"github.com/gx-org/gx/interp/engine"
	"github.com/gx-org/gx/interp/materialise"
	"github.com/gx-org/pygx/internal/gopy"
)

// Element is a GX interpreter holding a python object.
type Element struct {
	Obj *gopy.Object
	typ ir.Type
}

var _ hostio.Value = (*Element)(nil)
var _ ir.StringDefiner = (*Element)(nil)
var _ engine.Func = (*Element)(nil)
var _ togo.CompileValue = (*Element)(nil)
var _ engine.NumericalElement = (*Element)(nil)
var _ engine.EvalShaper = (*Element)(nil)
var _ engine.WithAxes = (*Element)(nil)
var _ engine.Slicer = (*Element)(nil)
var _ elements.ArraySlicer = (*Element)(nil)
var _ materialise.ElementMaterialiser = (*Element)(nil)
var _ materialise.Node = (*Element)(nil)
var _ elements.Unpacker = (*Element)(nil)

var gxModule = gopy.StaticImport("google3.third_party.gxlang.pygx.cgx")
var npModule = gopy.StaticImport("numpy")

// New returns a new interpreter element from a Python object.
func New(obj *gopy.Object) *Element {
	return &Element{Obj: obj}
}

// NewWithType returns a new interpreter element from a Python object with type typ.
func NewWithType(obj *gopy.Object, typ ir.Type) *Element {
	return &Element{Obj: obj, typ: typ}
}

// NewE returns a new interpreter element from a Python object (and an error).
func NewE(obj *gopy.Object, err error) (*Element, error) {
	if err != nil {
		return nil, err
	}
	return &Element{Obj: obj}, nil
}

// WithType returns an element wrapping the same Python object with type typ.
// If el is nil, typ is nil or unknown, or typ already matches el's type, el is
// returned unchanged.
func (el *Element) WithType(typ ir.Type) *Element {
	if el == nil || typ == nil || ir.IsUnknown(typ) || typ == el.typ {
		return el
	}
	if el.Obj == nil || el.Obj.Ptr() == nil {
		return &Element{Obj: el.Obj, typ: typ}
	}
	obj := gopy.Wrap(el.Obj.Ptr())
	runtime.KeepAlive(el.Obj)
	return &Element{Obj: obj, typ: typ}
}

// CastFrom casts x to *Element without taking a new reference to the underlying
// Python object; callers must not call Finalize unless they own x.
func CastFrom(x any) (*Element, error) {
	el, err := cast.To[*Element](x)
	if err != nil {
		return nil, err
	}
	if el == nil || el.Obj == nil || el.Obj.Ptr() == nil {
		return nil, fmt.Errorf("cannot use nil or finalized *Element")
	}
	return el, nil
}

// PyObject returns the Python hold by the element.
func (el *Element) PyObject() *gopy.Object {
	return el.Obj
}

// Type of the value.
func (el *Element) Type() ir.Type {
	if el.typ != nil {
		return el.typ
	}
	return ir.UnknownType()
}

// Finalize releases the Python object.
func (el *Element) Finalize() error {
	el.Obj.Finalize()
	el.Obj = nil
	return nil
}

// SourceString returns the values of the element as a string without the type,
// falling back to "PyObject*" if the element cannot be converted to a host array.
func (el *Element) SourceString(from *ir.File) string {
	arr, err := el.ToHostArray()
	if err != nil {
		return "PyObject*"
	}
	return arr.SourceString(from)
}

// DefineString returns the GX literal defining the element,
// falling back to "PyObject*" if the element cannot be converted to a host array.
func (el *Element) DefineString(from *ir.File) string {
	arr, err := el.ToHostArray()
	if err != nil {
		return "PyObject*"
	}
	return arr.DefineString(from)
}

func newHostArray(typ ir.Type, flat any, dims []int) (*hostio.HostArray, error) {
	switch s := flat.(type) {
	case []bool:
		return hostio.NewHostArrayFromFlat(typ, s, dims...)
	case []bfloat16.BFloat16:
		return hostio.NewHostArrayFromFlat(typ, s, dims...)
	case []float32:
		return hostio.NewHostArrayFromFlat(typ, s, dims...)
	case []float64:
		return hostio.NewHostArrayFromFlat(typ, s, dims...)
	case []int32:
		return hostio.NewHostArrayFromFlat(typ, s, dims...)
	case []int64:
		return hostio.NewHostArrayFromFlat(typ, s, dims...)
	case []uint32:
		return hostio.NewHostArrayFromFlat(typ, s, dims...)
	case []uint64:
		return hostio.NewHostArrayFromFlat(typ, s, dims...)
	default:
		return nil, fmt.Errorf("cannot create host array from slice of type %T", flat)
	}
}

// ToHostArray transfers the Python object held by the element into a GX host array.
func (el *Element) ToHostArray() (*hostio.HostArray, error) {
	if el == nil || el.Obj == nil || el.Obj.Ptr() == nil {
		return nil, fmt.Errorf("cannot convert nil or finalized *Element to host array")
	}
	typ := el.Type()
	var wantShape shapes.Shape
	if ir.IsUnknown(typ) {
		var err error
		wantShape, err = el.EvalShape()
		if err != nil {
			return nil, err
		}
		if wantShape.IsDynamic() {
			return nil, fmt.Errorf("cannot convert dynamic shape %s to host array", wantShape)
		}
		dataType := ir.TypeFromKind(irkind.Kind(wantShape.DType))
		if ir.IsInvalidType(dataType) {
			return nil, fmt.Errorf("cannot convert dtype %s to host array: not supported", wantShape.DType)
		}
		typ = ir.NewArrayType(nil, dataType, ir.NewRank(wantShape.Dimensions))
	}
	pyVal := el.Obj
	if numpyFn, err := el.Obj.Attr("numpy"); err == nil {
		defer numpyFn.Finalize()
		pyVal, err = numpyFn.Call()
		if err != nil {
			return nil, err
		}
		if pyVal != nil {
			defer pyVal.Finalize()
		}
	}
	arr, err := npModule.Mod().CallS("asarray", pyVal)
	if err != nil {
		return nil, err
	}
	defer arr.Finalize()
	arrShape, err := (&Element{Obj: arr}).EvalShape()
	if err != nil {
		return nil, err
	}
	if wantShape.Ok() && (arrShape.DType != wantShape.DType || !slices.Equal(arrShape.Dimensions, wantShape.Dimensions)) {
		return nil, fmt.Errorf("numpy array shape %s does not match element shape %s", arrShape, wantShape)
	}
	if arrayType, err := ir.ToArrayTypeGivenShape(nil, typ, arrShape); err != nil {
		return nil, err
	} else if arrayType.Rank().IsAtomic() && !arrShape.IsScalar() {
		return nil, fmt.Errorf("cannot convert shape %s to scalar type %s", arrShape, typ.ReferString(nil))
	}
	tobytesFn, err := arr.Attr("tobytes")
	if err != nil {
		return nil, err
	}
	defer tobytesFn.Finalize()
	pyBytes, err := tobytesFn.Call()
	if err != nil {
		return nil, err
	}
	defer pyBytes.Finalize()
	rawBytes, err := pyBytes.GoBytes()
	if err != nil {
		return nil, err
	}
	flat := dtypes.MakeAnySlice(arrShape.DType, arrShape.Size())
	dst := dtypes.UnsafeByteSliceFromAny(flat)
	if len(rawBytes) != len(dst) {
		return nil, fmt.Errorf("byte length mismatch for %s: got %d bytes, want %d", arrShape, len(rawBytes), len(dst))
	}
	copy(dst, rawBytes)
	return newHostArray(typ, flat, arrShape.Dimensions)
}

// ToAtom transfers the Python scalar held by the element into a Go atomic value.
func (el *Element) ToAtom() (any, error) {
	arr, err := el.ToHostArray()
	if err != nil {
		return nil, err
	}
	return arr.ToAtom()
}

var file = &ir.File{}

type funcImpl struct {
	el *Element
}

// Name of the builtin function.
func (i *funcImpl) Name() string {
	return "<python function>"
}

// BuildFuncType builds the type of a function given how it is called.
func (i *funcImpl) BuildFuncType(tpcmp ir.TypeEval, call *ir.FuncCallExpr) (*ir.FuncType, error) {
	return ir.UnknownFType(), nil
}

// Implementation of the function, provided by the backend.
func (i *funcImpl) Implementation() any {
	return i.el.Call
}

// FuncIR returns the IR of the element as a function.
func (el *Element) FuncIR() ir.Func {
	return &ir.FuncBuiltin{
		FFile: file,
		FType: ir.UnknownFType(),
		Impl:  &funcImpl{el: el},
	}
}

// Unpack the element for axis evaluation.
func (el *Element) Unpack(ev ir.Evaluator) (ir.Element, error) {
	return el, nil
}

// Recv returns the receiver of the function.
func (el *Element) Recv() *engine.Receiver {
	return nil
}

// GoValue of the underlying element.
func (el *Element) GoValue() (any, error) {
	return el.Obj, nil
}

func toObjects[T ir.Element](env *engine.Env, args []T) ([]any, error) {
	anys := make([]any, len(args))
	for i, arg := range args {
		var err error
		anys[i], err = ObjectFrom(env, ir.Element(arg))
		if err != nil {
			return nil, err
		}
	}
	return anys, nil
}

// Call the element as a function.
func (el *Element) Call(env *engine.Env, call *ir.FuncCallExpr, fType *ir.FuncType, genArgs, args []ir.Element) (_ []ir.Element, err error) {
	defer func() {
		if err != nil {
			err = fmt.Errorf("%s: %w", call.SourceString(env.File()), err)
		}
	}()
	anys := make([]any, len(args))
	for i, arg := range args {
		var err error
		anys[i], err = ObjectFrom(env, arg)
		if err != nil {
			return nil, err
		}
	}
	_, err = el.Obj.Call(anys...)
	return nil, err
}

// UnaryOp applies a unary operator on x.
func (el *Element) UnaryOp(env *engine.Env, expr *ir.UnaryExpr, typ ir.Type) (engine.NumericalElement, error) {
	switch expr.Src.Op {
	case token.ADD:
		return el.WithType(typ), nil
	case token.SUB:
		return el.call(env, "__neg__", typ)
	case token.NOT:
		// Python does not support overloading the not operator.
		// The invert operator is used instead: it is the logical negation for arrays of booleans.
		return el.call(env, "__invert__", typ)
	case token.XOR:
		val, err := env.Engine().Graph().BitwiseNot(el)
		return fromBackend(val, err, typ)
	default:
		return nil, fmt.Errorf("unary operator %q for %T not implemented", expr.Src.Op, el)
	}
}

func (el *Element) call(env *engine.Env, name string, typ ir.Type, args ...engine.NumericalElement) (engine.NumericalElement, error) {
	anys, err := toObjects(env, args)
	if err != nil {
		return nil, err
	}
	obj, err := el.Obj.CallS(name, anys...)
	if err != nil {
		return nil, err
	}
	return NewWithType(obj, typ), nil
}

// binaryMethods maps GX binary operators to the Python methods implementing them.
var binaryMethods = map[token.Token]string{
	token.ADD:  "__add__",
	token.SUB:  "__sub__",
	token.MUL:  "__mul__",
	token.EQL:  "__eq__",
	token.NEQ:  "__ne__",
	token.LSS:  "__lt__",
	token.LEQ:  "__le__",
	token.GTR:  "__gt__",
	token.GEQ:  "__ge__",
	token.AND:  "__and__",
	token.OR:   "__or__",
	token.XOR:  "__xor__",
	token.LAND: "__and__",
	token.LOR:  "__or__",
}

// BinaryOp applies a binary operator to x and y.
func (el *Element) BinaryOp(env *engine.Env, expr *ir.BinaryExpr, y engine.NumericalElement, typ ir.Type) (engine.NumericalElement, error) {
	if method, ok := binaryMethods[expr.Src.Op]; ok {
		return el.call(env, method, typ, y)
	}
	// The other operators are computed by the backend:
	// integer division truncates toward zero (Python's __truediv__ returns float64),
	// the Python remainder is floored (instead of truncated in GX),
	// and TensorFlow tensors do not support shift operators.
	switch expr.Src.Op {
	case token.QUO:
		if arr := ir.ToArrayType(typ); arr != nil && ir.IsInteger(arr.DataType()) {
			return el.backendBinaryOp(env, compute.Function.Div, y, typ)
		}
		return el.call(env, "__truediv__", typ, y)
	case token.REM:
		return el.backendBinaryOp(env, compute.Function.Rem, y, typ)
	case token.SHL:
		return el.backendBinaryOp(env, compute.Function.ShiftLeft, y, typ)
	case token.SHR:
		return el.shiftRight(env, y, typ)
	}
	return nil, fmt.Errorf("binary operator %s for %T not implemented", expr.Src.Op, el)
}

// backendBinary is a binary operation computed by a backend function.
type backendBinary func(fn compute.Function, x, y compute.Value) (compute.Value, error)

// backendBinaryOp computes a binary operation with the backend function of the engine.
func (el *Element) backendBinaryOp(env *engine.Env, op backendBinary, y engine.NumericalElement, typ ir.Type) (engine.NumericalElement, error) {
	yNode, err := cast.To[materialise.Node](y)
	if err != nil {
		return nil, err
	}
	val, err := op(env.Engine().Graph(), el, yNode.Value())
	return fromBackend(val, err, typ)
}

// shiftRight shifts the bits of x to the right.
// As in Go, the shift is logical for unsigned integers and arithmetic otherwise.
func (el *Element) shiftRight(env *engine.Env, y engine.NumericalElement, typ ir.Type) (engine.NumericalElement, error) {
	shape, err := el.EvalShape()
	if err != nil {
		return nil, err
	}
	if shape.DType.IsUnsigned() {
		return el.backendBinaryOp(env, compute.Function.ShiftRightLogical, y, typ)
	}
	return el.backendBinaryOp(env, compute.Function.ShiftRightArithmetic, y, typ)
}

// fromBackend returns the numerical element of a value computed by the backend.
func fromBackend(val compute.Value, err error, typ ir.Type) (engine.NumericalElement, error) {
	if err != nil {
		return nil, err
	}
	el, err := cast.To[engine.NumericalElement](val)
	if err != nil {
		return nil, err
	}
	if pyEl, ok := el.(*Element); ok {
		return pyEl.WithType(typ), nil
	}
	return el, nil
}

// Materialise returns the element with all its values from the graph.
func (el *Element) Materialise(mat materialise.Materialiser) (materialise.Node, error) {
	return el, nil
}

// Value of the element as represented known by the backend.
func (el *Element) Value() compute.Value {
	return el
}

// Cast an element into a given target type.
func (el *Element) Cast(env *engine.Env, expr ir.Expr, target ir.Type) (engine.NumericalElement, error) {
	targetArray := ir.ToArrayType(target)
	if targetArray == nil {
		return nil, fmt.Errorf("cannot cast to %s: not an array type", target.ReferString(env.File()))
	}
	val, err := env.Engine().Graph().ConvertDType(el, targetArray.DataType().Kind().DType())
	return fromBackend(val, err, target)
}

// Reshape an element.
func (el *Element) Reshape(env *engine.Env, expr ir.Expr, axisLengths []engine.NumericalElement, typ ir.Type) (engine.NumericalElement, error) {
	dims := make([]int, len(axisLengths))
	for i, axisLength := range axisLengths {
		var err error
		if dims[i], err = elements.IntFromElement(axisLength); err != nil {
			return nil, err
		}
	}
	val, err := env.Engine().Graph().Reshape(el, dims...)
	return fromBackend(val, err, typ)
}

// SliceAt returns the element of el on the first axis at the given index.
func (el *Element) SliceAt(env *engine.Env, expr *ir.IndexExpr, index engine.NumericalElement, typ ir.Type) (ir.Element, error) {
	if constantIndex, ok := index.(engine.ConstantElement); ok {
		return el.sliceArrayFromConstant(constantIndex, typ)
	}
	return el.sliceAtFromNode(env, index, typ)
}

// Slice returns a slice of the array.
func (el *Element) Slice(env *engine.Env, expr *ir.SliceExpr, low, high engine.NumericalElement, typ ir.Type) (ir.Element, error) {
	return nil, fmt.Errorf("not implemented for %T", el)
}

// SliceArray returns the element of el on the first axis at the given index.
func (el *Element) SliceArray(_ *engine.Env, expr ir.Expr, index engine.NumericalElement, typ ir.Type) (engine.NumericalElement, error) {
	if constantIndex, ok := index.(engine.ConstantElement); ok {
		return el.sliceArrayFromConstant(constantIndex, typ)
	}
	return nil, fmt.Errorf("cannot use %T as an array index: not supported", index)
}

func (el *Element) sliceAtFromNode(env *engine.Env, index engine.NumericalElement, typ ir.Type) (engine.NumericalElement, error) {
	indexNode, err := cast.To[materialise.Node](index)
	if err != nil {
		return nil, fmt.Errorf("cannot use %T as an array index: %w", index, err)
	}
	shape, err := el.EvalShape()
	if err != nil {
		return nil, err
	}
	if len(shape.Dimensions) == 0 {
		return nil, fmt.Errorf("cannot index scalar element")
	}
	graph := env.Engine().Graph()
	indexShape, err := graph.Builder().OpShape(indexNode.Value())
	if err != nil {
		return nil, err
	}
	if !indexShape.IsScalar() {
		return nil, fmt.Errorf("array index must be scalar, got shape %s", indexShape)
	}
	startIndices, err := graph.Reshape(indexNode.Value(), 1)
	if err != nil {
		return nil, err
	}
	remaining := shape.Dimensions[1:]
	// XLA Gather parameters for indexing axis 0 of the operand:
	//   indexVectorAxis=0: dimension 0 of startIndices is the index vector.
	//   startIndexMap=[0]: the single index element maps to operand axis 0.
	//   collapsedSliceAxes=[0]: axis 0 is collapsed (removed) from the output.
	//   sliceSizes=[1]+remaining: take 1 element along axis 0, full size along others.
	//   offsetAxes=[0..len(remaining)-1]: window result axes appear first in output.
	sliceSizes := append([]int{1}, remaining...)
	offsetAxes := make([]int, len(remaining))
	for i := range offsetAxes {
		offsetAxes[i] = i
	}
	val, err := graph.Gather(el, startIndices, 0, offsetAxes, []int{0}, []int{0}, sliceSizes, false)
	return fromBackend(val, err, typ)
}

func (el *Element) sliceArrayFromConstant(index engine.ConstantElement, typ ir.Type) (engine.NumericalElement, error) {
	indexValue, err := elements.IntFromElement(index)
	if err != nil {
		return nil, err
	}
	shape, err := el.EvalShape()
	if err != nil {
		return nil, err
	}
	if len(shape.Dimensions) == 0 {
		return nil, fmt.Errorf("cannot index scalar element")
	}
	axisLength := shape.Dimensions[0]
	if indexValue < 0 {
		return nil, fmt.Errorf("index %d out of range: negative index", indexValue)
	}
	if axisLength >= 0 && indexValue >= axisLength {
		return nil, fmt.Errorf("index %d out of range [0:%d]", indexValue, axisLength)
	}
	obj, err := el.Obj.CallS("__getitem__", indexValue)
	if err != nil {
		return nil, err
	}
	return NewWithType(obj, typ), nil
}

func toAxisLength(obj *gopy.Object) (int, error) {
	if obj.IsNone() {
		return shapes.DynamicDim, nil
	}
	return obj.GoInt()
}

// EvalShape returns the shape of the Python object given its dtype and shape attributes.
func (el *Element) EvalShape() (shapes.Shape, error) {
	pyDType, err := el.Obj.Attr("dtype")
	if err != nil {
		return shapes.Invalid(), err
	}
	pyDTypeName, err := pyDType.Attr("name")
	if err != nil {
		return shapes.Invalid(), err
	}
	dtypeName, err := pyDTypeName.GoString()
	if err != nil {
		return shapes.Invalid(), err
	}
	dtype, err := dtypes.DTypeString(dtypeName)
	if err != nil {
		return shapes.Invalid(), err
	}
	if dtype == dtypes.InvalidDType {
		return shapes.Invalid(), fmt.Errorf("invalid dtype %q", dtypeName)
	}
	pyShape, err := el.Obj.Attr("shape")
	if err != nil {
		return shapes.Invalid(), err
	}
	pyDims, err := pyShape.GoSlice()
	if err != nil {
		return shapes.Invalid(), err
	}
	dims := make([]int, len(pyDims))
	for i, pyDim := range pyDims {
		dims[i], err = toAxisLength(pyDim)
		if err != nil {
			return shapes.Invalid(), err
		}
	}
	return shapes.Shape{DType: dtype, Dimensions: dims}, nil
}

// Axes returns the axis lengths of the Python object as a slice of elements.
func (el *Element) Axes(ev ir.Evaluator) (ir.FixedSlice, error) {
	shape, err := el.EvalShape()
	if err != nil {
		return nil, err
	}
	axes := ir.NewRank(shape.Dimensions).Axes()
	axlens := make([]ir.Element, len(axes))
	for i, axis := range axes {
		if axlens[i], err = ev.EvalExpr(axis.AsExpr()); err != nil {
			return nil, err
		}
	}
	return elements.NewSlice(ir.IntSliceType(), axlens)
}

// ObjectFromValue returns a Python object from a GX value.
func ObjectFromValue(val hostio.Value) (*gopy.Object, error) {
	cgx := gxModule.Mod()
	cVal := handle.Wrap(val)
	pyVal, err := cgx.CallS("Value", uint64(cVal))
	if err != nil {
		handle.Release(cVal)
		return nil, err
	}
	return cgx.CallS("python_value_from_gx_value", gopy.None(), gopy.None(), pyVal)
}

// ObjectFrom returns a Python object from an element.
func ObjectFrom(env *engine.Env, el ir.Element) (any, error) {
	goVal, err := togo.Value(env.Registry().Processor.LastInputs(), el)
	if err != nil {
		return nil, err
	}
	val, ok := goVal.(hostio.Value)
	if !ok {
		return goVal, nil
	}
	return ObjectFromValue(val)
}
