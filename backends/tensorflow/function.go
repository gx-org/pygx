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

package tensorflow

import (
	"math"
	"slices"
	"sync"

	"github.com/pkg/errors"
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes/bfloat16"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/notimplemented"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
	"github.com/gx-org/pygx/internal/gopy"
	"github.com/gx-org/pygx/internal/pyelts"
)

// Function implements compute.Function for TensorFlow.
type Function struct {
	bld  *Builder
	name string
	notimplemented.Function
}

var _ compute.Function = (*Function)(nil)

func (b *Builder) newFunction(name string) *Function {
	f := &Function{bld: b, name: name}
	f.ErrFn = func(op compute.OpType) error {
		return errors.Errorf("%v not implemented for builder %T", op, b)
	}
	return f
}

// Name of the function.
func (f *Function) Name() string {
	return f.name
}

// Builder owning the function.
func (f *Function) Builder() compute.Builder {
	return f.bld
}

func tfDType(dtype dtypes.DType) (*gopy.Object, error) {
	var name string
	switch dtype {
	case dtypes.Bool:
		name = "bool"
	case dtypes.BFloat16:
		name = "bfloat16"
	case dtypes.Float32:
		name = "float32"
	case dtypes.Float64:
		name = "float64"
	case dtypes.Int32:
		name = "int32"
	case dtypes.Int64:
		name = "int64"
	case dtypes.Uint32:
		name = "uint32"
	case dtypes.Uint64:
		name = "uint64"
	default:
		return nil, errors.Errorf("GX TensorFlow dtype for %v not implemented", dtype)
	}
	return tf.Mod().Attr(name)
}

func tfDTypeFromFlat(flat any) (*gopy.Object, error) {
	switch flat.(type) {
	case []bool:
		return tfDType(dtypes.Bool)
	case []bfloat16.BFloat16:
		return tfDType(dtypes.BFloat16)
	case []float32:
		return tfDType(dtypes.Float32)
	case []float64:
		return tfDType(dtypes.Float64)
	case []int32:
		return tfDType(dtypes.Int32)
	case []int64:
		return tfDType(dtypes.Int64)
	case []uint32:
		return tfDType(dtypes.Uint32)
	case []uint64:
		return tfDType(dtypes.Uint64)
	default:
		return nil, errors.Errorf("GX TensorFlow constant for %T not implemented", flat)
	}
}

func unaryOp(op string, x compute.Value) (compute.Value, error) {
	xEl, err := pyelts.CastFrom(x)
	if err != nil {
		return nil, err
	}
	return pyelts.NewE(tfmath.Mod().CallS(op, xEl.Obj))
}

// Exp returns the Op that represents the output of the corresponding operation.
func (f *Function) Exp(x compute.Value) (compute.Value, error) {
	return unaryOp("exp", x)
}

// Constant is a new TensorFlow constant.
func (f *Function) Constant(flat any, dims ...int) (compute.Value, error) {
	dtype, err := tfDTypeFromFlat(flat)
	if err != nil {
		return nil, err
	}
	npDType, err := dtype.Attr("as_numpy_dtype")
	if err != nil {
		return nil, err
	}
	arr, err := np.Mod().CallS("asarray", flat, npDType)
	if err != nil {
		return nil, err
	}
	reshaped, err := arr.CallS("reshape", dims)
	if err != nil {
		return nil, err
	}
	return pyelts.NewE(tf.Mod().CallS("constant", reshaped, dtype))
}

func binaryOp(attr string, x, y compute.Value) (compute.Value, error) {
	xEl, err := pyelts.CastFrom(x)
	if err != nil {
		return nil, err
	}
	yEl, err := pyelts.CastFrom(y)
	if err != nil {
		return nil, err
	}
	return pyelts.NewE(xEl.Obj.CallS(attr, yEl.Obj))
}

// Add returns the element-wise sum of the two values.
// Standard broadcasting rules apply (see documentation).
func (f *Function) Add(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	return binaryOp("__add__", lhs, rhs)
}

// Div returns the element-wise division of the two values.
// Integer dtypes use truncating division toward zero to match Go and XLA;
// floating-point dtypes use true division.
// Standard broadcasting rules apply (see documentation).
func (f *Function) Div(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	shape, err := f.bld.OpShape(lhs)
	if err != nil {
		return nil, err
	}
	if shape.DType.IsInt() {
		xEl, err := pyelts.CastFrom(lhs)
		if err != nil {
			return nil, err
		}
		yEl, err := pyelts.CastFrom(rhs)
		if err != nil {
			return nil, err
		}
		return pyelts.NewE(tf.Mod().CallS("truncatediv", xEl.Obj, yEl.Obj))
	}
	return binaryOp("__truediv__", lhs, rhs)
}

// Mul returns the element-wise multiplication of the two values.
// Standard broadcasting rules apply (see documentation).
func (f *Function) Mul(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	return binaryOp("__mul__", lhs, rhs)
}

// remBFloat16 computes Rem for bfloat16 operands via float32. TensorFlow's
// TruncateMod has no CPU kernel for bfloat16; upcasting to float32 and casting
// back is exact because bfloat16 shares the float32 exponent range and fmod of
// two values in the format is exact.
func (f *Function) remBFloat16(lhs, rhs compute.Value) (compute.Value, error) {
	x32, err := f.ConvertDType(lhs, dtypes.Float32)
	if err != nil {
		return nil, err
	}
	y32, err := f.ConvertDType(rhs, dtypes.Float32)
	if err != nil {
		return nil, err
	}
	rem32, err := f.Rem(x32, y32)
	if err != nil {
		return nil, err
	}
	return f.ConvertDType(rem32, dtypes.BFloat16)
}

// Rem returns the element-wise remainder of lhs divided by rhs, with the sign
// of the dividend to match Go and XLA.
// Standard broadcasting rules apply (see documentation).
func (f *Function) Rem(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	shape, err := f.bld.OpShape(lhs)
	if err != nil {
		return nil, err
	}
	if shape.DType == dtypes.BFloat16 {
		return f.remBFloat16(lhs, rhs)
	}
	xEl, err := pyelts.CastFrom(lhs)
	if err != nil {
		return nil, err
	}
	yEl, err := pyelts.CastFrom(rhs)
	if err != nil {
		return nil, err
	}
	if shape.DType.IsUnsigned() {
		// TensorFlow's TruncateMod OpDef omits unsigned integers. For unsigned
		// types, FloorMod has identical semantics, has CPU and GPU kernels for
		// uint32 and uint64, and lowers directly to XLA Rem.
		return pyelts.NewE(tfmath.Mod().CallS("floormod", xEl.Obj, yEl.Obj))
	}
	return pyelts.NewE(tf.Mod().CallS("truncatemod", xEl.Obj, yEl.Obj))
}

// Sub returns the element-wise subtraction of the two values.
// Standard broadcasting rules apply (see documentation).
func (f *Function) Sub(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	return binaryOp("__sub__", lhs, rhs)
}

// Abs returns the Op that represents the output of the corresponding operation.
func (f *Function) Abs(x compute.Value) (compute.Value, error) {
	return unaryOp("abs", x)
}

// Ceil returns the Op that represents the output of the corresponding operation.
func (f *Function) Ceil(x compute.Value) (compute.Value, error) {
	return unaryOp("ceil", x)
}

// Cos returns the Op that represents the output of the corresponding operation.
func (f *Function) Cos(x compute.Value) (compute.Value, error) {
	return unaryOp("cos", x)
}

// Erf returns the error function of x.
func (f *Function) Erf(x compute.Value) (compute.Value, error) {
	return unaryOp("erf", x)
}

// Expm1 returns the expression exp(x) - 1.
func (f *Function) Expm1(x compute.Value) (compute.Value, error) {
	return unaryOp("expm1", x)
}

// Floor returns the Op that represents the output of the corresponding operation.
func (f *Function) Floor(x compute.Value) (compute.Value, error) {
	return unaryOp("floor", x)
}

// IsFinite returns element-wise true where x is neither infinite nor NaN.
func (f *Function) IsFinite(x compute.Value) (compute.Value, error) {
	return unaryOp("is_finite", x)
}

// IsNaN returns element-wise true where x is NaN.
func (f *Function) IsNaN(x compute.Value) (compute.Value, error) {
	return unaryOp("is_nan", x)
}

// Log returns the Op that represents the output of the corresponding operation.
func (f *Function) Log(x compute.Value) (compute.Value, error) {
	return unaryOp("log", x)
}

// Log1p returns the expression log(x+1).
func (f *Function) Log1p(x compute.Value) (compute.Value, error) {
	return unaryOp("log1p", x)
}

// Logistic returns the element-wise expression 1/(1+exp(-x)). Also known as the Sigmoid function.
func (f *Function) Logistic(x compute.Value) (compute.Value, error) {
	return unaryOp("sigmoid", x)
}

// Neg returns the element-wise negation of x.
func (f *Function) Neg(x compute.Value) (compute.Value, error) {
	return unaryOp("negative", x)
}

// Round returns the Op that represents the output of the corresponding operation.
// This operation rounds to the nearest even.
func (f *Function) Round(x compute.Value) (compute.Value, error) {
	return unaryOp("round", x)
}

// Rsqrt returns the element-wise reciprocal of square root operation 1/sqrt(x).
func (f *Function) Rsqrt(x compute.Value) (compute.Value, error) {
	return unaryOp("rsqrt", x)
}

// signUnsigned returns 1 for non-zero unsigned integer elements and 0 for 0.
// TensorFlow's Sign OpDef omits unsigned integer types, whereas XLA and the Go
// backend support them.
func (f *Function) signUnsigned(x compute.Value, dtype dtypes.DType) (compute.Value, error) {
	zero, err := f.Constant(dtypes.MakeAnySlice(dtype, 1))
	if err != nil {
		return nil, err
	}
	nonZero, err := f.NotEqual(x, zero)
	if err != nil {
		return nil, err
	}
	return f.ConvertDType(nonZero, dtype)
}

// Sign returns element-wise +1, +/-0 or -1 depending on the sign of x. It returns NaN if the input is NaN.
func (f *Function) Sign(x compute.Value) (compute.Value, error) {
	shape, err := f.bld.OpShape(x)
	if err != nil {
		return nil, err
	}
	if shape.DType.IsUnsigned() {
		return f.signUnsigned(x, shape.DType)
	}
	return unaryOp("sign", x)
}

// Sin returns the Op that represents the output of the corresponding operation.
func (f *Function) Sin(x compute.Value) (compute.Value, error) {
	return unaryOp("sin", x)
}

// Sqrt returns the Op that represents the output of the corresponding operation.
func (f *Function) Sqrt(x compute.Value) (compute.Value, error) {
	return unaryOp("sqrt", x)
}

// Tanh returns the Op that represents the output of the corresponding operation.
func (f *Function) Tanh(x compute.Value) (compute.Value, error) {
	return unaryOp("tanh", x)
}

func binaryMathOp(op string, x, y compute.Value) (compute.Value, error) {
	xEl, err := pyelts.CastFrom(x)
	if err != nil {
		return nil, err
	}
	yEl, err := pyelts.CastFrom(y)
	if err != nil {
		return nil, err
	}
	return pyelts.NewE(tfmath.Mod().CallS(op, xEl.Obj, yEl.Obj))
}

// Max returns the element-wise highest value among the two.
func (f *Function) Max(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	return binaryMathOp("maximum", lhs, rhs)
}

// Min returns the element-wise smallest value among the two.
func (f *Function) Min(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	return binaryMathOp("minimum", lhs, rhs)
}

// Clamp returns the element-wise clamping of x to the range [min, max].
func (f *Function) Clamp(min, x, max compute.Value) (compute.Value, error) {
	clampedLow, err := f.Max(min, x)
	if err != nil {
		return nil, err
	}
	return f.Min(clampedLow, max)
}

var (
	powUintFunctionOnce  sync.Once
	powUintFunction      *gopy.Object
	powUintFunctionError error
)

func getPowUintFunction() (*gopy.Object, error) {
	powUintFunctionOnce.Do(func() {
		builtins, err := gopy.Import("builtins")
		if err != nil {
			powUintFunctionError = err
			return
		}
		namespace, err := builtins.CallS("dict")
		if err != nil {
			powUintFunctionError = err
			return
		}
		if _, err := namespace.CallS("__setitem__", "tf", tf.Mod().Object); err != nil {
			powUintFunctionError = err
			return
		}
		const powUintSource = `
def _gx_pow_uint(lhs, rhs):
  zero_lhs = tf.zeros_like(lhs)
  zero_rhs = tf.zeros_like(rhs)
  base = tf.math.add(lhs, zero_rhs)
  exponent = tf.math.add(rhs, zero_lhs)
  zero = tf.constant(0, dtype=base.dtype)
  one = tf.constant(1, dtype=base.dtype)
  accumulator = tf.math.add(tf.zeros_like(base), one)
  def condition(accumulated, current_base, current_exponent):
    del accumulated, current_base
    return tf.math.reduce_any(tf.math.not_equal(current_exponent, zero))
  def body(accumulated, current_base, current_exponent):
    has_bit = tf.math.not_equal(
        tf.bitwise.bitwise_and(current_exponent, one), zero
    )
    accumulated = tf.where(
        has_bit, tf.math.multiply(accumulated, current_base), accumulated
    )
    current_base = tf.math.multiply(current_base, current_base)
    current_exponent = tf.bitwise.right_shift(current_exponent, one)
    return accumulated, current_base, current_exponent
  return tf.while_loop(condition, body, [accumulator, base, exponent])[0]
`
		if _, err := builtins.CallS("exec", powUintSource, namespace); err != nil {
			powUintFunctionError = err
			return
		}
		powUintFunction, powUintFunctionError = namespace.CallS("__getitem__", "_gx_pow_uint")
	})
	return powUintFunction, powUintFunctionError
}

// powUnsigned computes unsigned integer exponentiation via tf.while_loop.
// TensorFlow's Pow OpDef omits uint32 and uint64, and XLA CPU's integer Pow
// expansion truncates exponents to 6 bits for odd bases with exponents >= 64.
// Pre-broadcasting lhs and rhs keeps shapes uniform for scalars, empty
// tensors, and dynamic dimensions across eager, tf.function, and XLA execution.
func powUnsigned(lhs, rhs compute.Value) (compute.Value, error) {
	lhsElement, err := pyelts.CastFrom(lhs)
	if err != nil {
		return nil, err
	}
	rhsElement, err := pyelts.CastFrom(rhs)
	if err != nil {
		return nil, err
	}
	powFunction, err := getPowUintFunction()
	if err != nil {
		return nil, err
	}
	return pyelts.NewE(powFunction.Call(lhsElement.Obj, rhsElement.Obj))
}

// Pow returns the Op that represents the output of the corresponding operation.
func (f *Function) Pow(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	lhsShape, err := f.bld.OpShape(lhs)
	if err != nil {
		return nil, err
	}
	rhsShape, err := f.bld.OpShape(rhs)
	if err != nil {
		return nil, err
	}
	if lhsShape.DType != rhsShape.DType {
		return nil, errors.Errorf("Pow: mismatched input dtypes %s and %s", lhsShape.DType, rhsShape.DType)
	}
	if lhsShape.DType.IsFloat() {
		return binaryMathOp("pow", lhs, rhs)
	}
	if lhsShape.DType == dtypes.Uint32 || lhsShape.DType == dtypes.Uint64 {
		return powUnsigned(lhs, rhs)
	}
	// TODO(b/592508094): Support signed integer Pow.
	return nil, errors.Wrapf(compute.ErrNotImplemented, "Pow: dtype %s not implemented for builder %T", lhsShape.DType, f.bld)
}

// Equal performs element-wise equality check, returns boolean results with the same dimensions as input.
func (f *Function) Equal(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	return binaryMathOp("equal", lhs, rhs)
}

// EqualTotalOrder returns the element-wise operation.
// Standard broadcasting rules apply (see documentation).
func (f *Function) EqualTotalOrder(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	return binaryMathOp("equal", lhs, rhs)
}

// NotEqual performs element-wise inequality check, returns boolean results with the same dimensions as input.
func (f *Function) NotEqual(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	return binaryMathOp("not_equal", lhs, rhs)
}

// NotEqualTotalOrder returns the element-wise operation.
// Standard broadcasting rules apply (see documentation).
func (f *Function) NotEqualTotalOrder(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	return binaryMathOp("not_equal", lhs, rhs)
}

// LessThan performs element-wise comparison, returns boolean results with the same dimensions as input.
func (f *Function) LessThan(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	return binaryMathOp("less", lhs, rhs)
}

// LessThanTotalOrder returns the element-wise operation.
// Standard broadcasting rules apply (see documentation).
func (f *Function) LessThanTotalOrder(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	return binaryMathOp("less", lhs, rhs)
}

// LessOrEqual performs element-wise comparison, returns boolean results with the same dimensions as input.
func (f *Function) LessOrEqual(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	return binaryMathOp("less_equal", lhs, rhs)
}

// LessOrEqualTotalOrder returns the element-wise operation.
// Standard broadcasting rules apply (see documentation).
func (f *Function) LessOrEqualTotalOrder(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	return binaryMathOp("less_equal", lhs, rhs)
}

// GreaterThan performs element-wise comparison, returns boolean results with the same dimensions as input.
func (f *Function) GreaterThan(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	return binaryMathOp("greater", lhs, rhs)
}

// GreaterThanTotalOrder returns the element-wise operation.
// Standard broadcasting rules apply (see documentation).
func (f *Function) GreaterThanTotalOrder(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	return binaryMathOp("greater", lhs, rhs)
}

// GreaterOrEqual performs element-wise comparison, returns boolean results with the same dimensions as input.
func (f *Function) GreaterOrEqual(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	return binaryMathOp("greater_equal", lhs, rhs)
}

// GreaterOrEqualTotalOrder returns the element-wise operation.
// Standard broadcasting rules apply (see documentation).
func (f *Function) GreaterOrEqualTotalOrder(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	return binaryMathOp("greater_equal", lhs, rhs)
}

func toSignedIndex(obj *gopy.Object, dtype, targetDType dtypes.DType) (*gopy.Object, error) {
	if !dtype.IsInt() {
		return nil, errors.Errorf("index must have an integer dtype, got %s", dtype)
	}
	if dtype == targetDType {
		return obj, nil
	}
	if dtype == dtypes.Uint64 {
		// Cap at math.MaxInt64 before casting so values >= 2^63 clamp to the
		// upper bound instead of wrapping negative.
		tfUint64, err := tfDType(dtypes.Uint64)
		if err != nil {
			return nil, err
		}
		maxInt64, err := tf.Mod().CallS("constant", uint64(math.MaxInt64), tfUint64)
		if err != nil {
			return nil, err
		}
		obj, err = tfmath.Mod().CallS("minimum", obj, maxInt64)
		if err != nil {
			return nil, err
		}
	}
	tfTarget, err := tfDType(targetDType)
	if err != nil {
		return nil, err
	}
	return tf.Mod().CallS("cast", obj, tfTarget)
}

func clampIndicesToWindow(indices, axisDims, windowDims, tfTargetType *gopy.Object) (*gopy.Object, error) {
	zero, err := tf.Mod().CallS("constant", 0, tfTargetType)
	if err != nil {
		return nil, err
	}
	upperBound, err := tfmath.Mod().CallS("subtract", axisDims, windowDims)
	if err != nil {
		return nil, err
	}
	maxIndex, err := tfmath.Mod().CallS("maximum", upperBound, zero)
	if err != nil {
		return nil, err
	}
	clampedMax, err := tfmath.Mod().CallS("minimum", indices, maxIndex)
	if err != nil {
		return nil, err
	}
	return tfmath.Mod().CallS("maximum", clampedMax, zero)
}

func isIdentityPermutation(permutation []int) bool {
	for index, axis := range permutation {
		if axis != index {
			return false
		}
	}
	return true
}

func normalizeGatherStartIndices(indicesObj *gopy.Object, indicesRank, indexVectorAxis int) (*gopy.Object, error) {
	if indexVectorAxis == indicesRank {
		return tf.Mod().CallS("expand_dims", indicesObj, -1)
	}
	if indexVectorAxis < indicesRank-1 {
		permutation := make([]int, 0, indicesRank)
		for axis := range indicesRank {
			if axis != indexVectorAxis {
				permutation = append(permutation, axis)
			}
		}
		permutation = append(permutation, indexVectorAxis)
		return tf.Mod().CallS("transpose", indicesObj, permutation)
	}
	return indicesObj, nil
}

// gatherMultiAxis flattens the leading indexCount indexed axes of operandObject
// and linearizes gatherIndices so multi-axis lookups run through tf.gather
// instead of tf.gather_nd. Unlike tf.gather_nd, tf.gather supports zero-sized
// trailing dimensions and rank-0 gradients on TensorFlow CPU.
func gatherMultiAxis(operandObject, gatherIndices, operandDimensions, indexedDimensions *gopy.Object, indexCount, unindexedRank int) (*gopy.Object, error) {
	unstackedDimensions, err := tf.Mod().CallS("unstack", indexedDimensions, indexCount)
	if err != nil {
		return nil, err
	}
	dimensionParts, err := unstackedDimensions.GoSlice()
	if err != nil {
		return nil, err
	}
	unstackedIndices, err := tf.Mod().CallSKwargs("unstack", map[string]any{"axis": -1}, gatherIndices, indexCount)
	if err != nil {
		return nil, err
	}
	indexParts, err := unstackedIndices.GoSlice()
	if err != nil {
		return nil, err
	}
	flattenedIndex := indexParts[0]
	flattenedSize := dimensionParts[0]
	for axisIndex := 1; axisIndex < indexCount; axisIndex++ {
		scaledIndex, err := tfmath.Mod().CallS("multiply", flattenedIndex, dimensionParts[axisIndex])
		if err != nil {
			return nil, err
		}
		flattenedIndex, err = tfmath.Mod().CallS("add", scaledIndex, indexParts[axisIndex])
		if err != nil {
			return nil, err
		}
		flattenedSize, err = tfmath.Mod().CallS("multiply", flattenedSize, dimensionParts[axisIndex])
		if err != nil {
			return nil, err
		}
	}
	flattenedShape, err := tf.Mod().CallS("expand_dims", flattenedSize, 0)
	if err != nil {
		return nil, err
	}
	if unindexedRank > 0 {
		trailingDimensions, err := tf.Mod().CallS("slice", operandDimensions, []int{indexCount}, []int{unindexedRank})
		if err != nil {
			return nil, err
		}
		flattenedShape, err = tf.Mod().CallS("concat", []*gopy.Object{flattenedShape, trailingDimensions}, 0)
		if err != nil {
			return nil, err
		}
	}
	flattenedOperand, err := tf.Mod().CallS("reshape", operandObject, flattenedShape)
	if err != nil {
		return nil, err
	}
	return tf.Mod().CallS("gather", flattenedOperand, flattenedIndex)
}

// Gather returns the Op that gathers slices from operand at the indices specified by startIndices.
func (f *Function) Gather(operand, startIndices compute.Value, indexVectorAxis int, offsetOutputAxes, collapsedSliceAxes, startIndexMap, sliceSizes []int, indicesAreSorted bool) (compute.Value, error) {
	opEl, err := pyelts.CastFrom(operand)
	if err != nil {
		return nil, err
	}
	indicesEl, err := pyelts.CastFrom(startIndices)
	if err != nil {
		return nil, err
	}
	operandShape, err := f.bld.OpShape(operand)
	if err != nil {
		return nil, err
	}
	operandRank := operandShape.Rank()
	if len(sliceSizes) != operandRank {
		return nil, errors.Errorf("Gather: sliceSizes length (%d) must match operand rank (%d)", len(sliceSizes), operandRank)
	}
	k := len(startIndexMap)
	if k == 0 || k > operandRank {
		return nil, errors.Errorf("Gather: unsupported startIndexMap length %d for operand rank %d", k, operandRank)
	}
	indexedAxes := make([]bool, operandRank)
	for indexPosition, axis := range startIndexMap {
		if axis < 0 || axis >= operandRank || indexedAxes[axis] {
			return nil, errors.Errorf("Gather: startIndexMap[%d]=%d invalid or duplicate for operand rank %d", indexPosition, axis, operandRank)
		}
		if sliceSizes[axis] != 1 {
			return nil, errors.Errorf("Gather: indexed axis %d has sliceSize %d, want 1", axis, sliceSizes[axis])
		}
		indexedAxes[axis] = true
	}
	collapsedAxes := make([]bool, operandRank)
	for _, axis := range collapsedSliceAxes {
		if axis < 0 || axis >= operandRank || collapsedAxes[axis] {
			return nil, errors.Errorf("Gather: invalid or duplicate collapsedSliceAxis %d for operand rank %d", axis, operandRank)
		}
		if sliceSizes[axis] != 1 {
			return nil, errors.Errorf("Gather: collapsed axis %d has sliceSize %d, want 1", axis, sliceSizes[axis])
		}
		collapsedAxes[axis] = true
	}
	if len(collapsedSliceAxes)+len(offsetOutputAxes) != operandRank {
		return nil, errors.Errorf("Gather: len(collapsedSliceAxes) (%d) + len(offsetOutputAxes) (%d) must equal operand rank (%d)", len(collapsedSliceAxes), len(offsetOutputAxes), operandRank)
	}
	for axis := range operandRank {
		if sliceSizes[axis] < 0 && sliceSizes[axis] != shapes.DynamicDim {
			return nil, errors.Errorf("Gather: unsupported sliceSize %d for axis %d", sliceSizes[axis], axis)
		}
	}
	indicesShape, err := f.bld.OpShape(startIndices)
	if err != nil {
		return nil, err
	}
	indicesRank := indicesShape.Rank()
	if indexVectorAxis < 0 || indexVectorAxis > indicesRank {
		return nil, errors.Errorf("Gather: indexVectorAxis %d out of range [0, %d]", indexVectorAxis, indicesRank)
	}
	batchRank := indicesRank
	if indexVectorAxis < indicesRank {
		batchRank--
		if vectorSize := indicesShape.Dimensions[indexVectorAxis]; vectorSize != shapes.DynamicDim && vectorSize != k {
			return nil, errors.Errorf("Gather: startIndexMap length (%d) must match index vector size (%d)", k, vectorSize)
		}
	} else if k != 1 {
		return nil, errors.Errorf("Gather: implicit indexVectorAxis %d requires startIndexMap length 1, got %d", indexVectorAxis, k)
	}
	outputRank := batchRank + len(offsetOutputAxes)
	offsetSeen := make([]bool, outputRank)
	for _, axis := range offsetOutputAxes {
		if axis < 0 || axis >= outputRank || offsetSeen[axis] {
			return nil, errors.Errorf("Gather: invalid or duplicate offsetOutputAxis %d for output rank %d", axis, outputRank)
		}
		offsetSeen[axis] = true
	}
	operandObject := opEl.Obj
	sliceBounds := slices.Repeat([]int{-1}, operandRank)
	needsSlice := false
	var squeezeAxes []int
	for axis := range operandRank {
		if indexedAxes[axis] {
			continue
		}
		// NOMUTANTS(LCR): Fast-path optimization skipping full-axis tf.slice when sliceSizes matches operand dimension; output values are identical.
		if sliceSizes[axis] != shapes.DynamicDim && sliceSizes[axis] != operandShape.Dimensions[axis] {
			sliceBounds[axis] = sliceSizes[axis]
			needsSlice = true
		}
		if collapsedAxes[axis] {
			squeezeAxes = append(squeezeAxes, axis)
		}
	}
	if needsSlice {
		operandObject, err = tf.Mod().CallS("slice", operandObject, make([]int, operandRank), sliceBounds)
		if err != nil {
			return nil, err
		}
	}
	if len(squeezeAxes) > 0 {
		operandObject, err = tf.Mod().CallS("squeeze", operandObject, squeezeAxes)
		if err != nil {
			return nil, err
		}
	}
	indicesObj, err := normalizeGatherStartIndices(indicesEl.Obj, indicesRank, indexVectorAxis)
	if err != nil {
		return nil, err
	}
	targetDType := dtypes.Int64
	if k == 1 && indicesShape.DType == dtypes.Int32 {
		// Multi-axis indexing uses int64 so flattened axis products and linear
		// strides cannot overflow int32.
		targetDType = dtypes.Int32
	}
	tfTargetType, err := tfDType(targetDType)
	if err != nil {
		return nil, err
	}
	indicesObj, err = toSignedIndex(indicesObj, indicesShape.DType, targetDType)
	if err != nil {
		return nil, err
	}
	positionInOperand := make([]int, operandRank)
	remainingUnindexedAxes := make([]int, 0, operandRank-k)
	currentPosition := 0
	for axis := range operandRank {
		if !indexedAxes[axis] && collapsedAxes[axis] {
			continue
		}
		positionInOperand[axis] = currentPosition
		currentPosition++
		if !indexedAxes[axis] {
			remainingUnindexedAxes = append(remainingUnindexedAxes, axis)
		}
	}
	operandPermutation := make([]int, 0, currentPosition)
	for _, axis := range startIndexMap {
		operandPermutation = append(operandPermutation, positionInOperand[axis])
	}
	for _, axis := range remainingUnindexedAxes {
		operandPermutation = append(operandPermutation, positionInOperand[axis])
	}
	if !isIdentityPermutation(operandPermutation) {
		operandObject, err = tf.Mod().CallS("transpose", operandObject, operandPermutation)
		if err != nil {
			return nil, err
		}
	}
	operandDims, err := tf.Mod().CallS("shape", operandObject, tfTargetType)
	if err != nil {
		return nil, err
	}
	indexedDims, err := tf.Mod().CallS("slice", operandDims, []int{0}, []int{k})
	if err != nil {
		return nil, err
	}
	one, err := tf.Mod().CallS("constant", 1, tfTargetType)
	if err != nil {
		return nil, err
	}
	clampedIndices, err := clampIndicesToWindow(indicesObj, indexedDims, one, tfTargetType)
	if err != nil {
		return nil, err
	}
	var gathered *gopy.Object
	if k == 1 {
		var squeezedIndices *gopy.Object
		squeezedIndices, err = tf.Mod().CallS("squeeze", clampedIndices, []int{-1})
		if err != nil {
			return nil, err
		}
		gathered, err = tf.Mod().CallS("gather", operandObject, squeezedIndices)
	} else {
		gathered, err = gatherMultiAxis(operandObject, clampedIndices, operandDims, indexedDims, k, len(remainingUnindexedAxes))
	}
	if err != nil {
		return nil, err
	}
	operandAxisPosition := make([]int, operandRank)
	nextPosition := batchRank
	for _, axis := range remainingUnindexedAxes {
		operandAxisPosition[axis] = nextPosition
		nextPosition++
	}
	for _, axis := range startIndexMap {
		if !collapsedAxes[axis] {
			operandAxisPosition[axis] = nextPosition
			nextPosition++
			gathered, err = tf.Mod().CallS("expand_dims", gathered, -1)
			if err != nil {
				return nil, err
			}
		}
	}
	nonCollapsedAxes := make([]int, 0, len(offsetOutputAxes))
	for axis := range operandRank {
		if !collapsedAxes[axis] {
			nonCollapsedAxes = append(nonCollapsedAxes, axis)
		}
	}
	outputPermutation := slices.Repeat([]int{-1}, outputRank)
	for offsetIndex, outputAxis := range offsetOutputAxes {
		outputPermutation[outputAxis] = operandAxisPosition[nonCollapsedAxes[offsetIndex]]
	}
	batchCursor := 0
	for outputAxis := range outputRank {
		if outputPermutation[outputAxis] < 0 {
			outputPermutation[outputAxis] = batchCursor
			batchCursor++
		}
	}
	if !isIdentityPermutation(outputPermutation) {
		gathered, err = tf.Mod().CallS("transpose", gathered, outputPermutation)
		if err != nil {
			return nil, err
		}
	}
	return pyelts.New(gathered), nil
}

func stackStartIndices(bld *Builder, startIndices []compute.Value) (*gopy.Object, dtypes.DType, error) {
	elements := make([]*pyelts.Element, len(startIndices))
	indexShapes := make([]shapes.Shape, len(startIndices))
	targetDType := dtypes.Int32
	for i, index := range startIndices {
		var err error
		elements[i], err = pyelts.CastFrom(index)
		if err != nil {
			return nil, dtypes.InvalidDType, err
		}
		indexShapes[i], err = bld.OpShape(index)
		if err != nil {
			return nil, dtypes.InvalidDType, err
		}
		if !indexShapes[i].IsScalar() {
			return nil, dtypes.InvalidDType, errors.Errorf("DynamicUpdateSlice: startIndices[%d] has shape %s, want scalar", i, indexShapes[i])
		}
		if indexShapes[i].DType != dtypes.Int32 {
			targetDType = dtypes.Int64
		}
	}

	converted := make([]*gopy.Object, len(startIndices))
	for i := range startIndices {
		var err error
		converted[i], err = toSignedIndex(elements[i].Obj, indexShapes[i].DType, targetDType)
		if err != nil {
			return nil, dtypes.InvalidDType, err
		}
	}
	stacked, err := tf.Mod().CallS("stack", converted)
	if err != nil {
		return nil, dtypes.InvalidDType, err
	}
	return stacked, targetDType, nil
}

// DynamicUpdateSlice updates operand with update at the clamped startIndices position.
func (f *Function) DynamicUpdateSlice(operand, update compute.Value, startIndices []compute.Value) (compute.Value, error) {
	operandElement, err := pyelts.CastFrom(operand)
	if err != nil {
		return nil, err
	}
	updateElement, err := pyelts.CastFrom(update)
	if err != nil {
		return nil, err
	}
	operandShape, err := f.bld.OpShape(operand)
	if err != nil {
		return nil, err
	}
	updateShape, err := f.bld.OpShape(update)
	if err != nil {
		return nil, err
	}
	if operandShape.DType != updateShape.DType {
		return nil, errors.Errorf("DynamicUpdateSlice: operand dtype %s does not match update dtype %s", operandShape.DType, updateShape.DType)
	}
	rank := operandShape.Rank()
	if rank == 0 {
		return nil, errors.Errorf("DynamicUpdateSlice: operand must have rank >= 1")
	}
	if updateShape.Rank() != rank {
		return nil, errors.Errorf("DynamicUpdateSlice: operand rank %d does not match update rank %d", rank, updateShape.Rank())
	}
	if len(startIndices) != rank {
		return nil, errors.Errorf("DynamicUpdateSlice: got %d startIndices for rank-%d operand", len(startIndices), rank)
	}
	for i := range rank {
		operandDim := operandShape.Dimensions[i]
		updateDim := updateShape.Dimensions[i]
		if operandDim >= 0 && updateDim >= 0 && updateDim > operandDim {
			return nil, errors.Errorf("DynamicUpdateSlice: update dimension %d (%d) exceeds operand dimension (%d)", i, updateDim, operandDim)
		}
	}

	startsObj, targetDType, err := stackStartIndices(f.bld, startIndices)
	if err != nil {
		return nil, err
	}
	tfTargetType, err := tfDType(targetDType)
	if err != nil {
		return nil, err
	}
	operandDims, err := tf.Mod().CallS("shape", operandElement.Obj, tfTargetType)
	if err != nil {
		return nil, err
	}
	updateDims, err := tf.Mod().CallS("shape", updateElement.Obj, tfTargetType)
	if err != nil {
		return nil, err
	}
	clampedStarts, err := clampIndicesToWindow(startsObj, operandDims, updateDims, tfTargetType)
	if err != nil {
		return nil, err
	}
	unstackedStarts, err := tf.Mod().CallS("unstack", clampedStarts, rank)
	if err != nil {
		return nil, err
	}
	startList, err := unstackedStarts.GoSlice()
	if err != nil {
		return nil, err
	}

	// Trailing axes where update matches a non-empty static operand dimension
	// always clamp to start index 0 and overwrite the full axis, so
	// tensor_scatter_nd_update can scatter whole trailing slices directly.
	// Zero-sized and dynamic axes remain in scatterRank so empty outputs always
	// pair with empty scatter indices and updates.
	scatterRank := rank
	for scatterRank > 1 {
		operandDim := operandShape.Dimensions[scatterRank-1]
		updateDim := updateShape.Dimensions[scatterRank-1]
		if operandDim > 0 && updateDim == operandDim {
			scatterRank--
		} else {
			break
		}
	}

	unstackedUpdateDims, err := tf.Mod().CallS("unstack", updateDims, rank)
	if err != nil {
		return nil, err
	}
	updateDimList, err := unstackedUpdateDims.GoSlice()
	if err != nil {
		return nil, err
	}
	var broadcastShape *gopy.Object
	if scatterRank > 1 {
		broadcastShape, err = tf.Mod().CallS("slice", updateDims, []int{0}, []int{scatterRank})
		if err != nil {
			return nil, err
		}
	}

	coords := make([]*gopy.Object, scatterRank)
	for i := range scatterRank {
		axisRange, err := tf.Mod().CallS("range", 0, updateDimList[i], 1, tfTargetType)
		if err != nil {
			return nil, err
		}
		coord, err := tfmath.Mod().CallS("add", axisRange, startList[i])
		if err != nil {
			return nil, err
		}
		if scatterRank > 1 {
			reshapeDims := slices.Repeat([]int{1}, scatterRank)
			reshapeDims[i] = -1
			coord, err = tf.Mod().CallS("reshape", coord, reshapeDims)
			if err != nil {
				return nil, err
			}
			coord, err = tf.Mod().CallS("broadcast_to", coord, broadcastShape)
			if err != nil {
				return nil, err
			}
		}
		coords[i] = coord
	}

	indices, err := tf.Mod().CallS("stack", coords, scatterRank)
	if err != nil {
		return nil, err
	}
	return pyelts.NewE(tf.Mod().CallS("tensor_scatter_nd_update", operandElement.Obj, indices, updateElement.Obj))
}

func isIdentityPerm(perm []int) bool {
	for i, axis := range perm {
		if axis != i {
			return false
		}
	}
	return true
}

func invertPerm(perm []int) []int {
	inv := make([]int, len(perm))
	for i, axis := range perm {
		inv[axis] = i
	}
	return inv
}

func scatterWindowDimsMatchFull(operandShape, updatesShape shapes.Shape, updateWindowAxes, operandWindowAxes []int) bool {
	for i, uAxis := range updateWindowAxes {
		oAxis := operandWindowAxes[i]
		uDim := updatesShape.Dimensions[uAxis]
		oDim := operandShape.Dimensions[oAxis]
		if uDim != shapes.DynamicDim && oDim != shapes.DynamicDim {
			if uDim != oDim {
				return false
			}
			continue
		}
		if uDim == shapes.DynamicDim && oDim == shapes.DynamicDim &&
			updatesShape.AxisName(uAxis) != "" &&
			updatesShape.AxisName(uAxis) == operandShape.AxisName(oAxis) {
			continue
		}
		return false
	}
	return true
}

func (f *Function) scatterOp(
	opName, tfOp string,
	operand, scatterIndices, updates compute.Value,
	indexVectorAxis int,
	updateWindowAxes, insertedWindowAxes, scatterAxesToOperandAxes []int,
) (compute.Value, error) {
	operandShape, err := f.bld.OpShape(operand)
	if err != nil {
		return nil, err
	}
	indicesShape, err := f.bld.OpShape(scatterIndices)
	if err != nil {
		return nil, err
	}
	updatesShape, err := f.bld.OpShape(updates)
	if err != nil {
		return nil, err
	}
	if _, err := shapeinference.Scatter(
		operandShape,
		indicesShape,
		updatesShape,
		indexVectorAxis,
		updateWindowAxes,
		insertedWindowAxes,
		scatterAxesToOperandAxes,
	); err != nil {
		return nil, errors.Wrap(err, opName)
	}

	opRank := operandShape.Rank()
	seenInserted := make([]bool, opRank)
	for _, axis := range insertedWindowAxes {
		if seenInserted[axis] {
			return nil, errors.Errorf("%s: duplicate axis %d in insertedWindowAxes", opName, axis)
		}
		seenInserted[axis] = true
	}
	seenScatter := make([]bool, opRank)
	for _, axis := range scatterAxesToOperandAxes {
		if seenScatter[axis] {
			return nil, errors.Errorf("%s: duplicate axis %d in scatterAxesToOperandAxes", opName, axis)
		}
		seenScatter[axis] = true
	}

	if slices.Contains(updatesShape.Dimensions, 0) || slices.Contains(indicesShape.Dimensions, 0) {
		return f.Identity(operand)
	}

	operandEl, err := pyelts.CastFrom(operand)
	if err != nil {
		return nil, err
	}
	indicesEl, err := pyelts.CastFrom(scatterIndices)
	if err != nil {
		return nil, err
	}
	updatesEl, err := pyelts.CastFrom(updates)
	if err != nil {
		return nil, err
	}

	targetIdxDType := dtypes.Int64
	if indicesShape.DType == dtypes.Int32 {
		targetIdxDType = dtypes.Int32
	}
	indicesObj, err := toSignedIndex(indicesEl.Obj, indicesShape.DType, targetIdxDType)
	if err != nil {
		return nil, errors.Wrap(err, opName)
	}

	// Canonicalize indices to [batch..., indexVector] with at least one batch axis.
	indicesRank := indicesShape.Rank()
	numBatchAxes := indicesRank - 1
	if indexVectorAxis == indicesRank {
		numBatchAxes = indicesRank
		indicesObj, err = tf.Mod().CallS("expand_dims", indicesObj, -1)
		if err != nil {
			return nil, err
		}
	} else if indexVectorAxis != indicesRank-1 {
		perm := make([]int, 0, indicesRank)
		for axis := range indicesRank {
			if axis != indexVectorAxis {
				perm = append(perm, axis)
			}
		}
		perm = append(perm, indexVectorAxis)
		indicesObj, err = tf.Mod().CallS("transpose", indicesObj, perm)
		if err != nil {
			return nil, err
		}
	}
	addedUnitBatch := false
	if numBatchAxes == 0 {
		addedUnitBatch = true
		indicesObj, err = tf.Mod().CallS("expand_dims", indicesObj, 0)
		if err != nil {
			return nil, err
		}
	}

	// Canonicalize updates to [batch..., updateWindow...] with at least one batch axis.
	updatesRank := updatesShape.Rank()
	isUpdateWinAxis := make([]bool, updatesRank)
	for _, axis := range updateWindowAxes {
		isUpdateWinAxis[axis] = true
	}
	updPerm := make([]int, 0, updatesRank)
	for axis := range updatesRank {
		if !isUpdateWinAxis[axis] {
			updPerm = append(updPerm, axis)
		}
	}
	updPerm = append(updPerm, updateWindowAxes...)
	updatesObj := updatesEl.Obj
	if !isIdentityPerm(updPerm) {
		updatesObj, err = tf.Mod().CallS("transpose", updatesObj, updPerm)
		if err != nil {
			return nil, err
		}
	}
	if addedUnitBatch {
		updatesObj, err = tf.Mod().CallS("expand_dims", updatesObj, 0)
		if err != nil {
			return nil, err
		}
	}

	operandWindowAxes := make([]int, 0, opRank-len(insertedWindowAxes))
	for axis := range opRank {
		if !seenInserted[axis] {
			operandWindowAxes = append(operandWindowAxes, axis)
		}
	}

	// Fast path: scatterAxesToOperandAxes is a permutation of insertedWindowAxes
	// and every window axis spans the full operand axis, so permuting the operand
	// lets TensorFlow scatter whole slices directly.
	scatterMatchesInserted := len(scatterAxesToOperandAxes) > 0 && len(scatterAxesToOperandAxes) == len(insertedWindowAxes)
	if scatterMatchesInserted {
		for _, axis := range scatterAxesToOperandAxes {
			if !seenInserted[axis] {
				scatterMatchesInserted = false
				break
			}
		}
	}
	scatterKwargs := map[string]any{"bad_indices_policy": "IGNORE"}
	if scatterMatchesInserted && scatterWindowDimsMatchFull(operandShape, updatesShape, updateWindowAxes, operandWindowAxes) {
		opPerm := append(slices.Clone(scatterAxesToOperandAxes), operandWindowAxes...)
		opObj := operandEl.Obj
		if !isIdentityPerm(opPerm) {
			opObj, err = tf.Mod().CallS("transpose", opObj, opPerm)
			if err != nil {
				return nil, err
			}
		}
		resObj, err := tf.Mod().CallSKwargs(tfOp, scatterKwargs, opObj, indicesObj, updatesObj)
		if err != nil {
			return nil, err
		}
		if !isIdentityPerm(opPerm) {
			resObj, err = tf.Mod().CallS("transpose", resObj, invertPerm(opPerm))
			if err != nil {
				return nil, err
			}
		}
		return pyelts.New(resObj), nil
	}

	// General path: expand every update element to its full rank-opRank
	// coordinate vector in operand so partial windows and non-inserted indexed
	// axes lower directly to tensor_scatter_nd_*.
	if opRank == 0 {
		return nil, errors.Errorf("%s: rank-0 operand is not supported", opName)
	}
	effBatchRank := numBatchAxes
	if addedUnitBatch {
		effBatchRank = 1
	}
	winRank := len(updateWindowAxes)
	totalRank := effBatchRank + winRank

	tfIndexType, err := tfDType(targetIdxDType)
	if err != nil {
		return nil, err
	}
	updatesDimsObj, err := tf.Mod().CallS("shape", updatesObj, tfIndexType)
	if err != nil {
		return nil, err
	}
	unstackedUpdDims, err := tf.Mod().CallS("unstack", updatesDimsObj, totalRank)
	if err != nil {
		return nil, err
	}
	updDimList, err := unstackedUpdDims.GoSlice()
	if err != nil {
		return nil, err
	}

	scatterAxisIdx := slices.Repeat([]int{-1}, opRank)
	for j, oAxis := range scatterAxesToOperandAxes {
		scatterAxisIdx[oAxis] = j
	}
	winAxisIdx := slices.Repeat([]int{-1}, opRank)
	for w, oAxis := range operandWindowAxes {
		winAxisIdx[oAxis] = w
	}

	var idxSliceList []*gopy.Object
	if len(scatterAxesToOperandAxes) > 0 {
		unstackedIdx, err := tf.Mod().CallSKwargs("unstack", map[string]any{
			"num":  len(scatterAxesToOperandAxes),
			"axis": effBatchRank,
		}, indicesObj)
		if err != nil {
			return nil, err
		}
		idxSliceList, err = unstackedIdx.GoSlice()
		if err != nil {
			return nil, err
		}
	}

	coords := make([]*gopy.Object, opRank)
	for oAxis := range opRank {
		var coord *gopy.Object
		if j := scatterAxisIdx[oAxis]; j >= 0 {
			coord = idxSliceList[j]
			for range winRank {
				coord, err = tf.Mod().CallS("expand_dims", coord, -1)
				if err != nil {
					return nil, err
				}
			}
		}
		if w := winAxisIdx[oAxis]; w >= 0 {
			axisRange, err := tf.Mod().CallS("range", 0, updDimList[effBatchRank+w], 1, tfIndexType)
			if err != nil {
				return nil, err
			}
			reshapeDims := slices.Repeat([]int{1}, totalRank)
			reshapeDims[effBatchRank+w] = -1
			winCoord, err := tf.Mod().CallS("reshape", axisRange, reshapeDims)
			if err != nil {
				return nil, err
			}
			if coord == nil {
				coord = winCoord
			} else {
				coord, err = tfmath.Mod().CallS("add", coord, winCoord)
				if err != nil {
					return nil, err
				}
			}
		}
		if coord == nil {
			coord, err = tf.Mod().CallS("zeros", updatesDimsObj, tfIndexType)
			if err != nil {
				return nil, err
			}
		} else {
			coord, err = tf.Mod().CallS("broadcast_to", coord, updatesDimsObj)
			if err != nil {
				return nil, err
			}
		}
		coords[oAxis] = coord
	}
	fullIndices, err := tf.Mod().CallS("stack", coords, totalRank)
	if err != nil {
		return nil, err
	}
	return pyelts.NewE(tf.Mod().CallSKwargs(tfOp, scatterKwargs, operandEl.Obj, fullIndices, updatesObj))
}

// ScatterSum scatters values from updates pointed by scatterIndices into operand by addition.
func (f *Function) ScatterSum(
	operand, scatterIndices, updates compute.Value,
	indexVectorAxis int,
	updateWindowAxes, insertedWindowAxes, scatterAxesToOperandAxes []int,
	indicesAreSorted, uniqueIndices bool,
) (compute.Value, error) {
	return f.scatterOp(
		"ScatterSum", "tensor_scatter_nd_add",
		operand, scatterIndices, updates,
		indexVectorAxis, updateWindowAxes, insertedWindowAxes, scatterAxesToOperandAxes,
	)
}

// ScatterMax scatters values from updates pointed by scatterIndices into operand by taking the maximum.
func (f *Function) ScatterMax(
	operand, scatterIndices, updates compute.Value,
	indexVectorAxis int,
	updateWindowAxes, insertedWindowAxes, scatterAxesToOperandAxes []int,
	indicesAreSorted, uniqueIndices bool,
) (compute.Value, error) {
	return f.scatterOp(
		"ScatterMax", "tensor_scatter_nd_max",
		operand, scatterIndices, updates,
		indexVectorAxis, updateWindowAxes, insertedWindowAxes, scatterAxesToOperandAxes,
	)
}

// ScatterMin scatters values from updates pointed by scatterIndices into operand by taking the minimum.
func (f *Function) ScatterMin(
	operand, scatterIndices, updates compute.Value,
	indexVectorAxis int,
	updateWindowAxes, insertedWindowAxes, scatterAxesToOperandAxes []int,
	indicesAreSorted, uniqueIndices bool,
) (compute.Value, error) {
	return f.scatterOp(
		"ScatterMin", "tensor_scatter_nd_min",
		operand, scatterIndices, updates,
		indexVectorAxis, updateWindowAxes, insertedWindowAxes, scatterAxesToOperandAxes,
	)
}

// Iota creates a constant of the given shape with increasing numbers (starting from 0)
// on the given axis.
func (f *Function) Iota(shape shapes.Shape, iotaAxis int) (compute.Value, error) {
	if iotaAxis < 0 || iotaAxis >= shape.Rank() {
		return nil, errors.Errorf("Iota: iotaAxis (%d) must be in the range [0, %d)", iotaAxis, shape.Rank())
	}
	dtype, err := tfDType(shape.DType)
	if err != nil {
		return nil, err
	}
	rangeDType := dtype
	if shape.DType.IsUnsigned() {
		// TensorFlow's CPU/GPU Range kernels omit unsigned integer dtypes; build
		// the 1D ramp in int64 and cast to the target unsigned dtype.
		rangeDType, err = tfDType(dtypes.Int64)
		if err != nil {
			return nil, err
		}
	}
	x, err := tf.Mod().CallS("range", 0, shape.Dimensions[iotaAxis], 1, rangeDType)
	if err != nil {
		return nil, err
	}
	if shape.DType.IsUnsigned() {
		x, err = tf.Mod().CallS("cast", x, dtype)
		if err != nil {
			return nil, err
		}
	}
	reshapeDims := make([]int, shape.Rank())
	for i := range reshapeDims {
		reshapeDims[i] = 1
	}
	reshapeDims[iotaAxis] = shape.Dimensions[iotaAxis]
	x, err = tf.Mod().CallS("reshape", x, reshapeDims)
	if err != nil {
		return nil, err
	}
	return pyelts.NewE(tf.Mod().CallS("broadcast_to", x, shape.Dimensions))
}

// Concatenate operands on the given axis.
func (f *Function) Concatenate(axis int, operands ...compute.Value) (compute.Value, error) {
	values := make([]*gopy.Object, len(operands))
	for i, op := range operands {
		el, err := pyelts.CastFrom(op)
		if err != nil {
			return nil, err
		}
		values[i] = el.Obj
	}
	return pyelts.NewE(tf.Mod().CallS("concat", values, axis))
}

// Reshape reshapes x to the new dimensions.
// Total size cannot change, it's just a "reinterpretation" of the same flat data.
// The dtype remains the same, see ConvertDType to actually convert the values.
func (f *Function) Reshape(x compute.Value, dimensions ...int) (compute.Value, error) {
	xEl, err := pyelts.CastFrom(x)
	if err != nil {
		return nil, err
	}
	return pyelts.NewE(tf.Mod().CallS("reshape", xEl.Obj, dimensions))
}

// Identity returns an Op whose output is the same as its input.
func (f *Function) Identity(x compute.Value) (compute.Value, error) {
	xEl, err := pyelts.CastFrom(x)
	if err != nil {
		return nil, err
	}
	return pyelts.NewE(tf.Mod().CallS("identity", xEl.Obj))
}

// Reverse returns x with the values for the given dimensions reversed.
func (f *Function) Reverse(x compute.Value, axes ...int) (compute.Value, error) {
	xShape, err := f.bld.OpShape(x)
	if err != nil {
		return nil, err
	}
	rank := xShape.Rank()
	seen := make([]bool, rank)
	for _, axis := range axes {
		if axis < 0 || axis >= rank {
			return nil, errors.Errorf("Reverse: axis %d out of range for rank %d", axis, rank)
		}
		if seen[axis] {
			return nil, errors.Errorf("Reverse: duplicate axis %d", axis)
		}
		seen[axis] = true
	}
	if len(axes) == 0 {
		return f.Identity(x)
	}
	xEl, err := pyelts.CastFrom(x)
	if err != nil {
		return nil, err
	}
	return pyelts.NewE(tf.Mod().CallS("reverse", xEl.Obj, axes))
}

// ConvertDType of x to dtype.
func (f *Function) ConvertDType(x compute.Value, dtype dtypes.DType) (compute.Value, error) {
	xEl, err := pyelts.CastFrom(x)
	if err != nil {
		return nil, err
	}
	tfType, err := tfDType(dtype)
	if err != nil {
		return nil, err
	}
	return pyelts.NewE(tf.Mod().CallS("cast", xEl.Obj, tfType))
}

func (f *Function) splitUint64ToUint32(val, mask32, shift32 compute.Value) (lo, hi compute.Value, err error) {
	lo64, err := f.BitwiseAnd(val, mask32)
	if err != nil {
		return nil, nil, err
	}
	lo, err = f.ConvertDType(lo64, dtypes.Uint32)
	if err != nil {
		return nil, nil, err
	}
	hi64, err := f.ShiftRightLogical(val, shift32)
	if err != nil {
		return nil, nil, err
	}
	hi, err = f.ConvertDType(hi64, dtypes.Uint32)
	if err != nil {
		return nil, nil, err
	}
	return lo, hi, nil
}

// rngThreeFry implements ThreeFry-2x32-20 using vectorized uint32/uint64
// TensorFlow ops so eager, tf.function, and XLA execution produce bit-exact
// results matching OpenXLA and GoMLX (TensorFlow's CPU kernel for
// StatelessRandomUniformFullIntV2 rejects RNG_ALG_THREEFRY).
func (f *Function) rngThreeFry(state compute.Value, shape shapes.Shape, wordsPerElem uint64) (compute.Value, compute.Value, error) {
	stateShape, err := f.bld.OpShape(state)
	if err != nil {
		return nil, nil, err
	}
	if stateShape.DType != dtypes.Uint64 || stateShape.Rank() != 1 || (stateShape.Dimensions[0] != 2 && stateShape.Dimensions[0] != shapes.DynamicDim) {
		return nil, nil, errors.Errorf("RNGBitGenerator(three_fry): state must have shape [2]uint64, got %s", stateShape)
	}
	numElems := uint64(shape.Size())
	numWords := numElems * wordsPerElem
	if numWords == 0 {
		dtype, err := tfDType(shape.DType)
		if err != nil {
			return nil, nil, err
		}
		empty, err := tf.Mod().CallS("zeros", shape.Dimensions, dtype)
		if err != nil {
			return nil, nil, err
		}
		return state, pyelts.New(empty), nil
	}

	stateEl, err := pyelts.CastFrom(state)
	if err != nil {
		return nil, nil, err
	}
	key64Obj, err := tf.Mod().CallS("slice", stateEl.Obj, []int{0}, []int{1})
	if err != nil {
		return nil, nil, err
	}
	baseCounterObj, err := tf.Mod().CallS("slice", stateEl.Obj, []int{1}, []int{1})
	if err != nil {
		return nil, nil, err
	}
	key64 := compute.Value(pyelts.New(key64Obj))
	baseCounter := compute.Value(pyelts.New(baseCounterObj))

	mask32, err := f.Constant([]uint64{0xFFFFFFFF})
	if err != nil {
		return nil, nil, err
	}
	shift32, err := f.Constant([]uint64{32})
	if err != nil {
		return nil, nil, err
	}
	key0, key1, err := f.splitUint64ToUint32(key64, mask32, shift32)
	if err != nil {
		return nil, nil, err
	}
	parity, err := f.Constant([]uint32{0x1BD11BDA})
	if err != nil {
		return nil, nil, err
	}
	key01, err := f.BitwiseXor(key0, key1)
	if err != nil {
		return nil, nil, err
	}
	key2, err := f.BitwiseXor(key01, parity)
	if err != nil {
		return nil, nil, err
	}
	ks := [3]compute.Value{key0, key1, key2}

	numBlocks := (numWords + 1) / 2
	int64Type, err := tfDType(dtypes.Int64)
	if err != nil {
		return nil, nil, err
	}
	// TensorFlow's CPU Range kernel does not support uint64; generate int64
	// offsets and cast to uint64.
	offsetsI64, err := tf.Mod().CallS("range", 0, int(numBlocks), 1, int64Type)
	if err != nil {
		return nil, nil, err
	}
	offsets, err := f.ConvertDType(pyelts.New(offsetsI64), dtypes.Uint64)
	if err != nil {
		return nil, nil, err
	}
	counters, err := f.Add(baseCounter, offsets)
	if err != nil {
		return nil, nil, err
	}
	c0, c1, err := f.splitUint64ToUint32(counters, mask32, shift32)
	if err != nil {
		return nil, nil, err
	}
	x0, err := f.Add(c0, ks[0])
	if err != nil {
		return nil, nil, err
	}
	x1, err := f.Add(c1, ks[1])
	if err != nil {
		return nil, nil, err
	}

	rotations := [8]uint32{13, 15, 26, 6, 17, 29, 16, 24}
	var rotLeft, rotRight [8]compute.Value
	for i, rot := range rotations {
		if rotLeft[i], err = f.Constant([]uint32{rot}); err != nil {
			return nil, nil, err
		}
		if rotRight[i], err = f.Constant([]uint32{32 - rot}); err != nil {
			return nil, nil, err
		}
	}
	for r := range 20 {
		if x0, err = f.Add(x0, x1); err != nil {
			return nil, nil, err
		}
		shl, err := f.ShiftLeft(x1, rotLeft[r%8])
		if err != nil {
			return nil, nil, err
		}
		shr, err := f.ShiftRightLogical(x1, rotRight[r%8])
		if err != nil {
			return nil, nil, err
		}
		rotated, err := f.BitwiseOr(shl, shr)
		if err != nil {
			return nil, nil, err
		}
		if x1, err = f.BitwiseXor(rotated, x0); err != nil {
			return nil, nil, err
		}
		if (r+1)%4 == 0 {
			inj := (r + 1) / 4
			if x0, err = f.Add(x0, ks[inj%3]); err != nil {
				return nil, nil, err
			}
			injConst, err := f.Constant([]uint32{uint32(inj)})
			if err != nil {
				return nil, nil, err
			}
			if x1, err = f.Add(x1, ks[(inj+1)%3]); err != nil {
				return nil, nil, err
			}
			if x1, err = f.Add(x1, injConst); err != nil {
				return nil, nil, err
			}
		}
	}

	var values compute.Value
	switch shape.DType {
	case dtypes.Uint64:
		lo64, err := f.ConvertDType(x0, dtypes.Uint64)
		if err != nil {
			return nil, nil, err
		}
		hi64, err := f.ConvertDType(x1, dtypes.Uint64)
		if err != nil {
			return nil, nil, err
		}
		hiShifted, err := f.ShiftLeft(hi64, shift32)
		if err != nil {
			return nil, nil, err
		}
		packed, err := f.BitwiseOr(lo64, hiShifted)
		if err != nil {
			return nil, nil, err
		}
		if values, err = f.Reshape(packed, shape.Dimensions...); err != nil {
			return nil, nil, err
		}
	case dtypes.Uint32:
		x0El, err := pyelts.CastFrom(x0)
		if err != nil {
			return nil, nil, err
		}
		x1El, err := pyelts.CastFrom(x1)
		if err != nil {
			return nil, nil, err
		}
		stackedObj, err := tf.Mod().CallS("stack", []*gopy.Object{x0El.Obj, x1El.Obj}, 1)
		if err != nil {
			return nil, nil, err
		}
		flat, err := f.Reshape(pyelts.New(stackedObj), int(numBlocks*2))
		if err != nil {
			return nil, nil, err
		}
		if numBlocks*2 > numElems {
			flatEl, err := pyelts.CastFrom(flat)
			if err != nil {
				return nil, nil, err
			}
			slicedObj, err := tf.Mod().CallS("slice", flatEl.Obj, []int{0}, []int{int(numElems)})
			if err != nil {
				return nil, nil, err
			}
			flat = pyelts.New(slicedObj)
		}
		if values, err = f.Reshape(flat, shape.Dimensions...); err != nil {
			return nil, nil, err
		}
	}

	delta, err := f.Constant([]uint64{numBlocks}, 1)
	if err != nil {
		return nil, nil, err
	}
	newCounter, err := f.Add(baseCounter, delta)
	if err != nil {
		return nil, nil, err
	}
	newState, err := f.Concatenate(0, key64, newCounter)
	if err != nil {
		return nil, nil, err
	}
	return newState, values, nil
}

// RNGBitGenerator generates the given shape filled with random bits using the requested algorithm.
func (f *Function) RNGBitGenerator(state compute.Value, shape shapes.Shape, algorithm compute.RNGAlgorithm) (newState compute.Value, values compute.Value, err error) {
	if shape.IsDynamic() {
		return nil, nil, errors.Errorf("RNGBitGenerator does not support dynamic shape %s", shape)
	}
	var wordsPerElem uint64
	switch shape.DType {
	case dtypes.Uint32:
		wordsPerElem = 1
	case dtypes.Uint64:
		wordsPerElem = 2
	default:
		return nil, nil, errors.Errorf("RNGBitGenerator: unsupported dtype %v for TensorFlow backend", shape.DType)
	}
	switch algorithm {
	case compute.RNGDefault, compute.RNGPhilox:
		// Handled below using StatelessRandomUniformFullIntV2.
	case compute.RNGThreeFry:
		return f.rngThreeFry(state, shape, wordsPerElem)
	default:
		return nil, nil, errors.Wrapf(compute.ErrNotImplemented, "RNGBitGenerator algorithm %v not implemented for TensorFlow backend", algorithm)
	}
	stateEl, err := pyelts.CastFrom(state)
	if err != nil {
		return nil, nil, err
	}
	dtype, err := tfDType(shape.DType)
	if err != nil {
		return nil, nil, err
	}
	shapeDType, err := tfDType(dtypes.Int64)
	if err != nil {
		return nil, nil, err
	}
	shapeObj, err := tf.Mod().CallS("constant", shape.Dimensions, shapeDType)
	if err != nil {
		return nil, nil, err
	}
	keyObj, err := tf.Mod().CallS("slice", stateEl.Obj, []int{0}, []int{1})
	if err != nil {
		return nil, nil, err
	}
	counterObj, err := tf.Mod().CallS("slice", stateEl.Obj, []int{1}, []int{2})
	if err != nil {
		return nil, nil, err
	}
	const tfAlgPhilox = 1
	valuesObj, err := tfraw.Mod().CallSKwargs("StatelessRandomUniformFullIntV2", map[string]any{
		"shape":   shapeObj,
		"key":     keyObj,
		"counter": counterObj,
		"dtype":   dtype,
		"alg":     tfAlgPhilox,
	})
	if err != nil {
		return nil, nil, err
	}
	numWords := uint64(shape.Size()) * wordsPerElem
	if numWords == 0 {
		return state, pyelts.New(valuesObj), nil
	}
	loObj, err := tf.Mod().CallS("slice", stateEl.Obj, []int{1}, []int{1})
	if err != nil {
		return nil, nil, err
	}
	hiObj, err := tf.Mod().CallS("slice", stateEl.Obj, []int{2}, []int{1})
	if err != nil {
		return nil, nil, err
	}
	delta, err := f.Constant([]uint64{(numWords-1)/4 + 1}, 1)
	if err != nil {
		return nil, nil, err
	}
	lo := pyelts.New(loObj)
	newLo, err := f.Add(lo, delta)
	if err != nil {
		return nil, nil, err
	}
	overflow, err := f.LessThan(newLo, lo)
	if err != nil {
		return nil, nil, err
	}
	carry, err := f.ConvertDType(overflow, dtypes.Uint64)
	if err != nil {
		return nil, nil, err
	}
	newHi, err := f.Add(pyelts.New(hiObj), carry)
	if err != nil {
		return nil, nil, err
	}
	newState, err = f.Concatenate(0, pyelts.New(keyObj), newLo, newHi)
	if err != nil {
		return nil, nil, err
	}
	return newState, pyelts.New(valuesObj), nil
}

// BroadcastInDim broadcasts the operand to an output with the given shape.
func (f *Function) BroadcastInDim(operand compute.Value, outputShape shapes.Shape, broadcastAxes []int) (compute.Value, error) {
	xEl, err := pyelts.CastFrom(operand)
	if err != nil {
		return nil, err
	}
	opShape, err := f.bld.OpShape(operand)
	if err != nil {
		return nil, err
	}
	dims := slices.Repeat([]int{1}, outputShape.Rank())
	for i, ax := range broadcastAxes {
		dims[ax] = opShape.Dimensions[i]
	}
	reshaped, err := tf.Mod().CallS("reshape", xEl.Obj, dims)
	if err != nil {
		return nil, err
	}
	return pyelts.NewE(tf.Mod().CallS("broadcast_to", reshaped, outputShape.Dimensions))
}

// Bitcast performs an elementwise bitcast operation from a dtype to another dtype.
func (f *Function) Bitcast(operand compute.Value, targetDType dtypes.DType) (compute.Value, error) {
	xEl, err := pyelts.CastFrom(operand)
	if err != nil {
		return nil, err
	}
	dtype, err := tfDType(targetDType)
	if err != nil {
		return nil, err
	}
	return pyelts.NewE(tf.Mod().CallS("bitcast", xEl.Obj, dtype))
}

func unaryBitwiseOp(op string, x compute.Value) (compute.Value, error) {
	xEl, err := pyelts.CastFrom(x)
	if err != nil {
		return nil, err
	}
	return pyelts.NewE(tfbitwise.Mod().CallS(op, xEl.Obj))
}

func binaryBitwiseOp(op string, x, y compute.Value) (compute.Value, error) {
	xEl, err := pyelts.CastFrom(x)
	if err != nil {
		return nil, err
	}
	yEl, err := pyelts.CastFrom(y)
	if err != nil {
		return nil, err
	}
	return pyelts.NewE(tfbitwise.Mod().CallS(op, xEl.Obj, yEl.Obj))
}

// BitwiseAnd returns the element-wise bitwise AND operation.
func (f *Function) BitwiseAnd(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	return binaryBitwiseOp("bitwise_and", lhs, rhs)
}

// BitwiseNot returns the element-wise bitwise NOT operation.
func (f *Function) BitwiseNot(x compute.Value) (compute.Value, error) {
	return unaryBitwiseOp("invert", x)
}

// BitwiseOr returns the element-wise bitwise OR operation.
func (f *Function) BitwiseOr(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	return binaryBitwiseOp("bitwise_or", lhs, rhs)
}

// BitwiseXor returns the element-wise bitwise XOR operator.
func (f *Function) BitwiseXor(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	return binaryBitwiseOp("bitwise_xor", lhs, rhs)
}

// ShiftLeft n bits. It implicitly preserves the sign bit if there is no overflow. So ShiftLeft(-1, 1) = -2.
func (f *Function) ShiftLeft(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	return binaryBitwiseOp("left_shift", lhs, rhs)
}

// ShiftRightArithmetic shifts right by n bits, preserving the sign bit. So ShiftRight(-2, 1) = -1.
func (f *Function) ShiftRightArithmetic(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	return binaryBitwiseOp("right_shift", lhs, rhs)
}

// ShiftRightLogical shifts right by n bits, destroying the sign bit.
func (f *Function) ShiftRightLogical(lhs compute.Value, rhs compute.Value) (compute.Value, error) {
	return binaryBitwiseOp("right_shift", lhs, rhs)
}

func unsignedIntInfo(dtype dtypes.DType) (dtypes.DType, int, error) {
	switch dtype {
	case dtypes.Int32, dtypes.Uint32:
		return dtypes.Uint32, 32, nil
	case dtypes.Int64, dtypes.Uint64:
		return dtypes.Uint64, 64, nil
	default:
		return dtypes.InvalidDType, 0, errors.Errorf("unsupported integer dtype %s", dtype)
	}
}

func unsignedScalarConstant(f *Function, dtype dtypes.DType, v uint64) (compute.Value, error) {
	switch dtype {
	case dtypes.Uint32:
		return f.Constant([]uint32{uint32(v)})
	case dtypes.Uint64:
		return f.Constant([]uint64{v})
	default:
		return nil, errors.Errorf("unsupported unsigned integer dtype %s", dtype)
	}
}

// BitCount returns the element-wise number of set bits (population count) in operand.
func (f *Function) BitCount(operand compute.Value) (compute.Value, error) {
	shape, err := f.bld.OpShape(operand)
	if err != nil {
		return nil, err
	}
	if !shape.DType.IsInt() {
		return nil, errors.Errorf("BitCount: operand must have an integer dtype, got %s", shape.DType)
	}
	xEl, err := pyelts.CastFrom(operand)
	if err != nil {
		return nil, err
	}
	countsObj, err := tfraw.Mod().CallSKwargs("PopulationCount", map[string]any{"x": xEl.Obj})
	if err != nil {
		return nil, err
	}
	return f.ConvertDType(pyelts.New(countsObj), shape.DType)
}

// Clz returns the element-wise count of leading zero bits in x.
func (f *Function) Clz(x compute.Value) (compute.Value, error) {
	shape, err := f.bld.OpShape(x)
	if err != nil {
		return nil, err
	}
	unsignedDType, bitWidth, err := unsignedIntInfo(shape.DType)
	if err != nil {
		return nil, errors.Wrap(err, "Clz")
	}
	y := x
	if shape.DType != unsignedDType {
		if y, err = f.Bitcast(x, unsignedDType); err != nil {
			return nil, err
		}
	}
	// Smear the highest set bit into all lower bit positions so the inverted
	// value has 1s solely in the leading zero positions.
	for shift := uint64(1); shift < uint64(bitWidth); shift <<= 1 {
		shiftVal, err := unsignedScalarConstant(f, unsignedDType, shift)
		if err != nil {
			return nil, err
		}
		shifted, err := f.ShiftRightLogical(y, shiftVal)
		if err != nil {
			return nil, err
		}
		if y, err = f.BitwiseOr(y, shifted); err != nil {
			return nil, err
		}
	}
	inv, err := f.BitwiseNot(y)
	if err != nil {
		return nil, err
	}
	invEl, err := pyelts.CastFrom(inv)
	if err != nil {
		return nil, err
	}
	countsObj, err := tfraw.Mod().CallSKwargs("PopulationCount", map[string]any{"x": invEl.Obj})
	if err != nil {
		return nil, err
	}
	return f.ConvertDType(pyelts.New(countsObj), shape.DType)
}

// ReduceSum reduces x over the axes selected, taking the sum of the slices reduced.
// If no axes are given, it reduces the full array.
func (f *Function) ReduceSum(x compute.Value, axes ...int) (compute.Value, error) {
	xEl, err := pyelts.CastFrom(x)
	if err != nil {
		return nil, err
	}
	if len(axes) == 0 {
		return pyelts.NewE(tfmath.Mod().CallS("reduce_sum", xEl.Obj))
	}
	return pyelts.NewE(tfmath.Mod().CallS("reduce_sum", xEl.Obj, axes))
}

// ReduceMax reduces x over the axes selected, taking the maximum of the slices reduced.
// If no axes are given, it reduces the full array.
func (f *Function) ReduceMax(x compute.Value, axes ...int) (compute.Value, error) {
	xEl, err := pyelts.CastFrom(x)
	if err != nil {
		return nil, err
	}
	if len(axes) == 0 {
		return pyelts.NewE(tfmath.Mod().CallS("reduce_max", xEl.Obj))
	}
	return pyelts.NewE(tfmath.Mod().CallS("reduce_max", xEl.Obj, axes))
}

// ReduceMin reduces x over the axes selected, taking the minimum of the slices reduced.
// If no axes are given, it reduces the full array.
func (f *Function) ReduceMin(x compute.Value, axes ...int) (compute.Value, error) {
	xEl, err := pyelts.CastFrom(x)
	if err != nil {
		return nil, err
	}
	if len(axes) == 0 {
		return pyelts.NewE(tfmath.Mod().CallS("reduce_min", xEl.Obj))
	}
	return pyelts.NewE(tfmath.Mod().CallS("reduce_min", xEl.Obj, axes))
}

// ReduceProduct reduces x over the axes selected, taking the product of the slices reduced.
// If no axes are given, it reduces the full array.
func (f *Function) ReduceProduct(x compute.Value, axes ...int) (compute.Value, error) {
	xEl, err := pyelts.CastFrom(x)
	if err != nil {
		return nil, err
	}
	if len(axes) == 0 {
		return pyelts.NewE(tfmath.Mod().CallS("reduce_prod", xEl.Obj))
	}
	return pyelts.NewE(tfmath.Mod().CallS("reduce_prod", xEl.Obj, axes))
}

func validateReduceAxes(opName string, rank int, axes []int) ([]int, error) {
	if len(axes) == 0 {
		allAxes := make([]int, rank)
		for i := range rank {
			allAxes[i] = i
		}
		return allAxes, nil
	}
	seen := make([]bool, rank)
	for _, axis := range axes {
		if axis < 0 || axis >= rank {
			return nil, errors.Errorf("%s: axis %d out of range for rank %d", opName, axis, rank)
		}
		if seen[axis] {
			return nil, errors.Errorf("%s: duplicate axis %d", opName, axis)
		}
		seen[axis] = true
	}
	return axes, nil
}

func (f *Function) reduceBoolOp(opName, tfOp string, x compute.Value, axes []int) (compute.Value, error) {
	xShape, err := f.bld.OpShape(x)
	if err != nil {
		return nil, err
	}
	if xShape.DType != dtypes.Bool {
		return nil, errors.Errorf("%s: operand must have bool dtype, got %s", opName, xShape.DType)
	}
	if _, err := validateReduceAxes(opName, xShape.Rank(), axes); err != nil {
		return nil, err
	}
	xEl, err := pyelts.CastFrom(x)
	if err != nil {
		return nil, err
	}
	if len(axes) == 0 {
		return pyelts.NewE(tfmath.Mod().CallS(tfOp, xEl.Obj))
	}
	return pyelts.NewE(tfmath.Mod().CallS(tfOp, xEl.Obj, axes))
}

// ReduceLogicalAnd reduces x over the axes selected, performing a logical AND.
// If no axes are given, it reduces the full array.
func (f *Function) ReduceLogicalAnd(x compute.Value, axes ...int) (compute.Value, error) {
	return f.reduceBoolOp("ReduceLogicalAnd", "reduce_all", x, axes)
}

// ReduceLogicalOr reduces x over the axes selected, performing a logical OR.
// If no axes are given, it reduces the full array.
func (f *Function) ReduceLogicalOr(x compute.Value, axes ...int) (compute.Value, error) {
	return f.reduceBoolOp("ReduceLogicalOr", "reduce_any", x, axes)
}

// ReduceLogicalXor reduces x over the axes selected, performing a logical XOR.
// If no axes are given, it reduces the full array.
func (f *Function) ReduceLogicalXor(x compute.Value, axes ...int) (compute.Value, error) {
	xShape, err := f.bld.OpShape(x)
	if err != nil {
		return nil, err
	}
	if xShape.DType != dtypes.Bool {
		return nil, errors.Errorf("ReduceLogicalXor: operand must have bool dtype, got %s", xShape.DType)
	}
	if _, err := validateReduceAxes("ReduceLogicalXor", xShape.Rank(), axes); err != nil {
		return nil, err
	}
	asInt, err := f.ConvertDType(x, dtypes.Int32)
	if err != nil {
		return nil, err
	}
	sum, err := f.ReduceSum(asInt, axes...)
	if err != nil {
		return nil, err
	}
	one, err := f.Constant([]int32{1})
	if err != nil {
		return nil, err
	}
	parity, err := f.BitwiseAnd(sum, one)
	if err != nil {
		return nil, err
	}
	zero, err := f.Constant([]int32{0})
	if err != nil {
		return nil, err
	}
	return f.NotEqual(parity, zero)
}

func bitShiftVector(f *Function, dtype dtypes.DType, bitWidth int) (compute.Value, error) {
	switch dtype {
	case dtypes.Uint32:
		vals := make([]uint32, bitWidth)
		for i := range bitWidth {
			vals[i] = uint32(i)
		}
		return f.Constant(vals, bitWidth)
	case dtypes.Uint64:
		vals := make([]uint64, bitWidth)
		for i := range bitWidth {
			vals[i] = uint64(i)
		}
		return f.Constant(vals, bitWidth)
	default:
		return nil, errors.Errorf("unsupported unsigned integer dtype %s", dtype)
	}
}

func (f *Function) reduceBitwise(
	opName string,
	x compute.Value,
	axes []int,
	reduceBool func(compute.Value, ...int) (compute.Value, error),
) (compute.Value, error) {
	xShape, err := f.bld.OpShape(x)
	if err != nil {
		return nil, err
	}
	unsignedDType, bitWidth, err := unsignedIntInfo(xShape.DType)
	if err != nil {
		return nil, errors.Wrap(err, opName)
	}
	reduceAxes, err := validateReduceAxes(opName, xShape.Rank(), axes)
	if err != nil {
		return nil, err
	}
	if len(reduceAxes) == 0 {
		return f.Identity(x)
	}
	u := x
	if xShape.DType != unsignedDType {
		if u, err = f.Bitcast(x, unsignedDType); err != nil {
			return nil, err
		}
	}
	uEl, err := pyelts.CastFrom(u)
	if err != nil {
		return nil, err
	}
	expandedObj, err := tf.Mod().CallS("expand_dims", uEl.Obj, -1)
	if err != nil {
		return nil, err
	}
	shifts, err := bitShiftVector(f, unsignedDType, bitWidth)
	if err != nil {
		return nil, err
	}
	shifted, err := f.ShiftRightLogical(pyelts.New(expandedObj), shifts)
	if err != nil {
		return nil, err
	}
	one, err := unsignedScalarConstant(f, unsignedDType, 1)
	if err != nil {
		return nil, err
	}
	lsb, err := f.BitwiseAnd(shifted, one)
	if err != nil {
		return nil, err
	}
	zero, err := unsignedScalarConstant(f, unsignedDType, 0)
	if err != nil {
		return nil, err
	}
	bits, err := f.NotEqual(lsb, zero)
	if err != nil {
		return nil, err
	}
	reducedBits, err := reduceBool(bits, reduceAxes...)
	if err != nil {
		return nil, err
	}
	reducedInts, err := f.ConvertDType(reducedBits, unsignedDType)
	if err != nil {
		return nil, err
	}
	weighted, err := f.ShiftLeft(reducedInts, shifts)
	if err != nil {
		return nil, err
	}
	weightedEl, err := pyelts.CastFrom(weighted)
	if err != nil {
		return nil, err
	}
	repackedObj, err := tfmath.Mod().CallS("reduce_sum", weightedEl.Obj, -1)
	if err != nil {
		return nil, err
	}
	repacked := compute.Value(pyelts.New(repackedObj))
	if xShape.DType != unsignedDType {
		return f.Bitcast(repacked, xShape.DType)
	}
	return repacked, nil
}

// ReduceBitwiseAnd reduces x over the axes selected, performing a bitwise AND.
// If no axes are given, it reduces the full array.
func (f *Function) ReduceBitwiseAnd(x compute.Value, axes ...int) (compute.Value, error) {
	return f.reduceBitwise("ReduceBitwiseAnd", x, axes, f.ReduceLogicalAnd)
}

// ReduceBitwiseOr reduces x over the axes selected, performing a bitwise OR.
// If no axes are given, it reduces the full array.
func (f *Function) ReduceBitwiseOr(x compute.Value, axes ...int) (compute.Value, error) {
	return f.reduceBitwise("ReduceBitwiseOr", x, axes, f.ReduceLogicalOr)
}

// ReduceBitwiseXor reduces x over the axes selected, performing a bitwise XOR.
// If no axes are given, it reduces the full array.
func (f *Function) ReduceBitwiseXor(x compute.Value, axes ...int) (compute.Value, error) {
	return f.reduceBitwise("ReduceBitwiseXor", x, axes, f.ReduceLogicalXor)
}

func argMinMaxTFIndexDType(outputDType dtypes.DType) (dtypes.DType, error) {
	if !outputDType.IsInt() {
		return dtypes.InvalidDType, errors.Errorf("ArgMinMax: outputDType must be an integer type, got %s", outputDType)
	}
	if outputDType == dtypes.Int32 {
		return dtypes.Int32, nil
	}
	// TensorFlow's ArgMin/ArgMax OpDef accepts int32/int64 (not uint32/uint64);
	// compute with int64 and cast unsigned targets afterward.
	if _, err := tfDType(outputDType); err != nil {
		return dtypes.InvalidDType, err
	}
	return dtypes.Int64, nil
}

func validateArgMinMax(xShape shapes.Shape, axis int, outputDType dtypes.DType) (dtypes.DType, error) {
	if !xShape.DType.IsFloat() && !xShape.DType.IsInt() {
		return dtypes.InvalidDType, errors.Errorf("ArgMinMax: operand dtype must be floating-point or integer, got %s", xShape.DType)
	}
	if xShape.IsScalar() {
		return dtypes.InvalidDType, errors.Errorf("ArgMinMax: requires a non-scalar operand, got %s", xShape)
	}
	if axis < 0 || axis >= xShape.Rank() {
		return dtypes.InvalidDType, errors.Errorf("ArgMinMax: axis %d out of range for operand %s", axis, xShape)
	}
	return argMinMaxTFIndexDType(outputDType)
}

// argMinMaxSelectNaN overrides indexObj with the index of the first NaN along
// axis for slices containing NaN, matching compute.StandardOps.ArgMinMax
// (TensorFlow's Eigen and XLA kernels do not consistently select NaNs).
func argMinMaxSelectNaN(xObj, indexObj *gopy.Object, axis int, tfIndexType *gopy.Object) (*gopy.Object, error) {
	isNaN, err := tfmath.Mod().CallS("is_nan", xObj)
	if err != nil {
		return nil, err
	}
	anyNaN, err := tfmath.Mod().CallS("reduce_any", isNaN, axis)
	if err != nil {
		return nil, err
	}
	int32Type, err := tfDType(dtypes.Int32)
	if err != nil {
		return nil, err
	}
	isNaNInt, err := tf.Mod().CallS("cast", isNaN, int32Type)
	if err != nil {
		return nil, err
	}
	nanIndex, err := tfmath.Mod().CallSKwargs("argmax", map[string]any{
		"axis":        axis,
		"output_type": tfIndexType,
	}, isNaNInt)
	if err != nil {
		return nil, err
	}
	return tf.Mod().CallS("where", anyNaN, nanIndex, indexObj)
}

// ArgMinMax calculates the "argmin" or "argmax" across an axis of x, returning
// indices with outputDType.
func (f *Function) ArgMinMax(x compute.Value, axis int, outputDType dtypes.DType, isMin bool) (compute.Value, error) {
	xEl, err := pyelts.CastFrom(x)
	if err != nil {
		return nil, err
	}
	xShape, err := f.bld.OpShape(x)
	if err != nil {
		return nil, err
	}
	tfIndexDType, err := validateArgMinMax(xShape, axis, outputDType)
	if err != nil {
		return nil, err
	}
	tfIndexType, err := tfDType(tfIndexDType)
	if err != nil {
		return nil, err
	}
	opName := "argmax"
	if isMin {
		opName = "argmin"
	}
	indexObj, err := tfmath.Mod().CallSKwargs(opName, map[string]any{
		"axis":        axis,
		"output_type": tfIndexType,
	}, xEl.Obj)
	if err != nil {
		return nil, err
	}
	if xShape.DType.IsFloat() {
		indexObj, err = argMinMaxSelectNaN(xEl.Obj, indexObj, axis, tfIndexType)
		if err != nil {
			return nil, err
		}
	}
	result := compute.Value(pyelts.New(indexObj))
	if outputDType != tfIndexDType {
		return f.ConvertDType(result, outputDType)
	}
	return result, nil
}

const einsumLabels = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"

func dotGeneralEquation(
	lhsRank int, lhsContractingAxes, lhsBatchAxes []int,
	rhsRank int, rhsContractingAxes, rhsBatchAxes []int,
) (string, error) {
	if len(lhsContractingAxes) != len(rhsContractingAxes) {
		return "", errors.Errorf("DotGeneral: contracting axes count mismatch: lhs=%d, rhs=%d", len(lhsContractingAxes), len(rhsContractingAxes))
	}
	if len(lhsBatchAxes) != len(rhsBatchAxes) {
		return "", errors.Errorf("DotGeneral: batch axes count mismatch: lhs=%d, rhs=%d", len(lhsBatchAxes), len(rhsBatchAxes))
	}
	lhsLabels := make([]byte, lhsRank)
	rhsLabels := make([]byte, rhsRank)
	outputLabels := make([]byte, 0, lhsRank+rhsRank)
	nextLabel := 0
	allocateLabel := func() (byte, error) {
		if nextLabel >= len(einsumLabels) {
			return 0, errors.Errorf("DotGeneral: too many distinct axes (> %d)", len(einsumLabels))
		}
		label := einsumLabels[nextLabel]
		nextLabel++
		return label, nil
	}
	assignPairs := func(kind string, lhsAxes, rhsAxes []int, emitOutput bool) error {
		for i, lhsAxis := range lhsAxes {
			rhsAxis := rhsAxes[i]
			if lhsAxis < 0 || lhsAxis >= lhsRank {
				return errors.Errorf("DotGeneral: lhs %s axis %d out of bounds for rank %d", kind, lhsAxis, lhsRank)
			}
			if lhsLabels[lhsAxis] != 0 {
				return errors.Errorf("DotGeneral: lhs axis %d used more than once", lhsAxis)
			}
			if rhsAxis < 0 || rhsAxis >= rhsRank {
				return errors.Errorf("DotGeneral: rhs %s axis %d out of bounds for rank %d", kind, rhsAxis, rhsRank)
			}
			if rhsLabels[rhsAxis] != 0 {
				return errors.Errorf("DotGeneral: rhs axis %d used more than once", rhsAxis)
			}
			label, err := allocateLabel()
			if err != nil {
				return err
			}
			lhsLabels[lhsAxis] = label
			rhsLabels[rhsAxis] = label
			if emitOutput {
				outputLabels = append(outputLabels, label)
			}
		}
		return nil
	}
	if err := assignPairs("batch", lhsBatchAxes, rhsBatchAxes, true); err != nil {
		return "", err
	}
	if err := assignPairs("contracting", lhsContractingAxes, rhsContractingAxes, false); err != nil {
		return "", err
	}
	for _, operandLabels := range [][]byte{lhsLabels, rhsLabels} {
		for axis, existingLabel := range operandLabels {
			if existingLabel != 0 {
				continue
			}
			label, err := allocateLabel()
			if err != nil {
				return "", err
			}
			operandLabels[axis] = label
			outputLabels = append(outputLabels, label)
		}
	}
	return string(lhsLabels) + "," + string(rhsLabels) + "->" + string(outputLabels), nil
}

func dotGeneralSignedBitcast(dtype dtypes.DType) (dtypes.DType, bool) {
	switch dtype {
	case dtypes.Uint32:
		return dtypes.Int32, true
	case dtypes.Uint64:
		return dtypes.Int64, true
	default:
		return dtypes.InvalidDType, false
	}
}

// DotGeneral computes a general tensor contraction with output layout
// [batch axes..., lhs free axes..., rhs free axes...].
func (f *Function) DotGeneral(
	lhs compute.Value,
	lhsContractingAxes, lhsBatchAxes []int,
	rhs compute.Value,
	rhsContractingAxes, rhsBatchAxes []int,
	config compute.DotGeneralConfig,
) (compute.Value, error) {
	lhsShape, err := f.bld.OpShape(lhs)
	if err != nil {
		return nil, err
	}
	rhsShape, err := f.bld.OpShape(rhs)
	if err != nil {
		return nil, err
	}
	if lhsShape.DType != rhsShape.DType {
		return nil, errors.Errorf("DotGeneral: mismatched input dtypes %v and %v", lhsShape.DType, rhsShape.DType)
	}
	equation, err := dotGeneralEquation(lhsShape.Rank(), lhsContractingAxes, lhsBatchAxes, rhsShape.Rank(), rhsContractingAxes, rhsBatchAxes)
	if err != nil {
		return nil, err
	}

	accumulatorDType := lhsShape.DType
	if config.AccumulatorDType != dtypes.InvalidDType {
		accumulatorDType = config.AccumulatorDType
	}
	outputDType := lhsShape.DType
	if config.OutputDType != dtypes.InvalidDType {
		outputDType = config.OutputDType
	}
	if accumulatorDType != lhsShape.DType {
		if lhs, err = f.ConvertDType(lhs, accumulatorDType); err != nil {
			return nil, err
		}
		if rhs, err = f.ConvertDType(rhs, accumulatorDType); err != nil {
			return nil, err
		}
	}

	// TensorFlow's Einsum op lacks CPU kernels for uint32/uint64 (and lacks an
	// XLA kernel for uint32). Bitcast unsigned operands to same-width signed
	// integers so modular two's-complement multiply-accumulate matches, then
	// bitcast the result back.
	signedDType, isUnsigned := dotGeneralSignedBitcast(accumulatorDType)
	if isUnsigned {
		if lhs, err = f.Bitcast(lhs, signedDType); err != nil {
			return nil, err
		}
		if rhs, err = f.Bitcast(rhs, signedDType); err != nil {
			return nil, err
		}
	}
	lhsElement, err := pyelts.CastFrom(lhs)
	if err != nil {
		return nil, err
	}
	rhsElement, err := pyelts.CastFrom(rhs)
	if err != nil {
		return nil, err
	}
	var result compute.Value
	if result, err = pyelts.NewE(tf.Mod().CallS("einsum", equation, lhsElement.Obj, rhsElement.Obj)); err != nil {
		return nil, err
	}
	if isUnsigned {
		if result, err = f.Bitcast(result, accumulatorDType); err != nil {
			return nil, err
		}
	}
	if outputDType != accumulatorDType {
		return f.ConvertDType(result, outputDType)
	}
	return result, nil
}

// Transpose axes of x.
// There must be one value in permutation for each axis in x.
// The output will have: output.Shape.Dimension[i] = x.Shape.Dimension[permutation[i]].
func (f *Function) Transpose(x compute.Value, permutation ...int) (compute.Value, error) {
	xEl, err := pyelts.CastFrom(x)
	if err != nil {
		return nil, err
	}
	xShape, err := f.bld.OpShape(x)
	if err != nil {
		return nil, err
	}
	if _, err := shapeinference.Transpose(xShape, permutation); err != nil {
		return nil, err
	}
	return pyelts.NewE(tf.Mod().CallS("transpose", xEl.Obj, permutation))
}
