package tensorflow

import (
	"slices"

	"github.com/pkg/errors"
	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapeinference"
	"github.com/gomlx/compute/shapes"
	"github.com/gx-org/pygx/internal/gopy"
	"github.com/gx-org/pygx/internal/pyelts"
)

const maxTFPadCollapsedRank = 6

func hasDynamicDim(dims []int) bool {
	return slices.Contains(dims, shapes.DynamicDim)
}

// dynamicShapeWithOverrides builds a 1D int32 shape tensor by taking dynamic
// axis sizes from referenceTensor and substituting static entries from targetDims.
func dynamicShapeWithOverrides(referenceTensor *gopy.Object, targetDims []int) (*gopy.Object, error) {
	int32Type, err := tfDType(dtypes.Int32)
	if err != nil {
		return nil, err
	}
	referenceShape, err := tf.Mod().CallS("shape", referenceTensor, int32Type)
	if err != nil {
		return nil, err
	}
	unstacked, err := tf.Mod().CallS("unstack", referenceShape, len(targetDims))
	if err != nil {
		return nil, err
	}
	dimTensors, err := unstacked.GoSlice()
	if err != nil {
		return nil, err
	}
	for i, dim := range targetDims {
		if dim == shapes.DynamicDim {
			continue
		}
		dimTensors[i], err = tf.Mod().CallS("constant", dim, int32Type)
		if err != nil {
			return nil, err
		}
	}
	return tf.Mod().CallS("stack", dimTensors)
}

// collapsedPadRank returns the rank TensorFlow's PadV2 CPU kernel operates on
// after collapsing maximal contiguous runs of unpadded axes.
func collapsedPadRank(axisIsPadded []bool) int {
	collapsed := 0
	inUnpaddedRun := false
	for _, isPadded := range axisIsPadded {
		if isPadded {
			collapsed++
			inUnpaddedRun = false
		} else if !inUnpaddedRun {
			collapsed++
			inUnpaddedRun = true
		}
	}
	return collapsed
}

// padEdges applies non-negative start/end edge padding to operandTensor,
// chunking axes across tf.pad calls when needed so the collapsed rank stays
// within TensorFlow's 6D CPU PadV2 kernel limit.
func padEdges(operandTensor, fillValueTensor *gopy.Object, starts, ends []int) (*gopy.Object, error) {
	rank := len(starts)
	remaining := make([]bool, rank)
	hasAny := false
	for axis := range rank {
		if starts[axis] > 0 || ends[axis] > 0 {
			remaining[axis] = true
			hasAny = true
		}
	}
	if !hasAny {
		return operandTensor, nil
	}

	currentTensor := operandTensor
	for {
		batch := make([]bool, rank)
		batchHasAny := false
		for axis := range rank {
			if !remaining[axis] {
				continue
			}
			batch[axis] = true
			if collapsedPadRank(batch) <= maxTFPadCollapsedRank {
				batchHasAny = true
			} else {
				batch[axis] = false
			}
		}
		if !batchHasAny {
			break
		}
		paddings := make([][]int, rank)
		for axis := range rank {
			if batch[axis] {
				paddings[axis] = []int{starts[axis], ends[axis]}
				remaining[axis] = false
			} else {
				paddings[axis] = []int{0, 0}
			}
		}
		var err error
		currentTensor, err = tf.Mod().CallSKwargs("pad", map[string]any{
			"mode":            "CONSTANT",
			"constant_values": fillValueTensor,
		}, currentTensor, paddings)
		if err != nil {
			return nil, err
		}
	}
	return currentTensor, nil
}

// padInteriorAxis inserts interior copies of fillValueTensor after every
// element along axis, increasing that axis from dim to dim*(1+interior). The
// caller must fold the extra trailing interior copies into effectiveEnd[axis].
func padInteriorAxis(operandTensor, fillValueTensor *gopy.Object, currentDims []int, axis, interior int) (*gopy.Object, []int, error) {
	dim := currentDims[axis]
	if dim == shapes.DynamicDim {
		return nil, nil, errors.Errorf("Pad: interior padding on dynamic axis %d is not supported", axis)
	}
	rank := len(currentDims)
	expanded, err := tf.Mod().CallS("expand_dims", operandTensor, axis+1)
	if err != nil {
		return nil, nil, err
	}
	paddings := make([][]int, rank+1)
	for padAxis := range rank + 1 {
		paddings[padAxis] = []int{0, 0}
	}
	paddings[axis+1] = []int{0, interior}
	padded, err := tf.Mod().CallSKwargs("pad", map[string]any{
		"mode":            "CONSTANT",
		"constant_values": fillValueTensor,
	}, expanded, paddings)
	if err != nil {
		return nil, nil, err
	}

	nextDims := slices.Clone(currentDims)
	nextDims[axis] = dim * (1 + interior)
	if !hasDynamicDim(nextDims) {
		reshaped, err := tf.Mod().CallS("reshape", padded, nextDims)
		return reshaped, nextDims, err
	}
	shapeTensor, err := dynamicShapeWithOverrides(operandTensor, nextDims)
	if err != nil {
		return nil, nil, err
	}
	reshaped, err := tf.Mod().CallS("reshape", padded, shapeTensor)
	return reshaped, nextDims, err
}

func sliceCrops(operandTensor *gopy.Object, currentDims, effectiveStart, effectiveEnd []int) (*gopy.Object, error) {
	rank := len(currentDims)
	needsSlice := false
	for axis := range rank {
		if effectiveStart[axis] < 0 || effectiveEnd[axis] < 0 {
			needsSlice = true
			break
		}
	}
	if !needsSlice {
		return operandTensor, nil
	}

	begin := make([]int, rank)
	size := make([]int, rank)
	for axis := range rank {
		cropStart := max(0, -effectiveStart[axis])
		cropEnd := max(0, -effectiveEnd[axis])
		if cropStart == 0 && cropEnd == 0 {
			size[axis] = -1
			continue
		}
		if currentDims[axis] == shapes.DynamicDim {
			return nil, errors.Errorf("Pad: negative padding on dynamic axis %d is not supported", axis)
		}
		begin[axis] = cropStart
		size[axis] = currentDims[axis] - cropStart - cropEnd
	}
	return tf.Mod().CallS("slice", operandTensor, begin, size)
}

// padTensor applies start, end, and interior padding to operandTensor using
// fillValueTensor. outputDims may contain shapes.DynamicDim for untouched axes.
func padTensor(operandTensor, fillValueTensor *gopy.Object, operandDims, outputDims []int, axesConfig []compute.PadAxis) (*gopy.Object, error) {
	rank := len(operandDims)
	if rank == 0 || len(axesConfig) == 0 {
		return operandTensor, nil
	}

	fullConfig := make([]compute.PadAxis, rank)
	copy(fullConfig, axesConfig)

	noOp := true
	fillOnly := false
	for axis, axisConfig := range fullConfig {
		if axisConfig.Start != 0 || axisConfig.End != 0 || axisConfig.Interior != 0 {
			noOp = false
		}
		inputDim := operandDims[axis]
		if inputDim == shapes.DynamicDim {
			continue
		}
		dilatedLength := inputDim + (inputDim-1)*axisConfig.Interior
		if max(0, -axisConfig.Start)+max(0, -axisConfig.End) >= dilatedLength {
			fillOnly = true
		}
	}
	if noOp {
		return operandTensor, nil
	}
	if fillOnly {
		if !hasDynamicDim(outputDims) {
			return tf.Mod().CallS("broadcast_to", fillValueTensor, outputDims)
		}
		shapeTensor, err := dynamicShapeWithOverrides(operandTensor, outputDims)
		if err != nil {
			return nil, err
		}
		return tf.Mod().CallS("broadcast_to", fillValueTensor, shapeTensor)
	}

	currentTensor := operandTensor
	currentDims := slices.Clone(operandDims)
	effectiveStart := make([]int, rank)
	effectiveEnd := make([]int, rank)
	for axis, axisConfig := range fullConfig {
		effectiveStart[axis] = axisConfig.Start
		effectiveEnd[axis] = axisConfig.End
	}

	for axis, axisConfig := range fullConfig {
		if axisConfig.Interior == 0 {
			continue
		}
		if currentDims[axis] != shapes.DynamicDim && currentDims[axis] <= 1 {
			continue
		}
		var err error
		currentTensor, currentDims, err = padInteriorAxis(currentTensor, fillValueTensor, currentDims, axis, axisConfig.Interior)
		if err != nil {
			return nil, err
		}
		effectiveEnd[axis] -= axisConfig.Interior
	}

	var err error
	currentTensor, err = sliceCrops(currentTensor, currentDims, effectiveStart, effectiveEnd)
	if err != nil {
		return nil, err
	}
	for axis := range rank {
		effectiveStart[axis] = max(0, effectiveStart[axis])
		effectiveEnd[axis] = max(0, effectiveEnd[axis])
	}
	return padEdges(currentTensor, fillValueTensor, effectiveStart, effectiveEnd)
}

// Pad injects padding on the start, end, or interior of x using fillValue.
func (f *Function) Pad(x, fillValue compute.Value, axesConfig ...compute.PadAxis) (compute.Value, error) {
	operandElement, err := pyelts.CastFrom(x)
	if err != nil {
		return nil, err
	}
	fillElement, err := pyelts.CastFrom(fillValue)
	if err != nil {
		return nil, err
	}
	operandShape, err := f.bld.OpShape(x)
	if err != nil {
		return nil, err
	}
	fillShape, err := f.bld.OpShape(fillValue)
	if err != nil {
		return nil, err
	}
	if !fillShape.IsScalar() {
		return nil, errors.Errorf("Pad: fillValue must be a scalar, got %s", fillShape)
	}
	if operandShape.DType != fillShape.DType {
		return nil, errors.Errorf("Pad: operand dtype %s does not match fillValue dtype %s", operandShape.DType, fillShape.DType)
	}
	outputShape, err := shapeinference.Pad(operandShape, axesConfig...)
	if err != nil {
		return nil, err
	}
	return pyelts.NewE(padTensor(operandElement.Obj, fillElement.Obj, operandShape.Dimensions, outputShape.Dimensions, axesConfig))
}
