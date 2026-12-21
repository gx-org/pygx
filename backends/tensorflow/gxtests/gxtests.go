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

// Package gxtests exports a C entry point that runs Go tests evaluating GX
// functions on the TensorFlow backend inside a Python test process using
// testing.Main.
//
// Limitations:
//   - testing.Main exits directly via os.Exit, so host shutdown hooks (such as
//     Python atexit handlers) do not run.
//   - Blaze test sharding (TEST_TOTAL_SHARDS / TEST_SHARD_INDEX) is not
//     supported.
//   - Per-case XML reports (XML_OUTPUT_FILE) are not generated; Blaze uses the
//     process exit code and Go's "--- FAIL" lines appear in the test log.
package gxtests

import "C"

import (
	"os"
	"regexp"
	"slices"
	"strings"
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gx-org/gx/build/ir"
	"github.com/gx-org/gx/interp/eagereval"
	"github.com/gx-org/pygx/backends/tensorflow"
	"github.com/gx-org/pygx/internal/pyelts"
	"github.com/gx-org/pygx"

	// Embed the gxtftests GX package into the test binary.
	_ "github.com/gx-org/pygx/backends/tensorflow/tests"
)

const gxTestsPackagePath = "github.com/gx-org/pygx/backends/tensorflow/tests"

// gxtf_gxtests_main runs the TensorFlow backend Go tests with testing.Main
// and exits the process with the test status.
//
// It replaces os.Args with Go test flags only (-test.v and -test.run from
// TESTBRIDGE_TEST_ONLY) so Python and Blaze arguments never reach flag.Parse.
// The function is called from Python using ctypes
// (see github.com/gx-org/pygx/backends/tensorflow/all_test.py).
//
//export gxtf_gxtests_main
func gxtf_gxtests_main() {
	args := []string{"gxtests", "-test.v"}
	if filter := os.Getenv("TESTBRIDGE_TEST_ONLY"); filter != "" {
		args = append(args, "-test.run="+filter)
	}
	os.Args = args
	testing.Main(regexp.MatchString, []testing.InternalTest{
		{
			Name: "TestTensorFlowBackend",
			F:    testTensorFlowBackend,
		},
	}, nil, nil)
}

func evalIntSlice(t *testing.T, fnName string) []int {
	t.Helper()
	rtm := tensorflow.New(pygx.Builder())
	pkg, err := rtm.Builder().Build(gxTestsPackagePath)
	if err != nil {
		t.Fatalf("Build(%q) failed: %v", gxTestsPackagePath, err)
	}
	fn, ok := pkg.IR().FindFunc(fnName).(*ir.FuncDecl)
	if !ok {
		t.Fatalf("%s is not a *ir.FuncDecl", fnName)
	}
	dev, err := rtm.Device(0)
	if err != nil {
		t.Fatalf("Device(0) failed: %v", err)
	}
	outs, err := eagereval.Run(dev, fn, nil, nil, nil, nil)
	if err != nil {
		t.Fatalf("eagereval.Run(%s) failed: %v", fnName, err)
	}
	if len(outs) != 1 {
		t.Fatalf("eagereval.Run(%s) returned %d values, want 1", fnName, len(outs))
	}
	el, err := pyelts.CastFrom(outs[0])
	if err != nil {
		t.Fatalf("CastFrom output failed: %v", err)
	}
	npArr, err := el.PyObject().CallS("numpy")
	if err != nil {
		t.Fatalf("tensor.numpy() failed: %v", err)
	}
	pyList, err := npArr.CallS("tolist")
	if err != nil {
		t.Fatalf("array.tolist() failed: %v", err)
	}
	items, err := pyList.GoSlice()
	if err != nil {
		t.Fatalf("GoSlice() failed: %v", err)
	}
	got := make([]int, len(items))
	for i, item := range items {
		val, err := item.GoInt()
		if err != nil {
			t.Fatalf("element %d GoInt() failed: %v", i, err)
		}
		got[i] = val
	}
	return got
}

func testTensorFlowBackend(t *testing.T) {
	tests := []struct {
		name string
		want []int
	}{
		{name: "Iota5", want: []int{0, 1, 2, 3, 4}},
		{name: "Iota0", want: []int{}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := evalIntSlice(t, tc.name)
			if !slices.Equal(got, tc.want) {
				t.Errorf("%s() = %v, want %v", tc.name, got, tc.want)
			}
		})
	}
	t.Run("GatherValidation", func(t *testing.T) {
		fn := (&tensorflow.Backend{}).Builder("gather_validation").Main()
		operand, err := fn.Constant([]float32{1, 2, 3, 4, 5, 6, 7, 8}, 2, 2, 2)
		if err != nil {
			t.Fatalf("Constant(operand) failed: %v", err)
		}
		indices, err := fn.Constant([]int32{0, 1}, 2, 1)
		if err != nil {
			t.Fatalf("Constant(indices) failed: %v", err)
		}
		indices2D, err := fn.Constant([]int32{0, 0, 1, 1}, 2, 2)
		if err != nil {
			t.Fatalf("Constant(indices2D) failed: %v", err)
		}
		for _, tc := range []struct {
			name                                           string
			offsetOutputAxes, collapsedAxes, startIndexMap []int
			sliceSizes                                     []int
			wantErrSubstr                                  string
		}{
			{"duplicate_offset_output_axes", []int{0, 0}, []int{0}, []int{0}, []int{1, 2, 2}, "invalid or duplicate offsetOutputAxis"},
			{"wrong_length_offset_output_axes", []int{0}, []int{0}, []int{0}, []int{1, 2, 2}, "offsetOutputAxes"},
			{"wrong_length_slice_sizes", []int{1, 2}, []int{0}, []int{0}, []int{1, 2}, "sliceSizes length"},
			{"negative_start_index_map", []int{1, 2}, []int{0}, []int{-1}, []int{1, 2, 2}, "invalid or duplicate"},
			{"out_of_range_start_index_map", []int{1, 2}, []int{0}, []int{3}, []int{1, 2, 2}, "invalid or duplicate"},
			{"duplicate_start_index_map", []int{1, 2}, []int{0}, []int{0, 0}, []int{1, 2, 2}, "invalid or duplicate"},
			{"indexed_non_unit_slice", []int{1, 2}, []int{0}, []int{0}, []int{2, 2, 2}, "want 1"},
			{"negative_collapsed_axis", []int{1, 2}, []int{-1}, []int{0}, []int{1, 2, 2}, "collapsedSliceAxis"},
			{"out_of_range_collapsed_axis", []int{1, 2}, []int{3}, []int{0}, []int{1, 2, 2}, "collapsedSliceAxis"},
			{"collapsed_non_unit_slice", []int{1, 2}, []int{1}, []int{0}, []int{1, 2, 2}, "want 1"},
			{"duplicate_collapsed_axis", []int{1}, []int{0, 0}, []int{0}, []int{1, 2, 2}, "collapsedSliceAxis"},
			{"negative_slice_size", []int{1, 2}, []int{0}, []int{0}, []int{1, -2, 2}, "unsupported sliceSize"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				startIndices := indices
				if len(tc.startIndexMap) == 2 {
					startIndices = indices2D
				}
				_, err := fn.Gather(operand, startIndices, 1, tc.offsetOutputAxes, tc.collapsedAxes, tc.startIndexMap, tc.sliceSizes, false)
				if err == nil || !strings.Contains(err.Error(), tc.wantErrSubstr) {
					t.Errorf("Gather() err = %v, want substring %q", err, tc.wantErrSubstr)
				}
			})
		}
	})
	t.Run("Transpose", testTranspose)
}

func testTranspose(t *testing.T) {
	rtm := tensorflow.New(pygx.Builder())
	bld := rtm.Backend().Builder("transpose")
	fn := bld.Main()

	t.Run("scalar_empty_perm", func(t *testing.T) {
		scalar, err := fn.Constant([]float32{42.5})
		if err != nil {
			t.Fatalf("Constant failed: %v", err)
		}
		out, err := fn.Transpose(scalar)
		if err != nil {
			t.Fatalf("Transpose(scalar) failed: %v", err)
		}
		gotShape, err := bld.OpShape(out)
		if err != nil {
			t.Fatalf("OpShape failed: %v", err)
		}
		if gotShape.DType != dtypes.Float32 || gotShape.Rank() != 0 {
			t.Fatalf("got shape %s, want scalar float32", gotShape)
		}
		el, err := pyelts.CastFrom(out)
		if err != nil {
			t.Fatalf("CastFrom failed: %v", err)
		}
		gotAtom, err := el.ToAtom()
		if err != nil {
			t.Fatalf("ToAtom failed: %v", err)
		}
		if gotAtom != float32(42.5) {
			t.Errorf("Transpose(scalar) = %v, want 42.5", gotAtom)
		}
	})

	t.Run("bool_2d", func(t *testing.T) {
		x, err := fn.Constant([]bool{true, false, false, false, true, true}, 2, 3)
		if err != nil {
			t.Fatalf("Constant failed: %v", err)
		}
		out, err := fn.Transpose(x, 1, 0)
		if err != nil {
			t.Fatalf("Transpose(bool2D, 1, 0) failed: %v", err)
		}
		gotShape, err := bld.OpShape(out)
		if err != nil {
			t.Fatalf("OpShape failed: %v", err)
		}
		if gotShape.DType != dtypes.Bool || !slices.Equal(gotShape.Dimensions, []int{3, 2}) {
			t.Fatalf("got shape %s, want [3, 2] bool", gotShape)
		}
		el, err := pyelts.CastFrom(out)
		if err != nil {
			t.Fatalf("CastFrom failed: %v", err)
		}
		ha, err := el.ToHostArray()
		if err != nil {
			t.Fatalf("ToHostArray failed: %v", err)
		}
		got, ok := ha.FlatData().([]bool)
		if !ok {
			t.Fatalf("got flat type %T, want []bool", ha.FlatData())
		}
		want := []bool{true, false, false, true, false, true}
		if !slices.Equal(got, want) {
			t.Errorf("Transpose(bool2D) = %v, want %v", got, want)
		}
	})

	t.Run("validation_errors", func(t *testing.T) {
		scalar, err := fn.Constant([]float32{1.0})
		if err != nil {
			t.Fatalf("Constant(scalar) failed: %v", err)
		}
		mat, err := fn.Constant([]float32{1, 2, 3, 4, 5, 6}, 2, 3)
		if err != nil {
			t.Fatalf("Constant(mat) failed: %v", err)
		}
		errorCases := []struct {
			name    string
			operand compute.Value
			perm    []int
		}{
			{name: "nil_operand", operand: nil, perm: nil},
			{name: "scalar_non_empty_perm", operand: scalar, perm: []int{0}},
			{name: "too_few_axes", operand: mat, perm: []int{0}},
			{name: "too_many_axes", operand: mat, perm: []int{0, 1, 2}},
			{name: "negative_axis", operand: mat, perm: []int{-1, 0}},
			{name: "out_of_range_axis", operand: mat, perm: []int{0, 2}},
			{name: "duplicate_axis", operand: mat, perm: []int{0, 0}},
		}
		for _, tc := range errorCases {
			t.Run(tc.name, func(t *testing.T) {
				if _, err := fn.Transpose(tc.operand, tc.perm...); err == nil {
					t.Errorf("Transpose(%s, %v) succeeded, want error", tc.name, tc.perm)
				}
			})
		}
	})
}
