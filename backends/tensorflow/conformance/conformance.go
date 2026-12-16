// Package conformance runs the GX conformance test suites on the TensorFlow
// backend inside a Python test process using testing.Main.
//
// Limitations:
//   - testing.Main exits directly via os.Exit, so host shutdown hooks (such as
//     Python atexit handlers) do not run.
//   - Blaze test sharding (TEST_TOTAL_SHARDS / TEST_SHARD_INDEX) is not
//     supported.
//   - Per-case XML reports (XML_OUTPUT_FILE) are not generated; Blaze uses the
//     process exit code and Go's "--- FAIL" lines appear in the test log.
package conformance

import "C"

import (
	"os"
	"regexp"
	"testing"

	"github.com/gx-org/gx/build/builder/testbuild"
	core "github.com/gx-org/gx/build/builder/testdata"
	"github.com/gx-org/gx/internal/testing/testrtm"
	control "github.com/gx-org/gx/stdlib/control/testdata"
	dtype "github.com/gx-org/gx/stdlib/dtype/testdata"
	grad "github.com/gx-org/gx/stdlib/math/grad/testdata"
	math "github.com/gx-org/gx/stdlib/math/testdata"
	num "github.com/gx-org/gx/stdlib/num/testdata"
	rand "github.com/gx-org/gx/stdlib/rand/testdata"
	reflect "github.com/gx-org/gx/stdlib/reflect/testdata"
	shape "github.com/gx-org/gx/stdlib/shape/testdata"
	"github.com/gx-org/gx/tests/compliance"
	gxtests "github.com/gx-org/gx/tests"
	"github.com/gx-org/pygx/backends/tensorflow"
)

// gxtf_conformance_main runs the GX conformance test suite for pkg on the
// TensorFlow backend with testing.Main and exits the process with the test
// status.
//
// It replaces os.Args with Go test flags only (-test.v and -test.run from
// TESTBRIDGE_TEST_ONLY) so Python and Blaze arguments never reach flag.Parse.
// The function is called from Python using ctypes
// (see third_party/gxlang/pygx/backends/tensorflow/conformance/runner.py).
//
//export gxtf_conformance_main
func gxtf_conformance_main(pkg *C.char) {
	pkgName := C.GoString(pkg)
	args := []string{"conformance", "-test.v"}
	if filter := os.Getenv("TESTBRIDGE_TEST_ONLY"); filter != "" {
		args = append(args, "-test.run="+filter)
	}
	os.Args = args
	testing.Main(regexp.MatchString, []testing.InternalTest{
		{
			Name: "TestTensorFlowBackend",
			F: func(t *testing.T) {
				TestTensorFlowBackend(t, pkgName)
			},
		},
	}, nil, nil)
}

type testSuite struct {
	sources *testbuild.SourceFolder
	skip    map[string]bool
}

var testSuites = map[string]testSuite{
	"compliance": {
		sources: compliance.Sources,
		skip: map[string]bool{
			"binary/pow.gx":                   true, // b/592508094
			"convgeneral/conv1d.gx":           true, // b/597373357
			"convgeneral/convnd.gx":           true, // b/597373357
			"convgeneral/layouts.gx":          true, // b/597373357
			"defaultrng/rng.gx":               true, // b/597373891
			"dotgeneral/large.gx":             true, // b/597373891
			"dynamic/conv_input_dilations.gx": true, // b/597373357
			"dynamic/gather.gx":               true, // b/597374029
			"dynamic/isnan.gx":                true, // b/597373891
			"reduce/bitwise.gx":               true, // b/597373891
			"reduce/logical.gx":               true, // b/597373891
			"special/clamp.gx":                true, // b/597373891
			"special/gather.gx":               true, // b/597374029
			"special/identity.gx":             true, // b/597373891
			"special/pad.gx":                  true, // b/597373357
			"special/reducewindow.gx":         true, // b/597373357
			"special/reverse.gx":              true, // b/597373891
			"special/scatter.gx":              true, // b/597373891
			"special/selectandscatter.gx":     true, // b/597373357
			"special/slice.gx":                true, // b/592507487
			"special/transpose.gx":            true, // b/592507487
			"threefry/rng.gx":                 true, // b/597373891
			"unary/bits.gx":                   true, // b/597373891
			"unary/bitwise_not.gx":            true, // b/597373966
			"unary/isfinite.gx":               true, // b/597373891
			"unary/isnan.gx":                  true, // b/597373891
			"where/where.gx":                  true, // b/592507487
		},
	},
	"control": {
		sources: control.Sources,
		skip: map[string]bool{
			"whileop.gx": true, // b/597373674
		},
	},
	"core": {
		sources: core.Sources,
		skip: map[string]bool{
			"generics/concrete01.gx": true, // b/597373891
			"macro.gx":               true, // b/592508449
			"modifystruct.gx":        true, // b/592508449
			"returns.gx":             true, // b/592508449
			"traces/array.gx":        true, // b/592508449
			"traces/scalar.gx":       true, // b/592508449
			"traces/strings.gx":      true, // b/592508449
			"traces/structs.gx":      true, // b/592508449
			"unary/xor01.gx":         true, // b/597373966
			"vjp/vjp.gx":             true, // b/592508449, b/597373674
		},
	},
	"dtype": {
		sources: dtype.Sources,
	},
	"grad": {
		sources: grad.Sources,
		skip: map[string]bool{
			"bool01.gx":           true, // b/592508449
			"bool02.gx":           true, // b/592507487
			"bool03.gx":           true, // b/592507487
			"bool04.gx":           true, // b/592507487
			"bool05.gx":           true, // b/592507487
			"bool06.gx":           true, // b/592507487
			"bool07.gx":           true, // b/592508449
			"cast.gx":             true, // b/592508449
			"const01.gx":          true, // b/592508449
			"const02.gx":          true, // b/592508449
			"const03.gx":          true, // b/592508449
			"const04.gx":          true, // b/592508449
			"const05.gx":          true, // b/592508449
			"const06.gx":          true, // b/592508449
			"const07.gx":          true, // b/592508449
			"const08.gx":          true, // b/592508449
			"const09.gx":          true, // b/592508449
			"const10.gx":          true, // b/592508449
			"const11.gx":          true, // b/592508449
			"generic1.gx":         true, // b/592508449
			"grad_test.gx":        true, // b/592508449
			"method.gx":           true, // b/592508449
			"multiparamshared.gx": true, // b/592508449
			"noduplication.gx":    true, // b/592508449
			"setfor.gx":           true, // b/592508449
			"vjpfunc.gx":          true, // b/592508449
			"vjpfunc2.gx":         true, // b/592508449
			"vjpfunc3.gx":         true, // b/592508449
			"vjpfunc4.gx":         true, // b/592508449
		},
	},
	"math": {
		sources: math.Sources,
		skip: map[string]bool{
			"clamp01.gx":  true, // b/597373891
			"log_grad.gx": true, // b/592508449
			"math.gx":     true, // b/592508094, b/597373891
		},
	},
	"num": {
		sources: num.Sources,
		skip: map[string]bool{
			"conv01.gx":             true, // b/597373357
			"genericshapes.gx":      true, // b/592508449
			"identity01.gx":         true, // b/597373891
			"iota01.gx":             true, // b/597374029
			"num_test.gx":           true, // b/592507487
			"redmax_grad01.gx":      true, // b/592508449
			"reduce01.gx":           true, // b/597373891
			"reducewindow01.gx":     true, // b/597373357
			"reverse01.gx":          true, // b/597373891
			"selectandscatter01.gx": true, // b/597373357
			"sum_grad01.gx":         true, // b/592508449
			"vecmat_grad01.gx":      true, // b/592507487
			"where01.gx":            true, // b/592507487
		},
	},
	"rand": {
		sources: rand.Sources,
		skip: map[string]bool{
			"philox.gx":  true, // b/597373891
			"sources.gx": true, // b/597373891
		},
	},
	"reflect": {
		sources: reflect.Sources,
	},
	"shape": {
		sources: shape.Sources,
		skip: map[string]bool{
			"broadcast_grad.gx": true, // b/592508874
			"gatherslices.gx":   true, // b/597374029
			"pad.gx":            true, // b/597373357
			"scatter.gx":        true, // b/597373891
			"shapes.gx":         true, // b/592507487
			"slice.gx":          true, // b/592507487
			"split01.gx":        true, // b/592507487
			"transpose_axes.gx": true, // b/592507487
		},
	},
}

// TestTensorFlowBackend runs the GX conformance tests for pkgName on the
// TensorFlow backend, skipping unsupported test files via SourceFolder.Filter.
func TestTensorFlowBackend(t *testing.T, pkgName string) {
	suite, ok := testSuites[pkgName]
	if !ok {
		t.Fatalf("unknown conformance package %q", pkgName)
	}
	folder := *suite.sources
	if len(suite.skip) > 0 {
		folder.Filter = func(name string) bool {
			return !suite.skip[name]
		}
	}
	rtm := tensorflow.New(gxtests.NewBuilder())
	testbuild.RunFactory(
		t,
		rtm.Builder().Loader().Importers(),
		testrtm.Factory(rtm, &folder),
	)
}
