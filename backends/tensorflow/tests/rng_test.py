"""Test GX Philox random bit generation with a TensorFlow backend.

Ported from StatelessOpsTest (testDeterminismInt, testGetKeyCounterAlg) in
third_party/tensorflow/python/kernel_tests/random/stateless_random_ops_test.py.

The GX Philox state is 3 uint64: a key (1 uint64) followed by a counter
(2 uint64), matching the key and counter of TensorFlow stateless random ops.
"""

import itertools

from absl.testing import absltest
import numpy as np
import tensorflow as tf

from google3.third_party.gxlang.pygx.backends.tensorflow import gxtf
from google3.third_party.gxlang.pygx.backends.tensorflow.tests import gxtftests


def _state(key: int, counter: int, counter_hi: int = 0) -> tf.Tensor:
  return tf.constant([key, counter, counter_hi], dtype=tf.uint64)


class TfRngTest(tf.test.TestCase):

  def setUp(self):
    super().setUp()
    gxtf.verbose_error(True)

  def test_shape_and_dtype(self):
    a32, b32 = gxtftests.RandUint32(_state(7, 17))
    a64, b64 = gxtftests.RandUint64(_state(7, 17))

    self.assertEqual(a32.dtype, tf.uint32)
    self.assertEqual(b32.dtype, tf.uint32)
    self.assertAllEqual(a32.shape, [2, 5])
    self.assertAllEqual(b32.shape, [2, 5])
    self.assertEqual(a64.dtype, tf.uint64)
    self.assertEqual(b64.dtype, tf.uint64)
    self.assertAllEqual(a64.shape, [3])
    self.assertAllEqual(b64.shape, [3])

  def test_state_is_updated(self):
    # Consecutive draws from the same generator must differ.
    a32, b32 = gxtftests.RandUint32(_state(7, 17))
    a64, b64 = gxtftests.RandUint64(_state(7, 17))

    self.assertFalse(np.all(a32.numpy() == b32.numpy()))
    self.assertFalse(np.all(a64.numpy() == b64.numpy()))
    for jit in (False, True):
      self.assertAllEqual(
          tf.function(gxtftests.RandUint32, jit_compile=jit)(_state(7, 17)),
          (a32, b32),
      )
      self.assertAllEqual(
          tf.function(gxtftests.RandUint64, jit_compile=jit)(_state(7, 17)),
          (a64, b64),
      )

  def test_determinism(self):
    # Values should be equal iff the seeds are equal.
    seeds = list(itertools.product(range(3), range(3))) * 2
    values = [
        (seed, gxtftests.RandUint32(_state(*seed))[0].numpy()) for seed in seeds
    ]
    for s0, v0 in values:
      for s1, v1 in values:
        self.assertEqual(s0 == s1, np.all(v0 == v1))

  def test_source(self):
    # A generator seeded by a constant always draws the same values.
    a = gxtftests.RandUint32FromSource()
    b = gxtftests.RandUint32FromSource()

    self.assertEqual(a.dtype, tf.uint32)
    self.assertAllEqual(a.shape, [2, 5])
    self.assertAllEqual(a, b)

  def _eval_modes(self, gx_func, *args):
    return (
        gx_func(*args),
        tf.function(gx_func)(*args),
        tf.function(gx_func, jit_compile=True)(*args),
    )

  def test_go_backend_source0_values(self):
    want_u64 = (
        np.array(
            [
                [5593899049600577110, 15353157502835371651, 596190196732659588],
                [
                    5614058057677614496,
                    9713047263490594073,
                    17857316907901081200,
                ],
            ],
            dtype=np.uint64,
        ),
        np.array(
            [
                [
                    10826104460941062082,
                    13199785683230879330,
                    11346820297660219021,
                ],
                [
                    5989968235824991032,
                    13384425856091111145,
                    3558705469962351023,
                ],
            ],
            dtype=np.uint64,
        ),
    )
    for got in self._eval_modes(gxtftests.RandUint64FromSource0):
      tf.nest.map_structure(self.assertAllEqual, got, want_u64)

    want_f32 = (
        np.array(
            [[0.253272, 0.303246, 0.504397], [0.832296, 0.245392, 0.032319]],
            dtype=np.float32,
        ),
        np.array(
            [[0.198972, 0.526545, 0.597738], [0.968047, 0.904937, 0.586884]],
            dtype=np.float32,
        ),
    )
    for got in self._eval_modes(gxtftests.RandFloat32FromSource0):
      for g, w in zip(got, want_f32):
        self.assertAllClose(g, w, atol=1e-6)

    for got in self._eval_modes(gxtftests.RandUint32ScalarFromSource0):
      self.assertAllEqual(got, np.uint32(1087794774))

  def test_go_backend_philox_state_and_carry(self):
    key = 0x0123456789ABCDEF
    max_u64 = (1 << 64) - 1

    want_u64 = np.array(
        [0x523E0D85ADCA1466, 0xB299DA3F65401425, 0x823CCB40F7CE299F],
        dtype=np.uint64,
    )
    want_next_u64 = gxtftests.RandUint64(_state(key, 3))[0]
    for a, b in self._eval_modes(gxtftests.RandUint64, _state(key, 1)):
      self.assertAllEqual(a, want_u64)
      self.assertAllEqual(b, want_next_u64)

    want_carry = (
        np.array(
            [0xF02791C6, 0xEA2026EE, 0x4FE73934, 0xC174F57D], dtype=np.uint32
        ),
        np.array([0x6AE9FC6315706CF1, 0xDE25ADEA7705DA3A], dtype=np.uint64),
    )
    for got in self._eval_modes(
        gxtftests.RandUint32ThenUint64, _state(key, max_u64, 5)
    ):
      tf.nest.map_structure(self.assertAllEqual, got, want_carry)

    want_wrap = np.array(
        [0xC58CB04BB850222E, 0x7A84FFF914A7A020], dtype=np.uint64
    )
    for _, got in self._eval_modes(
        gxtftests.RandUint32ThenUint64, _state(key, max_u64, max_u64)
    ):
      self.assertAllEqual(got, want_wrap)

  def test_threefry_golden_values_and_counter_wrap(self):
    key = 0x0123456789ABCDEF
    max_u64 = (1 << 64) - 1

    def tf_state(k, ctr):
      return tf.constant([k, ctr], dtype=tf.uint64)

    want_ctr3_u32 = gxtftests.ThreeFryUint32_4(tf_state(key, 3))[0][:2]
    for vals_got, probe_got in self._eval_modes(
        gxtftests.ThreeFryUint32_6, tf_state(key, 0)
    ):
      self.assertEqual(vals_got.dtype, tf.uint32)
      self.assertAllEqual(
          vals_got,
          np.array(
              [
                  2862930057,
                  1798685940,
                  1973758215,
                  3554510355,
                  902882801,
                  2396094436,
              ],
              dtype=np.uint32,
          ),
      )
      self.assertAllEqual(probe_got, want_ctr3_u32)

    # Odd word count (3 words -> 2 blocks) with offset 1 advances counter to 3.
    for vals_got, probe_got in self._eval_modes(
        gxtftests.ThreeFryUint32_3, tf_state(key, 1)
    ):
      self.assertAllEqual(
          vals_got,
          np.array([1973758215, 3554510355, 902882801], dtype=np.uint32),
      )
      self.assertAllEqual(probe_got, want_ctr3_u32)

    # Counter wraparound across MaxUint64 for uint32 advances counter to 1.
    want_ctr1_u32 = np.array([1973758215, 3554510355], dtype=np.uint32)
    for vals_got, probe_got in self._eval_modes(
        gxtftests.ThreeFryUint32_4, tf_state(key, max_u64)
    ):
      self.assertAllEqual(
          vals_got,
          np.array(
              [188576916, 2901984476, 2862930057, 1798685940], dtype=np.uint32
          ),
      )
      self.assertAllEqual(probe_got, want_ctr1_u32)

    # Uint64 with offset 1 advances counter to 4.
    want_ctr4_u64 = gxtftests.ThreeFryUint64_3(tf_state(key, 4))[0][:1]
    for vals_got, probe_got in self._eval_modes(
        gxtftests.ThreeFryUint64_3, tf_state(key, 1)
    ):
      self.assertEqual(vals_got.dtype, tf.uint64)
      self.assertAllEqual(
          vals_got,
          np.array(
              [15266505729992108295, 10291147241650447857, 181511655089183192],
              dtype=np.uint64,
          ),
      )
      self.assertAllEqual(probe_got, want_ctr4_u64)

    # Counter wraparound across MaxUint64 for uint64 advances counter to 3.
    want_ctr3_u64 = np.array([181511655089183192], dtype=np.uint64)
    for vals_got, probe_got in self._eval_modes(
        gxtftests.ThreeFryUint64_4, tf_state(key, max_u64)
    ):
      self.assertAllEqual(
          vals_got,
          np.array(
              [
                  12463928418108273812,
                  7725297290937948297,
                  15266505729992108295,
                  10291147241650447857,
              ],
              dtype=np.uint64,
          ),
      )
      self.assertAllEqual(probe_got, want_ctr3_u64)

    # Scalar output advances counter from 0 to 1.
    want_scalar_ctr1 = gxtftests.ThreeFryScalar(tf_state(42, 1))[0]
    for val_got, next_got in self._eval_modes(
        gxtftests.ThreeFryScalar, tf_state(42, 0)
    ):
      self.assertEqual(val_got.dtype, tf.uint32)
      self.assertEqual(val_got.shape, ())
      self.assertAllEqual(val_got, np.uint32(3732534457))
      self.assertAllEqual(next_got, want_scalar_ctr1)

  def test_threefry_2d_and_empty(self):
    key = 0x0123456789ABCDEF
    seed = tf.constant([key, 0], dtype=tf.uint64)
    want_b = gxtftests.ThreeFryUint32_2D(
        tf.constant([key, 2], dtype=tf.uint64)
    )[0]
    for a, b in self._eval_modes(gxtftests.ThreeFryUint32_2D, seed):
      self.assertEqual(a.shape, (2, 2))
      self.assertFalse(np.all(a.numpy() == b.numpy()))
      self.assertAllEqual(b, want_b)

    empty_seed = tf.constant([key, 1], dtype=tf.uint64)
    want_ctr1_u32 = np.array([1973758215, 3554510355], dtype=np.uint32)
    for empty32, empty64, probe in self._eval_modes(
        gxtftests.ThreeFryEmpty, empty_seed
    ):
      self.assertEqual(empty32.dtype, tf.uint32)
      self.assertEqual(empty32.shape, (0,))
      self.assertEqual(empty64.dtype, tf.uint64)
      self.assertEqual(empty64.shape, (2, 0))
      self.assertAllEqual(probe, want_ctr1_u32)


if __name__ == "__main__":
  absltest.main()
