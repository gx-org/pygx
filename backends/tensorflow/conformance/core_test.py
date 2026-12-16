"""Runs the GX core conformance tests on the TensorFlow backend."""

from pygx.backends.tensorflow.conformance import runner


if __name__ == "__main__":
  runner.run("core")
