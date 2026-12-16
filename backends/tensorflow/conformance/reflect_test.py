"""Runs the GX reflect conformance tests on the TensorFlow backend."""

from pygx.backends.tensorflow.conformance import runner


if __name__ == "__main__":
  runner.run("reflect")
