"""Runs the GX rand conformance tests on the TensorFlow backend."""

from pygx.backends.tensorflow.conformance import runner


if __name__ == "__main__":
  runner.run("rand")
