"""Runs the GX control conformance tests on the TensorFlow backend."""

from google3.third_party.gxlang.pygx.backends.tensorflow.conformance import runner


if __name__ == "__main__":
  runner.run("control")
