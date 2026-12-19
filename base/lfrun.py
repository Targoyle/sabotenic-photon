import pathlib
import runpy
import sys


def read_text(self, encoding=None, errors=None, newline=None):
    with open(self, "r", encoding=encoding, errors=errors, newline="") as f:
        return f.read()


def write_text(self, data, encoding=None, errors=None, newline=None):
    with open(self, "w", encoding=encoding, errors=errors, newline="") as f:
        return f.write(data)


pathlib.Path.read_text = read_text
pathlib.Path.write_text = write_text
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
