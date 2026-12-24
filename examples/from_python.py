"""The library from Python with NumPy, through its C interface.

Build the compiled library as a shared one and give this script its path:

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
    cmake --build build --target boys_compiled
    python examples/from_python.py build/libboys_compiled.so        (boys_compiled.dll on Windows)
"""

import ctypes
import sys

import numpy as np

library = ctypes.CDLL(sys.argv[1])
_doubles = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
library.boys_all_n_by_order.argtypes = [ctypes.c_int, _doubles, _doubles, ctypes.c_size_t]
library.boys_version.restype = ctypes.c_char_p


def boys(nmax, x):
    """F_n(x) for n = 0, ..., nmax, as an array of the shape (nmax + 1,) + x.shape."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    out = np.empty((nmax + 1,) + x.shape)
    code = library.boys_all_n_by_order(nmax, x, out, x.size)
    if code != 0:
        raise ValueError({1: "the order is not from 0 to 32", 2: "an x is negative or not a number"}[code])
    return out


x = np.linspace(0.0, 50.0, 6)
print("boys", library.boys_version().decode())
print(boys(2, x))
