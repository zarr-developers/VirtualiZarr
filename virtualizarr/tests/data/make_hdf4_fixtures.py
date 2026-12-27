#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy",
#     "pyhdf==0.11.7",
# ]
# ///
"""Generate the synthetic HDF4 files in this directory.

Usage:
    uv run --script virtualizarr/tests/data/make_hdf4_fixtures.py
"""

import ctypes
import os
from pathlib import Path

import numpy as np
from pyhdf import _hdfext
from pyhdf.SD import SD, SDC


class ChunkDefinition(ctypes.Structure):
    _fields_ = [("shape", ctypes.c_int32 * 32), ("rest", ctypes.c_int32 * 7)]


def make_synthetic_fires() -> None:
    sd = SD("synthetic_fires.hdf4", SDC.WRITE | SDC.CREATE | SDC.TRUNC)
    v = sd.create("FP_line", SDC.INT16, (4,))
    v.setcompress(SDC.COMP_DEFLATE, 6)
    v[:] = np.array([11, 22, 33, 44], dtype=">i2")
    v.number_of_active_fires = 4
    v.long_name = "granule line of fire pixel"
    v.endaccess()
    w = sd.create("fire mask", SDC.UINT8, (6, 4))
    w.setcompress(SDC.COMP_DEFLATE, 6)
    w[:] = np.arange(24, dtype="u1").reshape(6, 4)
    w.endaccess()
    sd.end()


def make_synthetic_layouts() -> None:
    hdf4 = ctypes.CDLL(_hdfext.__file__)  # for what pyhdf doesn't wrap
    sd = SD("synthetic_layouts.hdf4", SDC.WRITE | SDC.CREATE | SDC.TRUNC)
    sd.title = "layouts"

    v = sd.create("contiguous", SDC.FLOAT32, (2, 1, 3, 4))
    v[:] = np.arange(24, dtype="f4").reshape(2, 1, 3, 4)
    v.setfillvalue(0)
    v.attr("valid_range").set(SDC.FLOAT32, [0.5, 23.5])
    v.units = "K"
    for axis, name in enumerate(["time", "level", "lat", "lon"]):
        v.dim(axis).setname(name)

    # Two arrays written in turn, in blocks of 10 bytes. A record is 6 bytes.
    growing = [sd.create(n, SDC.INT16, (SDC.UNLIMITED, 3)) for n in ("a", "b")]
    for v in growing:
        hdf4.SDsetblocksize(v._id, 10)
    for i in range(4):
        for v in growing:
            v[i] = np.arange(3 * i, 3 * i + 3, dtype="i2")

    v = sd.create("one_piece", SDC.INT16, (SDC.UNLIMITED, 3))
    v[:4] = np.arange(12, dtype="i2").reshape(4, 3)

    # Its records take up two blocks each. One table can list 128 blocks.
    v = sd.create("appended", SDC.INT16, (SDC.UNLIMITED, 3))
    hdf4.SDsetblocksize(v._id, 3)
    v[0] = np.arange(3, dtype="i2")

    # Half of its chunks are never written, and its fill value is set too late.
    v = sd.create("chunked", SDC.INT32, (4, 4))
    hdf4.SDsetchunk(v._id, ChunkDefinition((2, 2)), 1)
    v[:2] = np.arange(8, dtype="i4").reshape(2, 4)
    v.setfillvalue(7)

    sd.create("unwritten", SDC.UINT16, (2,))
    sd.create("unwritten_text", SDC.CHAR8, (2,))
    v = sd.create("unwritten_compressed", SDC.INT16, (2,))
    v.setcompress(SDC.COMP_DEFLATE, 6)

    # The last one is array number 11, so the parser can't just add that to its name.
    for i, name in enumerate(["repeated", "repeated_11", "repeated"]):
        sd.create(name, SDC.INT8, (1,))[:] = np.array([i], "i1")

    v = sd.create("little_endian", SDC.INT16 | 0x4000, (3,))
    start, count = (ctypes.c_int32 * 1)(0), (ctypes.c_int32 * 1)(3)
    hdf4.SDwritedata(v._id, start, None, count, np.arange(3, dtype="i2").ctypes)

    v = sd.create("text", SDC.CHAR8, (2, 2))
    v[:] = np.array([[b"a", b"b"], [b"c", b"d"]])
    v.attr("_FillValue").set(SDC.CHAR, "d")

    v = sd.create("text_fill_value", SDC.FLOAT32, (2,))
    v[:] = np.array([1, 2], "f4")
    v.attr("_FillValue").set(SDC.CHAR, "c")

    v = sd.create("run_length", SDC.INT16, (8,))
    v.setcompress(SDC.COMP_RLE)
    v[:] = np.zeros(8, "i2")
    v = sd.create("external", SDC.INT16, (2,))
    v.setexternalfile("external.dat")
    v[:] = np.arange(2, dtype="i2")
    sd.end()
    Path("external.dat").unlink()  # the tests only need the file that refers to it

    # The array's recorded length isn't updated if the file was closed in between.
    sd = SD("synthetic_layouts.hdf4", SDC.WRITE)
    v = sd.select("appended")
    for i in range(1, 70):
        v[i] = np.arange(3 * i, 3 * i + 3, dtype="i2")
    v.endaccess()
    sd.end()


if __name__ == "__main__":
    os.chdir(Path(__file__).parent)  # HDF4 files store the path they're created with
    make_synthetic_fires()
    make_synthetic_layouts()
