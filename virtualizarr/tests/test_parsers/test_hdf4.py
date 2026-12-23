import struct
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import zarr
from obspec_utils.registry import ObjectStoreRegistry
from obstore.store import LocalStore
from xarray import Dataset

from virtualizarr import open_virtual_dataset
from virtualizarr.manifests import ManifestStore
from virtualizarr.parsers import HDF4Parser

DATA = Path(__file__).resolve().parents[1] / "data"

# A small MODIS fire-mask granule. Vendored from the kerchunk test suite so this
# stays a hermetic, offline test. This granule detected no fires, so all of its
# fire-pixel variables are zero-length and none of its data is contiguous.
FIXTURE = DATA / "MOD14.hdf4"

# Covers what MOD14.hdf4 cannot: a fire-pixel variable that actually holds data,
# stored as a single contiguous deflate-compressed block rather than as chunks.
# Real MOD14 granules with fires in them are behind an Earthdata login, so this is
# a minimal stand-in mimicking their structure, generated with:
#
#     from pyhdf.SD import SD, SDC
#     sd = SD("synthetic_fires.hdf4", SDC.WRITE | SDC.CREATE | SDC.TRUNC)
#     v = sd.create("FP_line", SDC.INT16, (4,))
#     v.setcompress(SDC.COMP_DEFLATE, 6)
#     v[:] = np.array([11, 22, 33, 44], dtype=">i2")
#     v.number_of_active_fires = 4
#     v.long_name = "granule line of fire pixel"
#     v.endaccess()
#     w = sd.create("fire mask", SDC.UINT8, (6, 4))
#     w.setcompress(SDC.COMP_DEFLATE, 6)
#     w[:] = np.arange(24, dtype="u1").reshape(6, 4)
#     w.endaccess()
#     sd.end()
FIRES_FIXTURE = DATA / "synthetic_fires.hdf4"

# Covers the ways of storing an array that neither of those uses. Generated with pyhdf
# 0.11.7:
#
#     import ctypes
#     import numpy as np
#     from pyhdf import _hdfext
#     from pyhdf.SD import SD, SDC
#
#     hdf4 = ctypes.CDLL(_hdfext.__file__)  # for what pyhdf doesn't wrap
#     sd = SD("synthetic_layouts.hdf4", SDC.WRITE | SDC.CREATE | SDC.TRUNC)
#     sd.title = "layouts"
#
#     v = sd.create("contiguous", SDC.FLOAT32, (2, 1, 3, 4))
#     v[:] = np.arange(24, dtype="f4").reshape(2, 1, 3, 4)
#     v.setfillvalue(0)
#     v.attr("valid_range").set(SDC.FLOAT32, [0.5, 23.5])
#     v.units = "K"
#     for axis, name in enumerate(["time", "level", "lat", "lon"]):
#         v.dim(axis).setname(name)
#
#     # Two arrays written in turn, in blocks of 10 bytes. A record is 6 bytes.
#     growing = [sd.create(n, SDC.INT16, (SDC.UNLIMITED, 3)) for n in ("a", "b")]
#     for v in growing:
#         hdf4.SDsetblocksize(v._id, 10)
#     for i in range(4):
#         for v in growing:
#             v[i] = np.arange(3 * i, 3 * i + 3, dtype="i2")
#
#     v = sd.create("one_piece", SDC.INT16, (SDC.UNLIMITED, 3))
#     v[:4] = np.arange(12, dtype="i2").reshape(4, 3)
#
#     # Its records take up two blocks each. One table can list 128 blocks.
#     v = sd.create("appended", SDC.INT16, (SDC.UNLIMITED, 3))
#     hdf4.SDsetblocksize(v._id, 3)
#     v[0] = np.arange(3, dtype="i2")
#
#     # Half of its chunks are never written, and its fill value is set too late.
#     class ChunkDefinition(ctypes.Structure):
#         _fields_ = [("shape", ctypes.c_int32 * 32), ("rest", ctypes.c_int32 * 7)]
#     v = sd.create("chunked", SDC.INT32, (4, 4))
#     hdf4.SDsetchunk(v._id, ChunkDefinition((2, 2)), 1)
#     v[:2] = np.arange(8, dtype="i4").reshape(2, 4)
#     v.setfillvalue(7)
#
#     sd.create("unwritten", SDC.UINT16, (2,))
#     sd.create("unwritten_text", SDC.CHAR8, (2,))
#     v = sd.create("unwritten_compressed", SDC.INT16, (2,))
#     v.setcompress(SDC.COMP_DEFLATE, 6)
#
#     # The last one is array number 11, so the parser can't just add that to its name.
#     for i, name in enumerate(["repeated", "repeated_11", "repeated"]):
#         sd.create(name, SDC.INT8, (1,))[:] = np.array([i], "i1")
#
#     v = sd.create("little_endian", SDC.INT16 | 0x4000, (3,))
#     start, count = (ctypes.c_int32 * 1)(0), (ctypes.c_int32 * 1)(3)
#     hdf4.SDwritedata(v._id, start, None, count, np.arange(3, dtype="i2").ctypes)
#
#     v = sd.create("text", SDC.CHAR8, (2, 2))
#     v[:] = np.array([[b"a", b"b"], [b"c", b"d"]])
#     v.attr("_FillValue").set(SDC.CHAR, "d")
#
#     v = sd.create("text_fill_value", SDC.FLOAT32, (2,))
#     v[:] = np.array([1, 2], "f4")
#     v.attr("_FillValue").set(SDC.CHAR, "c")
#
#     v = sd.create("run_length", SDC.INT16, (8,))
#     v.setcompress(SDC.COMP_RLE)
#     v[:] = np.zeros(8, "i2")
#     v = sd.create("external", SDC.INT16, (2,))
#     v.setexternalfile("external.dat")
#     v[:] = np.arange(2, dtype="i2")
#     sd.end()
#
#     # The array's recorded length isn't updated if the file was closed in between.
#     sd = SD("synthetic_layouts.hdf4", SDC.WRITE)
#     v = sd.select("appended")
#     for i in range(1, 70):
#         v[i] = np.arange(3 * i, 3 * i + 3, dtype="i2")
#     v.endaccess()
#     sd.end()
LAYOUTS_FIXTURE = DATA / "synthetic_layouts.hdf4"
UNSUPPORTED = {"run_length", "external"}


def _registry_and_url(fixture: Path = FIXTURE) -> tuple[ObjectStoreRegistry, str]:
    registry = ObjectStoreRegistry({"file://": LocalStore()})
    return registry, fixture.as_uri()


def test_hdf4_virtual_dataset() -> None:
    registry, url = _registry_and_url()
    parser = HDF4Parser()
    with open_virtual_dataset(url=url, parser=parser, registry=registry) as vds:
        assert isinstance(vds, Dataset)
        assert "fire mask" in vds.variables
        var = vds["fire mask"].variable
        assert var.sizes == {"fire mask_x": 2030, "fire mask_y": 1354}
        assert var.dtype == "uint8"
        # From the text of the attribute "CoreMetadata.0"
        assert vds.attrs["SHORTNAME"] == "MOD14"


def test_hdf4_skip_variables() -> None:
    registry, url = _registry_and_url()
    parser = HDF4Parser(skip_variables=["algorithm QA"])
    with open_virtual_dataset(url=url, parser=parser, registry=registry) as vds:
        assert "fire mask" in vds.variables
        assert "algorithm QA" not in vds.variables


def test_hdf4_chunk_decodes_via_codec() -> None:
    """Read the "fire mask" array back through its byte references and zlib
    codec, asserting the exact max value the kerchunk test suite checks for."""
    registry, url = _registry_and_url()
    store = HDF4Parser()(url, registry)
    arr = zarr.open_array(store, path="fire mask", mode="r")
    assert np.asarray(arr[:]).max() == 5


def test_hdf4_zero_length_variables() -> None:
    """This granule detected no fires, so every `FP_*` fire-pixel variable has
    shape (0,). HDF4 reports a chunk edge of 0 for them, which Zarr rejects, so
    the parser coerces the edge to 1 without altering the (empty) shape."""
    registry, url = _registry_and_url()
    store = HDF4Parser()(url, registry)
    marr = store._group.arrays["FP_line"]
    assert marr.shape == (0,)
    assert marr.metadata.dimension_names == ("0",)
    assert marr.metadata.chunks == (1,)
    assert marr.manifest.shape_chunk_grid == (0,)
    assert marr.manifest.dict() == {}


def test_hdf4_contiguous_deflate_variable_decodes() -> None:
    """A fire-pixel variable holding real data is stored as one contiguous
    deflate-compressed block, not as chunks, so its whole array is a single
    chunk reference."""
    registry, url = _registry_and_url(FIRES_FIXTURE)
    store = HDF4Parser()(url, registry)
    marr = store._group.arrays["FP_line"]
    assert marr.shape == (4,)
    assert marr.metadata.chunks == (4,)
    assert marr.manifest.shape_chunk_grid == (1,)

    arr = zarr.open_array(store, path="FP_line", mode="r")
    np.testing.assert_array_equal(np.asarray(arr[:]), [11, 22, 33, 44])


@pytest.mark.parametrize(
    "fixture, name", [(FIXTURE, "fire mask"), (FIRES_FIXTURE, "FP_line")]
)
def test_hdf4_chunk_shape_is_not_leaked_into_attributes(
    fixture: Path, name: str
) -> None:
    """A variable's chunk shape is metadata, not one of its HDF4 attributes."""
    registry, url = _registry_and_url(fixture)
    store = HDF4Parser()(url, registry)
    assert "chunks" not in store._group.arrays[name].metadata.attributes


def _layouts_store() -> ManifestStore:
    registry, url = _registry_and_url(LAYOUTS_FIXTURE)
    return HDF4Parser(skip_variables=UNSUPPORTED | {"text_fill_value"})(url, registry)


# The values that the official HDF4 library reads from the fixture.
@pytest.mark.parametrize(
    "name, expected",
    [
        ("contiguous", np.arange(24, dtype="f4").reshape(2, 1, 3, 4)),
        ("a", np.arange(12, dtype="i2").reshape(4, 3)),
        ("b", np.arange(12, dtype="i2").reshape(4, 3)),
        ("one_piece", np.arange(12, dtype="i2").reshape(4, 3)),
        ("appended", np.arange(210, dtype="i2").reshape(70, 3)),
        (
            "chunked",
            np.array([[0, 1, 2, 3], [4, 5, 6, 7], *[[-2147483647] * 4] * 2], "i4"),
        ),
        ("unwritten", np.array([32769, 32769], "u2")),
        ("unwritten_text", np.array([b"", b""], "S1")),
        ("unwritten_compressed", np.array([-32767, -32767], "i2")),
        ("repeated", np.array([0], "i1")),
        ("repeated_11", np.array([1], "i1")),
        ("repeated_11_11", np.array([2], "i1")),
        ("little_endian", np.arange(3, dtype="i2")),
        ("text", np.array([[b"a", b"b"], [b"c", b"d"]])),
    ],
)
def test_hdf4_values(name: str, expected: np.ndarray) -> None:
    arr = zarr.open_array(_layouts_store(), path=name, mode="r")
    assert arr.dtype == expected.dtype
    np.testing.assert_array_equal(np.asarray(arr[...]), expected)


# Every other record of "a" is split between blocks that aren't next to each other.
@pytest.mark.parametrize(
    "name, inlined",
    [("a", {(1, 0), (3, 0)}), ("one_piece", set()), ("appended", set())],
)
def test_hdf4_unlimited_dimension(name: str, inlined: set[tuple[int, int]]) -> None:
    """Each record is a chunk, whose data is inlined if it is in several pieces."""
    marr = _layouts_store()._group.arrays[name]
    assert marr.metadata.chunks == (1, 3)
    assert len(marr.manifest.dict()) == marr.shape[0]
    assert set(marr.manifest._inlined) == inlined


def test_hdf4_opens_with_xarray() -> None:
    with xr.open_zarr(_layouts_store(), zarr_format=3, consolidated=False) as ds:
        var = ds["contiguous"]
        assert ds.attrs["title"] == "layouts"
        assert var.dims == tuple(f"contiguous_{x}" for x in ("x", "y", "z", "axis3"))
        assert var.attrs == {
            "time": 2,
            "level": 1,
            "lat": 3,
            "lon": 4,
            "units": "K",
            "valid_range": [0.5, 23.5],
        }
        # The first value is 0, which is the fill value
        assert var.isnull().values.ravel().tolist() == [True] + [False] * 23


def test_hdf4_fill_value_of_another_type() -> None:
    registry, url = _registry_and_url(LAYOUTS_FIXTURE)
    parser = HDF4Parser(skip_variables=UNSUPPORTED)
    with pytest.warns(UserWarning, match="Ignoring the _FillValue of 'text_fill"):
        store = parser(url, registry)
    with xr.open_zarr(store, zarr_format=3, consolidated=False) as ds:
        np.testing.assert_array_equal(ds["text_fill_value"], [1, 2])


@pytest.mark.parametrize(
    "name, error",
    [
        ("run_length", "run-length compression is not supported"),
        ("external", "HDF4 storage type 2 is not supported"),
    ],
)
def test_hdf4_unsupported_storage(name: str, error: str) -> None:
    registry, url = _registry_and_url(LAYOUTS_FIXTURE)
    skip_variables = (UNSUPPORTED | {"text_fill_value"}) - {name}
    with pytest.raises(ValueError, match=f"'{name}': {error}"):
        HDF4Parser(skip_variables=skip_variables)(url, registry)


@pytest.mark.parametrize(
    "old, new, error",
    [
        # Says that the array holds 32-bit floats (5), in big-endian order (1)
        (b"\x01\x05\x20\x01", b"\x01\x05\x20\x02", "unsupported HDF4 number format 2"),
        # The length of its data
        (struct.pack(">I", 96), struct.pack(">I", 95), "only 95 of its 96 bytes"),
    ],
    ids=["number_format", "length"],
)
def test_hdf4_unreadable_array(
    tmp_path: Path, old: bytes, new: bytes, error: str
) -> None:
    path = tmp_path / "file.hdf4"
    path.write_bytes(LAYOUTS_FIXTURE.read_bytes().replace(old, new, 1))
    registry, url = _registry_and_url(path)
    with pytest.raises(ValueError, match=f"'contiguous': {error}"):
        HDF4Parser()(url, registry)


def test_hdf4_nonexistent_group() -> None:
    registry, url = _registry_and_url()
    with pytest.raises(ValueError, match="single root group"):
        HDF4Parser(group="fire mask")(url, registry)


@pytest.mark.parametrize(
    "contents, error",
    [
        (b"\x89HDF\r\n\x1a\n", "not an HDF4 file"),
        # The magic number, then a block of descriptors: how many there are, and the
        # offset of the next block.
        (b"\x0e\x03\x13\x01" + struct.pack(">HI", 1, 0), "HDF4 file is truncated"),
        (b"\x0e\x03\x13\x01" + struct.pack(">HI", 0, 0), "no arrays found"),
    ],
    ids=["hdf5", "truncated", "empty"],
)
def test_hdf4_unreadable_file(tmp_path: Path, contents: bytes, error: str) -> None:
    path = tmp_path / "file.hdf4"
    path.write_bytes(contents)
    registry, url = _registry_and_url(path)
    with pytest.raises(ValueError, match=error):
        HDF4Parser()(url, registry)
