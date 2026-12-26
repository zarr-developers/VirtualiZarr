import sys
from dataclasses import dataclass, replace

import numcodecs
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from numcodecs.abc import Codec
from numcodecs.compat import ensure_bytes
from obspec_utils.registry import ObjectStoreRegistry
from obstore.store import LocalStore
from xarray import Dataset
from zarr.abc.codec import ArrayBytesCodec
from zarr.core.metadata.v2 import ArrayV2Metadata
from zarr.registry import register_codec

from conftest import ZLIB_CODEC
from virtualizarr.codecs import FITS_ASCII_CODEC_NAME
from virtualizarr.manifests import ChunkManifest, ManifestArray
from virtualizarr.manifests.utils import create_v3_array_metadata
from virtualizarr.parsers import KerchunkJSONParser, KerchunkParquetParser
from virtualizarr.tests import requires_arro3_io, requires_fastparquet
from virtualizarr.utils import convert_v3_to_v2_metadata, kerchunk_refs_as_json
from virtualizarr.writers.kerchunk import kerchunk_refs_to_parquet


def test_deserialize_to_json():
    refs = {
        "version": 1,
        "refs": {
            ".zgroup": '{"zarr_format":2}',
            ".zattrs": "{}",
            "a/.zarray": '{"shape":[2,3],"chunks":[2,3],"fill_value":0,"order":"C","filters":null,"dimension_separator":".","compressor":null,"attributes":{},"zarr_format":2,"dtype":"<i8"}',
            "a/.zattrs": '{"_ARRAY_DIMENSIONS":["x","y"]}',
            "a/0.0": ["/test.nc", 6144, 48],
        },
    }
    json_expected = {
        "version": 1,
        "refs": {
            ".zgroup": {"zarr_format": 2},
            ".zattrs": {},
            "a/.zarray": {
                "shape": [2, 3],
                "chunks": [2, 3],
                "fill_value": 0,
                "order": "C",
                "filters": None,
                "dimension_separator": ".",
                "compressor": None,
                "attributes": {},
                "zarr_format": 2,
                "dtype": "<i8",
            },
            "a/.zattrs": {
                "_ARRAY_DIMENSIONS": ["x", "y"],
            },
            "a/0.0": ["/test.nc", 6144, 48],
        },
    }
    refs_as_json = kerchunk_refs_as_json(refs)
    assert refs_as_json == json_expected


class TestAccessor:
    def test_accessor_to_kerchunk_dict(self, array_v3_metadata):
        manifest = ChunkManifest(
            entries={"0.0": dict(path="file:///test.nc", offset=6144, length=48)}
        )
        arr = ManifestArray(
            chunkmanifest=manifest,
            metadata=array_v3_metadata(
                shape=(2, 3),
                data_type=np.dtype("<i8"),
                chunks=(2, 3),
                codecs=[],
                fill_value=None,
            ),
        )
        ds = Dataset({"a": (["x", "y"], arr)})

        expected_ds_refs = {
            "version": 1,
            "refs": {
                ".zgroup": '{"zarr_format":2}',
                ".zattrs": "{}",
                "a/.zarray": '{"shape":[2,3],"chunks":[2,3],"fill_value":0,"order":"C","filters":null,"dimension_separator":".","compressor":null,"attributes":{},"zarr_format":2,"dtype":"<i8"}',
                "a/.zattrs": '{"_ARRAY_DIMENSIONS":["x","y"]}',
                "a/0.0": ["/test.nc", 6144, 48],
            },
        }

        result_ds_refs = ds.vz.to_kerchunk(format="dict")
        assert kerchunk_refs_as_json(result_ds_refs) == kerchunk_refs_as_json(
            expected_ds_refs
        )

    def test_accessor_to_kerchunk_dict_empty(self, array_v3_metadata):
        manifest = ChunkManifest(entries={}, shape=(1, 1))
        arr = ManifestArray(
            chunkmanifest=manifest,
            metadata=array_v3_metadata(
                shape=(2, 3),
                data_type=np.dtype("<i8"),
                chunks=(2, 3),
                codecs=[],
                fill_value=None,
            ),
        )
        ds = Dataset({"a": (["x", "y"], arr)})

        expected_ds_refs = {
            "version": 1,
            "refs": {
                ".zgroup": '{"zarr_format":2}',
                ".zattrs": "{}",
                "a/.zarray": '{"shape":[2,3],"chunks":[2,3],"fill_value":0,"order":"C","filters":null,"dimension_separator":".","compressor":null,"attributes":{},"zarr_format":2,"dtype":"<i8"}',
                "a/.zattrs": '{"_ARRAY_DIMENSIONS":["x","y"]}',
            },
        }

        result_ds_refs = ds.vz.to_kerchunk(format="dict")
        assert kerchunk_refs_as_json(result_ds_refs) == kerchunk_refs_as_json(
            expected_ds_refs
        )

    def test_accessor_to_kerchunk_json(self, tmp_path, array_v3_metadata):
        import ujson

        manifest = ChunkManifest(
            entries={"0.0": dict(path="file:///test.nc", offset=6144, length=48)}
        )
        arr = ManifestArray(
            chunkmanifest=manifest,
            metadata=array_v3_metadata(
                shape=(2, 3),
                data_type=np.dtype("<i8"),
                chunks=(2, 3),
                codecs=[],
                fill_value=None,
            ),
        )
        ds = Dataset({"a": (["x", "y"], arr)})

        filepath = tmp_path / "refs.json"

        ds.vz.to_kerchunk(filepath, format="json")

        with open(filepath) as json_file:
            loaded_refs = ujson.load(json_file)

        expected_ds_refs = {
            "version": 1,
            "refs": {
                ".zgroup": '{"zarr_format":2}',
                ".zattrs": "{}",
                "a/.zarray": '{"shape":[2,3],"chunks":[2,3],"fill_value":0,"order":"C","filters":null,"dimension_separator":".","compressor":null,"attributes":{},"zarr_format":2,"dtype":"<i8"}',
                "a/.zattrs": '{"_ARRAY_DIMENSIONS":["x","y"]}',
                "a/0.0": ["/test.nc", 6144, 48],
            },
        }
        assert kerchunk_refs_as_json(loaded_refs) == kerchunk_refs_as_json(
            expected_ds_refs
        )

    def test_write_inlined_chunks_to_dict(self, array_v3_metadata):
        # ManifestArray with mixed inlined+virtual chunks should serialize the
        # inlined positions as `base64:<b64>` strings and the virtual ones as
        # `[path, offset, length]` triples.
        manifest = ChunkManifest(
            entries={
                "0.0": {
                    "path": "",
                    "offset": 0,
                    "length": 8,
                    "data": b"\x01\x02\x03\x04\x05\x06\x07\x08",
                },
                "0.1": {"path": "file:///foo.nc", "offset": 100, "length": 8},
            }
        )
        arr = ManifestArray(
            chunkmanifest=manifest,
            metadata=array_v3_metadata(
                shape=(1, 2),
                data_type=np.dtype("<i4"),
                chunks=(1, 1),
                codecs=[],
                fill_value=None,
            ),
        )
        ds = Dataset({"a": (["x", "y"], arr)})

        result = ds.vz.to_kerchunk(format="dict")
        refs = result["refs"]
        assert refs["a/0.0"] == "base64:AQIDBAUGBwg="
        assert refs["a/0.1"] == ["/foo.nc", 100, 8]

    def test_write_inlined_chunks_roundtrip(self, tmp_path, array_v3_metadata):
        # Write a manifest containing inlined chunks to JSON, then re-parse it
        # with KerchunkJSONParser; the inlined bytes should survive the round trip.
        inlined = b"\x01\x02\x03\x04\x05\x06\x07\x08"
        manifest = ChunkManifest(
            entries={
                "0.0": {"path": "", "offset": 0, "length": 8, "data": inlined},
                "0.1": {"path": "file:///foo.nc", "offset": 100, "length": 8},
            }
        )
        arr = ManifestArray(
            chunkmanifest=manifest,
            metadata=array_v3_metadata(
                shape=(1, 2),
                data_type=np.dtype("<i4"),
                chunks=(1, 1),
                codecs=[],
                fill_value=None,
            ),
        )
        ds = Dataset({"a": (["x", "y"], arr)})

        filepath = tmp_path / "refs.json"
        ds.vz.to_kerchunk(filepath, format="json")

        registry = ObjectStoreRegistry({"file://": LocalStore()})
        manifeststore = KerchunkJSONParser()(f"file://{filepath}", registry=registry)
        roundtripped = manifeststore._group._members["a"]
        assert roundtripped.manifest._inlined == {(0, 0): inlined}
        assert roundtripped.manifest.dict()["0.1"] == {
            "path": "file:///foo.nc",
            "offset": 100,
            "length": 8,
        }

    @requires_arro3_io
    def test_write_inlined_chunks_roundtrip_parquet(self, tmp_path, array_v3_metadata):
        # As above but via the parquet serialization.
        inlined = b"\x01\x02\x03\x04\x05\x06\x07\x08"
        manifest = ChunkManifest(
            entries={
                "0.0": {"path": "", "offset": 0, "length": 8, "data": inlined},
                "0.1": {"path": "file:///foo.nc", "offset": 100, "length": 8},
            }
        )
        arr = ManifestArray(
            chunkmanifest=manifest,
            metadata=array_v3_metadata(
                shape=(1, 2),
                data_type=np.dtype("<i4"),
                chunks=(1, 1),
                codecs=[],
                fill_value=None,
            ),
        )
        ds = Dataset({"a": (["x", "y"], arr)})

        filepath = str(tmp_path / "refs")
        ds.vz.to_kerchunk(filepath, format="parquet")

        registry = ObjectStoreRegistry({"file://": LocalStore()})
        manifeststore = KerchunkParquetParser()(filepath, registry=registry)
        roundtripped = manifeststore._group._members["a"]
        assert roundtripped.manifest._inlined == {(0, 0): inlined}
        assert roundtripped.manifest.dict()["0.1"] == {
            "path": "file:///foo.nc",
            "offset": 100,
            "length": 8,
        }

    @requires_fastparquet
    @requires_arro3_io
    def test_accessor_to_kerchunk_parquet(self, tmp_path, array_v3_metadata):
        import ujson

        chunks_dict = {
            "0.0": {"path": "file:///foo.nc", "offset": 100, "length": 100},
            "0.1": {"path": "file:///foo.nc", "offset": 200, "length": 100},
        }
        manifest = ChunkManifest(entries=chunks_dict)
        arr = ManifestArray(
            chunkmanifest=manifest,
            metadata=array_v3_metadata(
                shape=(2, 4),
                data_type=np.dtype("<i8"),
                chunks=(2, 2),
                codecs=[],
                fill_value=None,
            ),
        )
        ds = Dataset({"a": (["x", "y"], arr)})

        filepath = tmp_path / "refs"

        ds.vz.to_kerchunk(filepath, format="parquet", record_size=2)

        with open(tmp_path / "refs" / ".zmetadata") as f:
            meta = ujson.load(f)
            assert list(meta) == ["metadata", "record_size"]
            assert meta["record_size"] == 2

        df0 = pd.read_parquet(filepath / "a" / "refs.0.parq")

        assert df0.to_dict() == {
            "offset": {0: 100, 1: 200},
            "path": {
                0: "/foo.nc",
                1: "/foo.nc",
            },
            "size": {0: 100, 1: 100},
            "raw": {0: None, 1: None},
        }

    @requires_arro3_io
    @pytest.mark.parametrize("categorical_threshold", [0, 10])
    def test_parquet_missing_chunks(
        self, tmp_path, array_v3_metadata, categorical_threshold
    ):
        """The 9 chunks take up 5 files, but those without any references aren't written."""
        entries = {
            f"{x}.{y}": {"path": "file:///foo.nc", "offset": 8 * x + y, "length": 8}
            for x, y in [(0, 0), (0, 2), (2, 1)]
        }
        arr = ManifestArray(
            chunkmanifest=ChunkManifest(entries=entries, shape=(3, 3)),
            metadata=array_v3_metadata(shape=(3, 3), chunks=(1, 1), codecs=[]),
        )
        ds = Dataset({"a": (["x", "y"], arr)})

        filepath = tmp_path / "refs"
        ds.vz.to_kerchunk(
            filepath,
            format="parquet",
            record_size=2,
            categorical_threshold=categorical_threshold,
        )

        files = sorted((filepath / "a").iterdir())
        assert [f.name for f in files] == ["refs.0.parq", "refs.1.parq", "refs.3.parq"]

        registry = ObjectStoreRegistry({"file://": LocalStore()})
        manifeststore = KerchunkParquetParser()(str(filepath), registry=registry)
        assert manifeststore._group.arrays["a"].manifest.dict() == entries

    @requires_fastparquet
    @requires_arro3_io
    def test_parquet_scalars(self, tmp_path, array_v3_metadata):
        entry = {"path": "file:///foo.nc", "offset": 100, "length": 4}
        arr = ManifestArray(
            chunkmanifest=ChunkManifest(entries={"0": entry}, shape=()),
            metadata=array_v3_metadata(shape=(), chunks=(), codecs=[]),
        )
        loaded = np.float32(2.5)
        ds = Dataset({"virtual": ((), arr), "loaded": ((), loaded)})

        filepath = tmp_path / "refs"
        ds.vz.to_kerchunk(filepath, format="parquet")

        registry = ObjectStoreRegistry({"file://": LocalStore()})
        manifeststore = KerchunkParquetParser()(str(filepath), registry=registry)
        manifests = {k: v.manifest for k, v in manifeststore._group.arrays.items()}
        assert manifests["virtual"].dict() == arr.manifest.dict()
        assert manifests["loaded"]._inlined == {(): loaded.tobytes()}

        file = filepath / "loaded" / "refs.0.parq"
        raw = pd.read_parquet(file, engine="fastparquet")["raw"]
        assert raw[0] == loaded.tobytes()

    @requires_arro3_io
    def test_parquet_name_like_metadata(self, tmp_path, array_v3_metadata):
        """The names of metadata, such as ``.zarray``, also start with ``.z``."""
        entries = {"0": {"path": "file:///foo.nc", "offset": 100, "length": 8}}
        arr = ManifestArray(
            chunkmanifest=ChunkManifest(entries=entries),
            metadata=array_v3_metadata(shape=(1,), chunks=(1,), codecs=[]),
        )

        filepath = tmp_path / "refs"
        Dataset({"wind.z": (["x"], arr)}).vz.to_kerchunk(filepath, format="parquet")

        registry = ObjectStoreRegistry({"file://": LocalStore()})
        manifeststore = KerchunkParquetParser()(str(filepath), registry=registry)
        assert manifeststore._group.arrays["wind.z"].manifest.dict() == entries

    @requires_arro3_io
    def test_parquet_replaces_directory(self, tmp_path, array_v3_metadata):
        def write(name: str) -> None:
            arr = ManifestArray(
                chunkmanifest=ChunkManifest(
                    entries={"0": {"path": "file:///foo.nc", "offset": 0, "length": 8}}
                ),
                metadata=array_v3_metadata(shape=(1,), chunks=(1,), codecs=[]),
            )
            Dataset({name: (["x"], arr)}).vz.to_kerchunk(tmp_path / "refs", "parquet")

        write("old")
        write("new")
        assert {path.name for path in (tmp_path / "refs").iterdir()} == {
            ".zmetadata",
            "new",
        }

    @requires_arro3_io
    def test_parquet_deletes_nothing_else(self, tmp_path, monkeypatch):
        data = tmp_path / "data" / "foo.nc"
        data.parent.mkdir()
        data.touch()
        directory = tmp_path / "refs"
        directory.mkdir()
        (directory / "link").symlink_to(data.parent)

        kerchunk_refs_to_parquet({"version": 1, "refs": {}}, str(directory))
        assert [path.name for path in directory.iterdir()] == [".zmetadata"]
        assert data.exists()

        monkeypatch.chdir(directory)
        with pytest.raises(ValueError, match="holds the current directory"):
            kerchunk_refs_to_parquet({"version": 1, "refs": {}}, str(tmp_path))
        assert data.exists()

    def test_parquet_keeps_directory_if_missing_arro3_io(self, tmp_path, monkeypatch):
        old_file = tmp_path / ".zmetadata"
        old_file.touch()
        monkeypatch.setitem(sys.modules, "arro3.io", None)
        with pytest.raises(ImportError, match="arro3.io"):
            kerchunk_refs_to_parquet({"version": 1, "refs": {}}, str(tmp_path))
        assert old_file.exists()

    @pytest.mark.parametrize("format", ["json", "parquet"])
    def test_filepath_required(self, array_v3_metadata, format):
        arr = ManifestArray(
            chunkmanifest=ChunkManifest(entries={}, shape=(1,)),
            metadata=array_v3_metadata(shape=(1,), chunks=(1,), codecs=[]),
        )
        ds = Dataset({"a": (["x"], arr)})
        with pytest.raises(
            ValueError, match=f"must be provided when format is '{format}"
        ):
            ds.vz.to_kerchunk(format=format)


class TestAccessorZarrV3:
    """Kerchunk references that hold Zarr format 3 metadata (``zarr_format=3``)."""

    def test_accessor_to_kerchunk_dict(self, array_v3_metadata):
        import ujson

        manifest = ChunkManifest(
            entries={"0.0": dict(path="file:///test.nc", offset=6144, length=48)}
        )
        arr = ManifestArray(
            chunkmanifest=manifest,
            metadata=array_v3_metadata(
                shape=(2, 3),
                data_type=np.dtype("<i8"),
                chunks=(2, 3),
                codecs=[],
                fill_value=None,
            ),
        )
        ds = Dataset({"a": (["x", "y"], arr, {"units": "K"})}, attrs={"title": "t"})

        refs = ds.vz.to_kerchunk(format="dict", zarr_format=3)

        assert refs["version"] == 1
        # one zarr.json per node and the default Zarr format 3 chunk keys
        assert set(refs["refs"]) == {"zarr.json", "a/zarr.json", "a/c/0/0"}
        assert refs["refs"]["a/c/0/0"] == ["/test.nc", 6144, 48]
        assert ujson.loads(refs["refs"]["zarr.json"]) == {
            "zarr_format": 3,
            "node_type": "group",
            "attributes": {"title": "t"},
        }
        array_metadata = ujson.loads(refs["refs"]["a/zarr.json"])
        assert array_metadata["zarr_format"] == 3
        assert array_metadata["node_type"] == "array"
        assert array_metadata["shape"] == [2, 3]
        assert array_metadata["data_type"] == "int64"
        assert array_metadata["chunk_grid"]["configuration"]["chunk_shape"] == [2, 3]
        # dimension names and attributes are part of the array metadata
        assert array_metadata["dimension_names"] == ["x", "y"]
        assert array_metadata["attributes"] == {"units": "K"}

    def test_default_is_zarr_format_2(self, array_v3_metadata):
        manifest = ChunkManifest(
            entries={"0.0": dict(path="file:///test.nc", offset=6144, length=48)}
        )
        arr = ManifestArray(
            chunkmanifest=manifest,
            metadata=array_v3_metadata(shape=(2, 3), chunks=(2, 3), codecs=[]),
        )
        ds = Dataset({"a": (["x", "y"], arr)})

        assert ds.vz.to_kerchunk(format="dict") == ds.vz.to_kerchunk(
            format="dict", zarr_format=2
        )
        assert ".zgroup" in ds.vz.to_kerchunk(format="dict")["refs"]

    def test_loaded_variables(self, array_v3_metadata):
        import base64

        import ujson

        manifest = ChunkManifest(
            entries={"0": dict(path="file:///test.nc", offset=6144, length=24)}
        )
        arr = ManifestArray(
            chunkmanifest=manifest,
            metadata=array_v3_metadata(
                shape=(3,), data_type=np.dtype("<i8"), chunks=(3,), codecs=[]
            ),
        )
        x = np.array([10.0, 20.0, 30.0])
        scalar = np.float32(2.5)
        ds = Dataset({"a": (["x"], arr), "s": ((), scalar)}, coords={"x": ("x", x)})

        refs = ds.vz.to_kerchunk(format="dict", zarr_format=3)["refs"]

        # a loaded variable is one inlined chunk, and a scalar's chunk key is "c"
        assert refs["x/c/0"] == "base64:" + base64.b64encode(x.tobytes()).decode()
        assert refs["s/c"] == "base64:" + base64.b64encode(scalar.tobytes()).decode()
        x_metadata = ujson.loads(refs["x/zarr.json"])
        assert x_metadata["shape"] == [3]
        assert x_metadata["dimension_names"] == ["x"]
        assert x_metadata["codecs"] == [
            {"name": "bytes", "configuration": {"endian": "little"}}
        ]
        # xarray reads the _FillValue attribute of a Zarr format 3 array in its encoded form
        assert x_metadata["attributes"]["_FillValue"] == "AAAAAAAA+H8="
        assert ujson.loads(refs["s/zarr.json"])["shape"] == []

    def test_write_inlined_chunks_roundtrip(self, tmp_path, array_v3_metadata):
        # As for Zarr format 2: write a manifest with inlined and virtual chunks to
        # JSON and re-parse it with KerchunkJSONParser.
        inlined = b"\x01\x02\x03\x04\x05\x06\x07\x08"
        manifest = ChunkManifest(
            entries={
                "0.0": {"path": "", "offset": 0, "length": 8, "data": inlined},
                "0.1": {"path": "file:///foo.nc", "offset": 100, "length": 8},
            }
        )
        arr = ManifestArray(
            chunkmanifest=manifest,
            metadata=array_v3_metadata(
                shape=(1, 2),
                data_type=np.dtype("<i4"),
                chunks=(1, 1),
                codecs=[],
                fill_value=None,
            ),
        )
        ds = Dataset({"a": (["x", "y"], arr, {"units": "K"})}, attrs={"title": "t"})

        filepath = tmp_path / "refs.json"
        ds.vz.to_kerchunk(filepath, format="json", zarr_format=3)

        registry = ObjectStoreRegistry({"file://": LocalStore()})
        manifeststore = KerchunkJSONParser()(f"file://{filepath}", registry=registry)
        roundtripped = manifeststore._group._members["a"]
        assert roundtripped.manifest._inlined == {(0, 0): inlined}
        assert roundtripped.manifest.dict()["0.1"] == {
            "path": "file:///foo.nc",
            "offset": 100,
            "length": 8,
        }
        assert roundtripped.metadata.dimension_names == ("x", "y")
        assert roundtripped.metadata.attributes == {"units": "K"}
        assert manifeststore._group.metadata.attributes == {"title": "t"}

    def test_parquet_not_supported(self, tmp_path, array_v3_metadata):
        manifest = ChunkManifest(
            entries={"0.0": dict(path="file:///test.nc", offset=6144, length=48)}
        )
        arr = ManifestArray(
            chunkmanifest=manifest,
            metadata=array_v3_metadata(shape=(2, 3), chunks=(2, 3), codecs=[]),
        )
        ds = Dataset({"a": (["x", "y"], arr)})

        with pytest.raises(NotImplementedError, match="Zarr format 2"):
            ds.vz.to_kerchunk(
                tmp_path / "refs.parquet", format="parquet", zarr_format=3
            )

    def test_invalid_zarr_format(self, array_v3_metadata):
        manifest = ChunkManifest(
            entries={"0.0": dict(path="file:///test.nc", offset=6144, length=48)}
        )
        arr = ManifestArray(
            chunkmanifest=manifest,
            metadata=array_v3_metadata(shape=(2, 3), chunks=(2, 3), codecs=[]),
        )
        ds = Dataset({"a": (["x", "y"], arr)})

        with pytest.raises(ValueError, match="zarr_format must be 2 or 3"):
            ds.vz.to_kerchunk(format="dict", zarr_format=4)


@pytest.mark.parametrize(
    ["dtype", "endian", "expected_dtype_char"],
    [("i8", "little", "<"), ("i8", "big", ">"), ("i1", None, "|")],
)
def test_convert_v3_to_v2_metadata(
    array_v3_metadata, dtype: str, endian: str | None, expected_dtype_char: str
):
    shape = (5, 20)
    chunks = (5, 10)

    codecs = [
        {"name": "bytes", "configuration": {"endian": endian}},
        {
            "name": "numcodecs.delta",
            "configuration": {"dtype": f"{expected_dtype_char}{dtype}"},
        },
        {
            "name": "numcodecs.blosc",
            "configuration": {"cname": "zstd", "clevel": 5, "shuffle": 1},
        },
    ]

    v3_metadata = array_v3_metadata(
        data_type=np.dtype(dtype), shape=shape, chunks=chunks, codecs=codecs
    )
    v2_metadata = convert_v3_to_v2_metadata(v3_metadata)

    assert isinstance(v2_metadata, ArrayV2Metadata)
    assert v2_metadata.shape == shape
    expected_dtype = np.dtype(f"{expected_dtype_char}{dtype}")
    assert v2_metadata.dtype.to_native_dtype() == expected_dtype
    assert v2_metadata.chunks == chunks
    assert v2_metadata.fill_value == 0

    assert v2_metadata.filters
    filter_codec, compressor_codec = v2_metadata.filters
    compressor_config = compressor_codec.get_config()
    assert compressor_config["id"] == "blosc"
    assert compressor_config["cname"] == "zstd"
    assert compressor_config["clevel"] == 5
    assert compressor_config["shuffle"] == 1
    assert compressor_config["blocksize"] == 0

    filters_config = filter_codec.get_config()
    assert filters_config["id"] == "delta"
    expected_delta_dtype = f"{expected_dtype_char}{dtype}"
    assert filters_config["dtype"] == expected_delta_dtype
    assert filters_config["astype"] == expected_delta_dtype
    assert v2_metadata.attributes == {}


def _vlen_string_metadata(shape, chunks):
    return create_v3_array_metadata(
        shape=shape,
        chunk_shape=chunks,
        data_type=np.dtypes.StringDType(),
        fill_value="",
        codecs=[{"name": "vlen-utf8"}],
    )


def test_convert_v3_to_v2_metadata_vlen_string():
    # Zarr v2 has no array-bytes codec; a variable-length string array names its
    # object codec as the first filter instead, and can't be read without it.
    v2_metadata = convert_v3_to_v2_metadata(_vlen_string_metadata((4,), (2,)))
    assert v2_metadata.filters
    assert v2_metadata.filters[0].get_config() == {"id": "vlen-utf8"}


def test_write_inlined_vlen_string_chunks_readable():
    import fsspec
    import zarr
    from numcodecs.vlen import VLenUTF8

    values = np.array(["a", "bb", "ccc", "é"], dtype=object)
    codec = VLenUTF8()
    manifest = ChunkManifest(
        entries={
            str(i): {"path": "", "offset": 0, "length": 0, "data": data}
            for i, data in enumerate(
                [codec.encode(values[:2].copy()), codec.encode(values[2:].copy())]
            )
        }
    )
    arr = ManifestArray(
        chunkmanifest=manifest, metadata=_vlen_string_metadata((4,), (2,))
    )
    refs = Dataset({"a": (["x"], arr)}).vz.to_kerchunk(format="dict")

    fs = fsspec.filesystem("reference", fo=refs)
    zarr_arr = zarr.open_array(fs.get_mapper("a"), mode="r", zarr_format=2)
    np.testing.assert_array_equal(zarr_arr[:], values.astype(str))


TEXT_CODEC_ID = "virtualizarr.tests.text"


class _TextNumcodec(Codec):
    """Store an int64 chunk as comma-separated text.

    Stands in for a custom array-to-bytes codec, such as a GRIB decoder, that has a
    numcodecs implementation as well as a Zarr v3 one.
    """

    codec_id = TEXT_CODEC_ID

    def encode(self, buf):
        return ",".join(str(value) for value in np.asarray(buf).ravel()).encode()

    def decode(self, buf, out=None):
        return np.array(ensure_bytes(buf).decode().split(","), dtype="<i8")


@dataclass(frozen=True)
class _TextCodec(ArrayBytesCodec):
    """The Zarr v3 side of ``_TextNumcodec``; only its metadata is used here."""

    @classmethod
    def from_dict(cls, data):
        return cls()

    def to_dict(self):
        return {"name": TEXT_CODEC_ID}

    def compute_encoded_size(self, input_byte_length, chunk_spec):
        raise NotImplementedError


numcodecs.register_codec(_TextNumcodec)
register_codec(TEXT_CODEC_ID, _TextCodec)


def test_write_custom_array_bytes_codec_readable():
    # regression test for https://github.com/zarr-developers/VirtualiZarr/issues/770
    # Unlike the bytes codec, a custom array-bytes codec does work that the v2 dtype
    # can't, so it must be written as a filter, ahead of the compressor.
    import fsspec
    import zarr
    from numcodecs import Zlib

    values = np.array([1, 22, 333, 4444], dtype="<i8")
    chunk = Zlib(level=1).encode(_TextNumcodec().encode(values))
    manifest = ChunkManifest(
        entries={"0": {"path": "", "offset": 0, "length": 0, "data": chunk}}
    )
    metadata = create_v3_array_metadata(
        shape=(4,),
        chunk_shape=(4,),
        data_type=values.dtype,
        codecs=[{"name": TEXT_CODEC_ID}, ZLIB_CODEC],
    )
    arr = ManifestArray(chunkmanifest=manifest, metadata=metadata)
    refs = Dataset({"a": (["x"], arr)}).vz.to_kerchunk(format="dict")

    fs = fsspec.filesystem("reference", fo=refs)
    zarr_arr = zarr.open_array(fs.get_mapper("a"), mode="r", zarr_format=2)
    np.testing.assert_array_equal(zarr_arr[:], values)


def test_convert_v3_to_v2_metadata_custom_codec_keeps_its_own_byte_order():
    # This codec reads big-endian data and returns normal little-endian numbers.
    # So the dtype must stay little-endian, or the numbers would be read wrongly.
    @dataclass(frozen=True)
    class BigEndianCodec(_TextCodec):
        endian: str = "big"

    metadata = create_v3_array_metadata(
        shape=(4,), chunk_shape=(4,), data_type=np.dtype("<i8"), codecs=[]
    )
    v2_metadata = convert_v3_to_v2_metadata(
        replace(metadata, codecs=(BigEndianCodec(),))
    )
    assert v2_metadata.filters == (_TextNumcodec(),)
    assert v2_metadata.dtype.to_native_dtype() == np.dtype("<i8")


def test_convert_v3_to_v2_metadata_raises_for_codec_without_numcodec():
    # The FITS ASCII table codec has no numcodecs equivalent, so Zarr format 2
    # metadata can't hold it, and leaving it out would make the chunks unreadable.
    metadata = create_v3_array_metadata(
        shape=(2,),
        chunk_shape=(2,),
        data_type=np.dtype([("a", "<i4")]),
        codecs=[
            {
                "name": FITS_ASCII_CODEC_NAME,
                "configuration": {"columns": [["a", 0, 4, "<i4"]], "row_nbytes": 4},
            }
        ],
    )
    with pytest.raises(ValueError, match="zarr_format=3"):
        convert_v3_to_v2_metadata(metadata)


def test_codec_endian_normalizes_enum_and_str():
    # zarr's BytesCodec.endian was an Endian enum through 3.2.x and became a plain str on main
    # (zarr-developers/zarr-python#3968). _codec_endian must return the string either way, so
    # the str shape (which released zarr can't construct) is fed via a stand-in codec.
    from types import SimpleNamespace
    from typing import cast

    from zarr.abc.codec import ArrayBytesCodec
    from zarr.codecs import BytesCodec

    from virtualizarr.utils import _codec_endian

    assert _codec_endian(BytesCodec(endian="big")) == "big"
    assert _codec_endian(BytesCodec(endian="little")) == "little"
    assert _codec_endian(BytesCodec(endian=None)) is None
    # zarr-main shape: endian is already a plain string
    assert _codec_endian(cast(ArrayBytesCodec, SimpleNamespace(endian="big"))) == "big"
    assert _codec_endian(cast(ArrayBytesCodec, SimpleNamespace(endian=None))) is None


def test_warn_if_no_virtual_vars():
    non_virtual_ds = xr.Dataset({"foo": ("x", [10, 20, 30]), "x": ("x", [1, 2, 3])})
    with pytest.warns(UserWarning, match="non-virtual"):
        non_virtual_ds.vz.to_kerchunk()


@pytest.mark.parametrize(
    "zarr_format, expected_key",
    [(2, "s/0"), (3, "s/c")],
)
def test_kerchunk_refs_scalar_manifest_array(manifest_array, zarr_format, expected_key):
    marr = manifest_array(shape=(), chunks=())
    vds = xr.Dataset({"s": xr.Variable(dims=(), data=marr)})
    refs = vds.vz.to_kerchunk(format="dict", zarr_format=zarr_format)
    assert expected_key in refs["refs"]
    assert refs["refs"][expected_key] == ["/foo.0.nc", 0, 4]
