import base64
import sys
from pathlib import Path
from typing import Any, Callable, Generator, Optional

import numpy as np
import obstore
import pandas as pd
import pytest
import ujson
import xarray as xr
import xarray.testing as xrt
from obspec_utils.registry import ObjectStoreRegistry
from xarray.backends.zarr import FillValueCoder

from virtualizarr.manifests import (
    ChunkManifest,
    ManifestArray,
    ManifestStore,
)
from virtualizarr.parsers import KerchunkJSONParser, KerchunkParquetParser
from virtualizarr.parsers.kerchunk.translator import manifestgroup_from_kerchunk_refs
from virtualizarr.tests import requires_arro3_io, requires_fastparquet
from virtualizarr.writers.kerchunk import kerchunk_refs_to_parquet
from virtualizarr.xarray import open_virtual_dataset

# Written by the kerchunk library, version 0.2.10, for the tests not to depend on it:
#
#     from kerchunk.df import refs_to_dataframe
#     refs_to_dataframe(REFS, "kerchunk_refs", record_size=4, categorical_threshold=1)
PARQUET_FIXTURE = Path(__file__).resolve().parents[1] / "data" / "kerchunk_refs"

# Of the 6 chunks of "a", 3 are missing.
REFS: Any = {
    "version": 1,
    "refs": {
        ".zgroup": '{"zarr_format":2}',
        "a/.zarray": (
            '{"chunks":[1,2],"compressor":null,"dtype":"<i4","fill_value":0,'
            '"filters":null,"order":"C","shape":[3,4],"zarr_format":2}'
        ),
        "a/.zattrs": '{"_ARRAY_DIMENSIONS":["x","y"]}',
        "a/0.0": ["s3://bucket/a.nc", 0, 8],
        "a/1.1": ["s3://bucket/a.nc", 8, 8],
        "a/2.1": ["s3://bucket/b.nc", 100, 8],
        "b/.zarray": (
            '{"chunks":[2],"compressor":null,"dtype":"<i4","fill_value":0,'
            '"filters":null,"order":"C","shape":[2],"zarr_format":2}'
        ),
        "b/.zattrs": '{"_ARRAY_DIMENSIONS":["z"]}',
        "b/0": "base64:AQIDBAUGBwg=",
    },
}


def gen_ds_refs(
    zgroup: str | None = None,
    zarray: str | None = None,
    zattrs: str | None = None,
    chunks: dict[str, list[str | int]] | None = None,
):
    if zgroup is None:
        zgroup = '{"zarr_format":2}'
    if zarray is None:
        zarray = '{"chunks":[2,3],"compressor":null,"dtype":"<i8","fill_value":null,"filters":null,"order":"C","shape":[2,3],"zarr_format":2}'
    if zattrs is None:
        zattrs = '{"_ARRAY_DIMENSIONS":["x","y"],"value": "1"}'
    if chunks is None:
        chunks = {"a/0.0": ["/test1.nc", 6144, 48]}

    return {
        "version": 1,
        "refs": {
            ".zgroup": zgroup,
            "a/.zarray": zarray,
            "a/.zattrs": zattrs,
            **chunks,
        },
    }


@pytest.fixture
def refs_file_factory(
    tmp_path: Path,
) -> Generator[
    Callable[[Optional[Any], Optional[Any], Optional[Any], Optional[Any]], str],
    None,
    None,
]:
    """
    Fixture which defers creation of the references file until the parameters zgroup etc. are known.
    """

    def _refs_file(zgroup=None, zarray=None, zattrs=None, chunks=None) -> str:
        refs = gen_ds_refs(zgroup=zgroup, zarray=zarray, zattrs=zattrs, chunks=chunks)
        url = tmp_path / "refs.json"

        with open(url, "w") as json_file:
            ujson.dump(refs, json_file)

        return str(url)

    yield _refs_file


def test_dataset_from_df_refs(refs_file_factory, local_registry):
    refs_file = refs_file_factory()
    refs_url = f"file://{refs_file}"
    parser = KerchunkJSONParser()
    with open_virtual_dataset(
        url=refs_url, registry=local_registry, parser=parser
    ) as vds:
        assert "a" in vds
        vda = vds["a"]
        assert isinstance(vda.data, ManifestArray)
        assert vda.dims == ("x", "y")
        assert vda.shape == (2, 3)
        assert vda.data.metadata.chunks == (2, 3)
        assert vda.dtype == np.dtype("<i8")
        assert vda.attrs == {"value": "1"}

        assert vda.data.metadata.codecs[0].to_dict() == {
            "configuration": {"endian": "little"},
            "name": "bytes",
        }
        assert vda.data.metadata.fill_value == 0

        assert vda.data.manifest.dict() == {
            "0.0": {"path": "file:///test1.nc", "offset": 6144, "length": 48}
        }


def test_dataset_from_df_refs_with_filters(refs_file_factory, local_registry):
    compressor = [{"elementsize": 4, "id": "shuffle"}, {"id": "zlib", "level": 4}]
    zarray = {
        "chunks": [2, 3],
        "compressor": compressor,
        "dtype": "<i8",
        "fill_value": None,
        "filters": None,
        "order": "C",
        "shape": [2, 3],
        "zarr_format": 2,
    }
    refs_file = refs_file_factory(zarray=ujson.dumps(zarray))
    parser = KerchunkJSONParser(fs_root="file://")
    with open_virtual_dataset(
        url=refs_file, registry=local_registry, parser=parser
    ) as vds:
        vda = vds["a"]
        assert vda.data.metadata.codecs[1].to_dict() == {
            "name": "numcodecs.shuffle",
            "configuration": {"elementsize": 4},
        }


def test_empty_chunk_manifest(refs_file_factory, local_registry):
    zarray = {
        "chunks": [50, 100],
        "compressor": None,
        "dtype": "<i8",
        "fill_value": 100,
        "filters": None,
        "order": "C",
        "shape": [100, 200],
        "zarr_format": 2,
    }
    refs_file = refs_file_factory(zarray=ujson.dumps(zarray), chunks={})
    parser = KerchunkJSONParser()
    with open_virtual_dataset(
        url=refs_file, registry=local_registry, parser=parser
    ) as vds:
        assert "a" in vds.variables
        assert isinstance(vds["a"].data, ManifestArray)
        assert vds["a"].sizes == {"x": 100, "y": 200}
        assert vds["a"].data.metadata.chunks == (50, 100)


@pytest.mark.parametrize(
    "fill_value_attr",
    [-9999.0, FillValueCoder.encode(-9999.0, np.dtype("<f4"))],
    ids=["plain", "encoded"],
)
def test_float_fill_value_attribute(refs_file_factory, local_registry, fill_value_attr):
    # regression test for GH issue #989
    values = np.array([1.0, -9999.0], dtype="<f4")
    zarray = {
        "chunks": [2],
        "compressor": None,
        "dtype": "<f4",
        "fill_value": None,
        "filters": None,
        "order": "C",
        "shape": [2],
        "zarr_format": 2,
    }
    zattrs = {"_ARRAY_DIMENSIONS": ["x"], "_FillValue": fill_value_attr}
    refs_file = refs_file_factory(
        zarray=ujson.dumps(zarray),
        zattrs=ujson.dumps(zattrs),
        chunks={"a/0": "base64:" + base64.b64encode(values.tobytes()).decode()},
    )
    with open_virtual_dataset(
        url=refs_file,
        registry=local_registry,
        parser=KerchunkJSONParser(),
        loadable_variables=["a"],
    ) as vds:
        np.testing.assert_array_equal(vds["a"], [1.0, np.nan])


def test_null_chunk_reference_treated_as_missing():
    """Test that a kerchunk chunk reference containing NaN (from JSON null) is treated as missing."""
    from virtualizarr.parsers.kerchunk.translator import chunkentry_from_kerchunk

    # In kerchunk parquet format, a JSON null in the chunk reference deserializes to NaN
    # This should be interpreted as a missing/uninitialized chunk
    chunk_entry = chunkentry_from_kerchunk([float("nan")])

    assert chunk_entry["path"] == ""
    assert chunk_entry["offset"] == 0
    assert chunk_entry["length"] == 0


@pytest.fixture(params=["json", pytest.param("parquet", marks=requires_arro3_io)])
def parse_whole_file_reference(request, tmp_path) -> Callable:
    """
    Returns a function that parses references to an array whose only chunk is a file.

    The registry covers the references, and one store in memory with the file data.bin.
    """
    (tmp_path / "registered").mkdir()
    refs_url = f"file://{tmp_path}/registered/refs.{request.param}"
    memory_store = obstore.store.MemoryStore()
    memory_store.put("data.bin", np.arange(6, dtype="<i8").tobytes())
    registry = ObjectStoreRegistry(
        {
            f"file://{tmp_path}/registered": obstore.store.LocalStore(
                tmp_path / "registered"
            ),
            "memory://bucket": memory_store,
        }
    )

    def parse(path: str, **kwargs) -> ManifestStore:
        if request.param == "json":
            refs = gen_ds_refs(chunks={"a/0.0": [path]})
            (tmp_path / "registered" / "refs.json").write_text(ujson.dumps(refs))
            return KerchunkJSONParser(**kwargs)(refs_url, registry=registry)
        # Parquet references say the same with an offset and size of zero
        refs = gen_ds_refs(chunks={"a/0.0": [path, 0, 0]})
        kerchunk_refs_to_parquet(refs, refs_url)
        return KerchunkParquetParser(**kwargs)(refs_url, registry=registry)

    return parse


@pytest.mark.parametrize(
    "path, fs_root",
    [("memory://bucket/data.bin", None), ("data.bin", "memory://bucket/")],
    ids=["absolute", "relative"],
)
def test_whole_file_reference(parse_whole_file_reference, path, fs_root):
    manifest_store = parse_whole_file_reference(path, fs_root=fs_root)

    marr = manifest_store._group.arrays["a"]
    assert marr.manifest.dict() == {
        "0.0": {"path": "memory://bucket/data.bin", "offset": 0, "length": 48}
    }
    with xr.open_zarr(manifest_store, consolidated=False, zarr_format=3) as ds:
        np.testing.assert_array_equal(ds["a"], [[0, 1, 2], [3, 4, 5]])


@pytest.mark.parametrize(
    "path",
    [
        "file://{tmp_path}/data.bin",
        "{tmp_path}/data.bin",
        "simplecache::file://{tmp_path}/registered/data.bin",
    ],
)
def test_whole_file_reference_outside_the_registry(
    parse_whole_file_reference, tmp_path, path
):
    for directory in (tmp_path, tmp_path / "registered"):
        (directory / "data.bin").write_bytes(bytes(48))

    with pytest.raises(ValueError, match="Could not find an ObjectStore"):
        parse_whole_file_reference(path.format(tmp_path=tmp_path))


def test_whole_file_reference_needs_a_registry():
    refs = gen_ds_refs(chunks={"a/0.0": ["memory://bucket/data.bin"]})
    with pytest.raises(ValueError, match="registry"):
        manifestgroup_from_kerchunk_refs(refs)


@requires_arro3_io
def test_kerchunk_parquet_sparse_array(tmp_path, local_registry):
    """
    Integration test: kerchunk parquet with sparse chunks (some missing) should work.

    This tests reading a kerchunk parquet where not all chunks are present,
    which is a common case for sparse arrays.
    """
    # Create refs with only one chunk defined (sparse array)
    refs = {
        "version": 1,
        "refs": {
            ".zgroup": '{"zarr_format":2}',
            "a/.zarray": '{"chunks":[2,3],"compressor":null,"dtype":"<i8","fill_value":0,"filters":null,"order":"C","shape":[4,3],"zarr_format":2}',
            "a/.zattrs": '{"_ARRAY_DIMENSIONS":["x","y"]}',
            "a/0.0": ["/test1.nc", 6144, 48],
            # a/1.0 is intentionally missing - sparse array
        },
    }

    ref_filepath = tmp_path / "sparse.parq"
    kerchunk_refs_to_parquet(refs, str(ref_filepath))

    parser = KerchunkParquetParser()
    with open_virtual_dataset(
        url=str(ref_filepath),
        registry=local_registry,
        parser=parser,
    ) as vds:
        assert "a" in vds.variables
        manifest = vds["a"].data.manifest.dict()
        # Chunk 0.0 should have valid reference
        assert manifest["0.0"]["path"] == "file:///test1.nc"
        assert manifest["0.0"]["offset"] == 6144
        assert manifest["0.0"]["length"] == 48
        # Chunk 1.0 is not in manifest (sparse array - missing chunks omitted)
        assert "1.0" not in manifest


@pytest.fixture
def kerchunk_parquet_store(tmp_path, array_v3_metadata) -> obstore.store.MemoryStore:
    """A store of Kerchunk Parquet references to an array of 6 chunks, held 2 to a file."""
    entries = {
        "0": {"path": "file:///test.nc", "offset": 6144, "length": 4},
        "1": {"path": "", "offset": 0, "length": 4, "data": b"\x01\x00\x02\x00"},
        # chunk 2 is missing, and so are both chunks of the last file
        "3": {"path": "file:///test.nc", "offset": 6148, "length": 4},
    }
    marr = ManifestArray(
        chunkmanifest=ChunkManifest(entries, shape=(6,)),
        metadata=array_v3_metadata(
            shape=(12,), chunks=(2,), data_type=np.dtype("int16")
        ),
    )
    vds = xr.Dataset({"a": (["x"], marr)})
    vds.vz.to_kerchunk(str(tmp_path / "refs.parquet"), format="parquet", record_size=2)
    assert not (tmp_path / "refs.parquet" / "a" / "refs.2.parq").exists()

    memory_store = obstore.store.MemoryStore()
    for file in tmp_path.rglob("*"):
        if file.is_file():
            memory_store.put(str(file.relative_to(tmp_path)), file)
    return memory_store


@requires_arro3_io
@pytest.mark.parametrize("url", ["memory:///refs.parquet", "memory:///refs.parquet/"])
def test_kerchunk_parquet_all_kinds_of_chunk(kerchunk_parquet_store, url, monkeypatch):
    # fastparquet isn't needed to read the references. A None entry makes any later
    # import of it fail.
    monkeypatch.setitem(sys.modules, "fastparquet", None)
    registry = ObjectStoreRegistry({"memory://": kerchunk_parquet_store})

    manifeststore = KerchunkParquetParser()(url, registry=registry)

    manifest = manifeststore._group._members["a"].manifest
    assert manifest.shape_chunk_grid == (6,)
    assert manifest._inlined == {(1,): b"\x01\x00\x02\x00"}
    chunks = manifest.dict()
    assert set(chunks) == {"0", "1", "3"}
    assert chunks["0"] == {"path": "file:///test.nc", "offset": 6144, "length": 4}
    assert chunks["3"] == {"path": "file:///test.nc", "offset": 6148, "length": 4}


@requires_arro3_io
def test_kerchunk_parquet_damaged_file(kerchunk_parquet_store):
    """The chunks of a damaged file must not be silently treated as missing."""
    path = "refs.parquet/a/refs.1.parq"
    contents = bytes(kerchunk_parquet_store.get(path).bytes())
    kerchunk_parquet_store.put(path, contents[: len(contents) // 2])
    registry = ObjectStoreRegistry({"memory://": kerchunk_parquet_store})

    with pytest.raises(ValueError, match="refs.1.parq is not a valid Parquet file"):
        KerchunkParquetParser()("memory:///refs.parquet", registry=registry)


def test_scalar_variable_manifest_shape(refs_file_factory, local_registry):
    """Scalar variables from kerchunk refs should produce a manifest with shape (), not (1,)."""
    zarray = '{"chunks":[],"compressor":null,"dtype":"<i4","fill_value":null,"filters":null,"order":"C","shape":[],"zarr_format":2}'
    zattrs = '{"_ARRAY_DIMENSIONS":[]}'
    refs_file = refs_file_factory(
        zarray=zarray,
        zattrs=zattrs,
        chunks={"a/0": ["/test1.nc", 100, 4]},
    )
    parser = KerchunkJSONParser()
    with open_virtual_dataset(
        url=refs_file, registry=local_registry, parser=parser
    ) as vds:
        assert vds["a"].shape == ()
        assert vds["a"].data.manifest.shape_chunk_grid == ()


def test_handle_relative_paths(refs_file_factory, local_registry):
    # deliberately use relative path here, see https://github.com/zarr-developers/VirtualiZarr/pull/243#issuecomment-2492341326
    refs_file = refs_file_factory(chunks={"a/0.0": ["test1.nc", 6144, 48]})
    parser = KerchunkJSONParser()
    with pytest.raises(ValueError, match="must be absolute posix paths"):
        with open_virtual_dataset(
            url=refs_file,
            registry=local_registry,
            parser=parser,
        ) as _:
            pass

    refs_file = refs_file_factory(chunks={"a/0.0": ["./test1.nc", 6144, 48]})
    parser = KerchunkJSONParser()
    with pytest.raises(ValueError, match="must be absolute posix paths"):
        with open_virtual_dataset(
            url=refs_file,
            registry=local_registry,
            parser=parser,
        ) as _:
            pass

    parser = KerchunkJSONParser(fs_root="some_directory/")
    with pytest.raises(
        ValueError, match="fs_root must be an absolute filesystem directory path or URI"
    ):
        with open_virtual_dataset(
            url=refs_file,
            registry=local_registry,
            parser=parser,
        ) as _:
            pass

    parser = KerchunkJSONParser(fs_root="/some_directory/file.nc")
    with pytest.raises(
        ValueError, match="fs_root must be an absolute filesystem directory path or URI"
    ):
        with open_virtual_dataset(
            url=refs_file,
            registry=local_registry,
            parser=parser,
        ) as _:
            pass
    parser = KerchunkJSONParser(fs_root="/some_directory/")
    with open_virtual_dataset(
        url=refs_file,
        registry=local_registry,
        parser=parser,
    ) as vds:
        vda = vds["a"]
        assert vda.data.manifest.dict() == {
            "0.0": {
                "path": "file:///some_directory/test1.nc",
                "offset": 6144,
                "length": 48,
            }
        }

    parser = KerchunkJSONParser(fs_root="file:///some_directory/")
    with open_virtual_dataset(
        url=refs_file,
        registry=local_registry,
        parser=parser,
    ) as vds:
        vda = vds["a"]
        assert vda.data.manifest.dict() == {
            "0.0": {
                "path": "file:///some_directory/test1.nc",
                "offset": 6144,
                "length": 48,
            }
        }


@pytest.mark.parametrize(
    "fs_root, expected_path",
    [
        ("s3://some_bucket/", "s3://some_bucket/test1.nc"),
        ("s3://some_bucket", "s3://some_bucket/test1.nc"),
        ("s3://", "s3://test1.nc"),
    ],
)
def test_relative_path_to_absolute_cloud_url(
    refs_file_factory, local_registry, fs_root, expected_path
):
    # regression test for https://github.com/zarr-developers/VirtualiZarr/issues/975
    refs_file = refs_file_factory(chunks={"a/0.0": ["test1.nc", 6144, 48]})
    parser = KerchunkJSONParser(fs_root=fs_root)
    with open_virtual_dataset(
        url=refs_file,
        registry=local_registry,
        parser=parser,
    ) as vds:
        vda = vds["a"]
        assert vda.data.manifest.dict() == {
            "0.0": {
                "path": expected_path,
                "offset": 6144,
                "length": 48,
            }
        }


@pytest.mark.parametrize(
    "reference_format",
    ["json", "invalid", pytest.param("parquet", marks=requires_arro3_io)],
)
def test_open_virtual_dataset_existing_kerchunk_refs(
    tmp_path, netcdf4_virtual_dataset, reference_format, local_registry
):
    example_reference_dict = netcdf4_virtual_dataset.vz.to_kerchunk(format="dict")

    if reference_format == "invalid":
        # Test invalid file format leads to ValueError
        ref_filepath = tmp_path / "ref.csv"
        with open(ref_filepath.as_posix(), mode="w") as of:
            of.write("tmp")
        parser = KerchunkJSONParser(fs_root="file://")
        with pytest.raises(ValueError):
            with open_virtual_dataset(
                url=ref_filepath.as_posix(),
                registry=local_registry,
                parser=parser,
            ) as _:
                pass
    else:
        # Test valid json and parquet reference formats
        if reference_format == "json":
            ref_filepath = tmp_path / "ref.json"
            with open(ref_filepath, "w") as json_file:
                ujson.dump(example_reference_dict, json_file)
            parser = KerchunkJSONParser(fs_root="file://")
        if reference_format == "parquet":
            ref_filepath = tmp_path / "ref.parquet"
            kerchunk_refs_to_parquet(example_reference_dict, str(ref_filepath))
            parser = KerchunkParquetParser(fs_root="file://")
        expected_refs = netcdf4_virtual_dataset.vz.to_kerchunk(format="dict")
        with open_virtual_dataset(
            url=ref_filepath.as_posix(),
            registry=local_registry,
            parser=parser,
            loadable_variables=[],
        ) as vds:
            # Inconsistent results! https://github.com/zarr-developers/VirtualiZarr/pull/73#issuecomment-2040931202
            # assert vds.vz.to_kerchunk(format='dict') == example_reference_dict
            refs = vds.vz.to_kerchunk(format="dict")
            expected_refs = netcdf4_virtual_dataset.vz.to_kerchunk(format="dict")
            assert refs["refs"]["air/0.0.0"] == expected_refs["refs"]["air/0.0.0"]
            assert refs["refs"]["lon/0"] == expected_refs["refs"]["lon/0"]
            assert refs["refs"]["lat/0"] == expected_refs["refs"]["lat/0"]
            assert refs["refs"]["time/0"] == expected_refs["refs"]["time/0"]

            assert list(vds) == list(netcdf4_virtual_dataset)
            assert set(vds.coords) == set(netcdf4_virtual_dataset.coords)
            assert set(vds.variables) == set(netcdf4_virtual_dataset.variables)


def _refs_with_one_inlined_one_virtual(inline_repr: str) -> dict:
    """Kerchunk refs describing a (2, 4) int32 array with two (1, 4) chunks:
    position (0, 0) is inlined (carrying ``inline_repr``), position (1, 0) is virtual."""
    return {
        "version": 1,
        "refs": {
            ".zgroup": '{"zarr_format":2}',
            "a/.zarray": (
                '{"chunks":[1,4],"compressor":null,"dtype":"<i4",'
                '"fill_value":null,"filters":null,"order":"C",'
                '"shape":[2,4],"zarr_format":2}'
            ),
            "a/.zattrs": '{"_ARRAY_DIMENSIONS":["x","y"]}',
            "a/0.0": inline_repr,
            "a/1.0": ["/test.nc", 6144, 16],
        },
    }


@pytest.mark.parametrize(
    "inline_repr, expected_bytes",
    [
        ("base64:AQIDBAUGBwg=", b"\x01\x02\x03\x04\x05\x06\x07\x08"),
        ("hello, w!", b"hello, w!"),
    ],
    ids=["base64", "raw_string"],
)
def test_parse_inline_refs_json(inline_repr, expected_bytes):
    refs = _refs_with_one_inlined_one_virtual(inline_repr)

    memory_store = obstore.store.MemoryStore()
    memory_store.put("refs.json", ujson.dumps(refs).encode())
    registry = ObjectStoreRegistry({"memory://": memory_store})
    parser = KerchunkJSONParser()
    manifeststore = parser("memory:///refs.json", registry=registry)

    marr = manifeststore._group._members["a"]
    assert marr.manifest._inlined == {(0, 0): expected_bytes}
    assert marr.manifest.dict() == {
        "0.0": {
            "path": "__inlined__",
            "offset": 0,
            "length": len(expected_bytes),
            "data": expected_bytes,
        },
        "1.0": {"path": "file:///test.nc", "offset": 6144, "length": 16},
    }


@requires_arro3_io
def test_parse_parquet_of_kerchunk_library(local_registry):
    parser = KerchunkParquetParser()
    arrays = parser(str(PARQUET_FIXTURE), registry=local_registry)._group.arrays
    assert arrays["a"].manifest.dict() == {
        "0.0": {"path": "s3://bucket/a.nc", "offset": 0, "length": 8},
        "1.1": {"path": "s3://bucket/a.nc", "offset": 8, "length": 8},
        "2.1": {"path": "s3://bucket/b.nc", "offset": 100, "length": 8},
    }
    assert arrays["b"].manifest._inlined == {(0,): bytes(range(1, 9))}


@requires_fastparquet
@requires_arro3_io
def test_write_same_parquet_as_kerchunk_library(tmp_path):
    def read_tables(directory: Path) -> dict[str, dict]:
        tables = {
            str(path.relative_to(directory)): pd.read_parquet(
                path, engine="fastparquet"
            )
            for path in directory.rglob("*.parq")
        }
        # kerchunk stores the paths as categories, which have another missing value
        return {
            name: table.astype(object).fillna("missing").to_dict("list")
            for name, table in tables.items()
        }

    kerchunk_refs_to_parquet(
        REFS, str(tmp_path), record_size=4, categorical_threshold=1
    )

    assert read_tables(tmp_path) == read_tables(PARQUET_FIXTURE)

    metadata, expected_metadata = (
        ujson.loads((directory / ".zmetadata").read_text())
        for directory in (tmp_path, PARQUET_FIXTURE)
    )
    assert metadata == expected_metadata


@requires_arro3_io
def test_parse_inline_refs_parquet(tmp_path, local_registry):
    expected_bytes = b"\x01\x02\x03\x04\x05\x06\x07\x08"
    refs = _refs_with_one_inlined_one_virtual("base64:" + "AQIDBAUGBwg=")

    ref_filepath = tmp_path / "ref.parquet"
    kerchunk_refs_to_parquet(refs, str(ref_filepath))

    parser = KerchunkParquetParser()
    manifeststore = parser(ref_filepath.as_posix(), registry=local_registry)

    marr = manifeststore._group._members["a"]
    assert marr.manifest._inlined == {(0, 0): expected_bytes}
    assert marr.manifest.dict() == {
        "0.0": {
            "path": "__inlined__",
            "offset": 0,
            "length": len(expected_bytes),
            "data": expected_bytes,
        },
        "1.0": {"path": "file:///test.nc", "offset": 6144, "length": 16},
    }


@pytest.mark.asyncio
async def test_read_inline_and_virtual_refs_end_to_end():
    # Parse a refs dict containing one inlined chunk and one virtual chunk,
    # then round-trip both through ManifestStore.get: the inlined chunk must
    # come back from memory and the virtual chunk must be fetched from the
    # target file via the object store registry.
    from zarr.core.buffer import default_buffer_prototype

    inlined_bytes = b"\x01\x02\x03\x04\x05\x06\x07\x08"
    virtual_bytes = b"\xaa\xbb\xcc\xdd\xee\xff\x11\x22"

    refs = {
        "version": 1,
        "refs": {
            ".zgroup": '{"zarr_format":2}',
            "a/.zarray": (
                '{"chunks":[1,4],"compressor":null,"dtype":"<i4",'
                '"fill_value":null,"filters":null,"order":"C",'
                '"shape":[2,4],"zarr_format":2}'
            ),
            "a/.zattrs": '{"_ARRAY_DIMENSIONS":["x","y"]}',
            "a/0.0": "base64:AQIDBAUGBwg=",
            "a/1.0": ["memory:///test.nc", 0, len(virtual_bytes)],
        },
    }

    memory_store = obstore.store.MemoryStore()
    memory_store.put("refs.json", ujson.dumps(refs).encode())
    memory_store.put("test.nc", virtual_bytes)

    registry = ObjectStoreRegistry({"memory://": memory_store})
    parser = KerchunkJSONParser()
    manifeststore = parser("memory:///refs.json", registry=registry)

    inlined_result = await manifeststore.get(
        "a/c/0/0", prototype=default_buffer_prototype()
    )
    assert inlined_result.to_bytes() == inlined_bytes

    virtual_result = await manifeststore.get(
        "a/c/1/0", prototype=default_buffer_prototype()
    )
    assert virtual_result.to_bytes() == virtual_bytes


@pytest.mark.parametrize("skip_variables", ["a", ["a"]])
def test_skip_variables(refs_file_factory, skip_variables, local_registry):
    refs_file = refs_file_factory()
    parser = KerchunkJSONParser(skip_variables=skip_variables, fs_root="file://")
    with open_virtual_dataset(
        url=refs_file,
        registry=local_registry,
        parser=parser,
    ) as vds:
        assert all(var not in vds for var in skip_variables)


def gen_ds_refs_zarr_v3(
    arrays: dict[str, dict[str, Any]] | None = None,
    chunks: dict[str, list[str | int] | str] | None = None,
    prefix: str = "",
):
    """Kerchunk references holding Zarr format 3 metadata for a group at ``prefix``."""

    def array_metadata(**overrides):
        metadata = {
            "zarr_format": 3,
            "node_type": "array",
            "shape": [2, 3],
            "data_type": "int64",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 3]}},
            "chunk_key_encoding": {
                "name": "default",
                "configuration": {"separator": "/"},
            },
            "fill_value": 0,
            "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
            "attributes": {"value": "1"},
            "dimension_names": ["x", "y"],
        }
        return {**metadata, **overrides}

    if arrays is None:
        arrays = {"a": {}}
    if chunks is None:
        chunks = {"a/c/0/0": ["/test1.nc", 6144, 48]}

    group_metadata = {
        "zarr_format": 3,
        "node_type": "group",
        "attributes": {"title": "t"},
    }
    refs: dict[str, Any] = {f"{prefix}zarr.json": ujson.dumps(group_metadata)}
    for name, overrides in arrays.items():
        refs[f"{prefix}{name}/zarr.json"] = ujson.dumps(array_metadata(**overrides))
    refs.update({f"{prefix}{key}": value for key, value in chunks.items()})
    return {"version": 1, "refs": refs}


class TestZarrV3Refs:
    """Kerchunk references that hold Zarr format 3 metadata under ``zarr.json`` keys."""

    def test_manifestgroup(self):
        from virtualizarr.parsers.kerchunk.translator import (
            manifestgroup_from_kerchunk_refs,
        )

        group = manifestgroup_from_kerchunk_refs(gen_ds_refs_zarr_v3())

        assert group.metadata.attributes == {"title": "t"}
        assert list(group.arrays) == ["a"]
        marr = group.arrays["a"]
        assert marr.shape == (2, 3)
        assert marr.dtype == np.dtype("int64")
        assert marr.metadata.dimension_names == ("x", "y")
        assert marr.metadata.attributes == {"value": "1"}
        assert marr.manifest.dict() == {
            "0.0": {"path": "file:///test1.nc", "offset": 6144, "length": 48}
        }

    @pytest.mark.parametrize(
        ["chunk_key_encoding", "chunk_keys"],
        [
            (
                {"name": "default", "configuration": {"separator": "/"}},
                ["c/0/0", "c/1/0"],
            ),
            (
                {"name": "default", "configuration": {"separator": "."}},
                ["c.0.0", "c.1.0"],
            ),
            ({"name": "v2", "configuration": {"separator": "."}}, ["0.0", "1.0"]),
            ({"name": "v2", "configuration": {"separator": "/"}}, ["0/0", "1/0"]),
        ],
    )
    def test_chunk_key_encodings(self, chunk_key_encoding, chunk_keys):
        from virtualizarr.parsers.kerchunk.translator import (
            manifestgroup_from_kerchunk_refs,
        )

        refs = gen_ds_refs_zarr_v3(
            arrays={
                "a": {
                    "shape": [4, 3],
                    "chunk_key_encoding": chunk_key_encoding,
                }
            },
            chunks={
                f"a/{chunk_keys[0]}": ["/test1.nc", 100, 48],
                f"a/{chunk_keys[1]}": ["/test1.nc", 148, 48],
            },
        )

        marr = manifestgroup_from_kerchunk_refs(refs).arrays["a"]

        assert marr.manifest.dict() == {
            "0.0": {"path": "file:///test1.nc", "offset": 100, "length": 48},
            "1.0": {"path": "file:///test1.nc", "offset": 148, "length": 48},
        }

    def test_scalar_and_empty_arrays(self):
        from virtualizarr.parsers.kerchunk.translator import (
            manifestgroup_from_kerchunk_refs,
        )

        scalar = {
            "shape": [],
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": []}},
            "dimension_names": [],
        }
        refs = gen_ds_refs_zarr_v3(
            arrays={"s": scalar, "empty": {}},
            chunks={"s/c": ["/test1.nc", 6144, 8]},
        )

        group = manifestgroup_from_kerchunk_refs(refs)

        assert group.arrays["s"].shape == ()
        assert group.arrays["s"].manifest.shape_chunk_grid == ()
        assert list(group.arrays["s"].manifest.dict().values()) == [
            {"path": "file:///test1.nc", "offset": 6144, "length": 8}
        ]
        # an array with no chunk references has an empty manifest
        assert group.arrays["empty"].manifest.dict() == {}
        assert group.arrays["empty"].manifest.shape_chunk_grid == (1, 1)

    def test_group_and_skip_variables(self):
        from virtualizarr.parsers.kerchunk.translator import (
            manifestgroup_from_kerchunk_refs,
        )

        refs = gen_ds_refs_zarr_v3(
            arrays={"a": {}, "b": {}},
            chunks={
                "a/c/0/0": ["/test1.nc", 6144, 48],
                "b/c/0/0": ["/test1.nc", 6192, 48],
            },
            prefix="sub/",
        )
        refs["refs"]["zarr.json"] = '{"zarr_format":3,"node_type":"group"}'

        # the root group holds no arrays of its own
        assert list(manifestgroup_from_kerchunk_refs(refs).arrays) == []
        for group_name in ("sub", "/sub/"):
            group = manifestgroup_from_kerchunk_refs(refs, group=group_name)
            assert sorted(group.arrays) == ["a", "b"]
            assert group.metadata.attributes == {"title": "t"}
        skipped = manifestgroup_from_kerchunk_refs(
            refs, group="sub", skip_variables=["a"]
        )
        assert list(skipped.arrays) == ["b"]
        with pytest.raises(ValueError, match='Group "missing/" not found'):
            manifestgroup_from_kerchunk_refs(refs, group="missing")

    def test_metadata_as_dictionaries(self):
        # references built in memory may hold the metadata as dictionaries, not JSON text
        from virtualizarr.parsers.kerchunk.translator import (
            manifestgroup_from_kerchunk_refs,
        )

        refs = gen_ds_refs_zarr_v3()
        refs["refs"] = {
            key: ujson.loads(value) if key.endswith("zarr.json") else value
            for key, value in refs["refs"].items()
        }

        assert list(manifestgroup_from_kerchunk_refs(refs).arrays) == ["a"]

    def test_load_manifest(
        self, tmp_path, netcdf4_file, netcdf4_virtual_dataset, local_registry
    ):
        ref_filepath = tmp_path / "ref.json"
        netcdf4_virtual_dataset.vz.to_kerchunk(
            ref_filepath, format="json", zarr_format=3
        )

        manifest_store = KerchunkJSONParser()(
            url=f"file://{ref_filepath.as_posix()}", registry=local_registry
        )
        with (
            xr.open_dataset(
                netcdf4_file,
            ) as ds,
            xr.open_dataset(
                manifest_store,
                engine="zarr",
                consolidated=False,
                zarr_format=3,
            ).load() as manifest_ds,
        ):
            xrt.assert_identical(ds, manifest_ds)

    def test_virtual_dataset_roundtrip(self, tmp_path, netcdf4_file, local_registry):
        from virtualizarr.parsers import HDFParser

        ref_filepath = tmp_path / "ref.json"
        with open_virtual_dataset(
            url=netcdf4_file,
            registry=local_registry,
            parser=HDFParser(),
            loadable_variables=[],
        ) as vds:
            vds.vz.to_kerchunk(ref_filepath, format="json", zarr_format=3)
            with open_virtual_dataset(
                url=f"file://{ref_filepath.as_posix()}",
                registry=local_registry,
                parser=KerchunkJSONParser(),
                loadable_variables=[],
            ) as roundtripped:
                xrt.assert_identical(roundtripped, vds)


def test_load_manifest(tmp_path, netcdf4_file, netcdf4_virtual_dataset, local_registry):
    refs = netcdf4_virtual_dataset.vz.to_kerchunk(format="dict")
    ref_filepath = tmp_path / "ref.json"
    with open(ref_filepath.as_posix(), "w") as json_file:
        ujson.dump(refs, json_file)

    parser = KerchunkJSONParser()
    manifest_store = parser(
        url=f"file://{ref_filepath.as_posix()}", registry=local_registry
    )
    with (
        xr.open_dataset(
            netcdf4_file,
        ) as ds,
        xr.open_dataset(
            manifest_store,
            engine="zarr",
            consolidated=False,
            zarr_format=3,
        ).load() as manifest_ds,
    ):
        xrt.assert_identical(ds, manifest_ds)


def test_parse_dict_via_memorystore(array_v3_metadata):
    # generate some example kerchunk references
    refs = gen_ds_refs()

    memory_store = obstore.store.MemoryStore()
    memory_store.put("refs.json", ujson.dumps(refs).encode())

    registry = ObjectStoreRegistry({"memory://": memory_store})
    parser = KerchunkJSONParser()
    manifeststore = parser("memory:///refs.json", registry=registry)

    assert isinstance(manifeststore, ManifestStore)

    # assert metadata parsed correctly
    expected_metadata = array_v3_metadata(
        shape=(2, 3),
        chunks=(2, 3),
        data_type=np.dtype("int64"),
        dimension_names=["x", "y"],
        attributes={"value": "1"},
    )
    manifest = ChunkManifest(
        {
            "0.0": {"path": "/test1.nc", "offset": 6144, "length": 48},
        }
    )
    expected_marr = ManifestArray(
        metadata=expected_metadata,
        chunkmanifest=manifest,
    )
    # TODO this might be easier if `ManifestStore/Group` had __eq__ methods?
    actual_marr = manifeststore._group._members["a"]
    assert (actual_marr == expected_marr).all()


def test_from_kerchunk_refs_structured_dtype():
    """A FITS BinTableHDU (e.g. an SDSS spectrum) is emitted by kerchunk as a
    structured dtype: its fields arrive as JSON *lists* (``["flux", ">f4"]``) and
    its ``fill_value`` as base64-encoded raw bytes. Both need coercing before they
    reach ``np.dtype`` / zarr-v3, which previously raised ``TypeError``."""
    import base64

    from virtualizarr.parsers.kerchunk.translator import from_kerchunk_refs

    fields = [["flux", ">f4"], ["mask", ">i4"]]
    itemsize = np.dtype([tuple(f) for f in fields]).itemsize
    zarray = {
        "dtype": fields,
        "fill_value": base64.b64encode(b"\x00" * itemsize).decode(),
        "zarr_format": 2,
        "filters": None,
        "compressor": None,
        "chunks": [10],
        "shape": [10],
        "dimension_names": ["x"],
    }

    metadata = from_kerchunk_refs(zarray, {"value": "1"})

    assert metadata.data_type.to_native_dtype().names == ("flux", "mask")
    # the base64 fill decodes to the structured zero, not the raw string
    assert metadata.fill_value == np.zeros((), metadata.data_type.to_native_dtype())[()]

    # TODO assert that manifeststore.to_kerchunk_refs() roundtrips, once we have that method
