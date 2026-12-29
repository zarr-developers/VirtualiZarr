from __future__ import annotations

import json
import pickle
import warnings
from typing import TYPE_CHECKING

import numpy as np
import obstore as obs
import pytest
import zarr
from obspec_utils.registry import ObjectStoreRegistry
from obstore.store import MemoryStore
from zarr.abc.store import (
    OffsetByteRequest,
    RangeByteRequest,
    SuffixByteRequest,
)
from zarr.core.buffer import default_buffer_prototype
from zarr.core.sync import _collect_aiterator
from zarr.errors import ArrayNotFoundError, GroupNotFoundError

from virtualizarr.manifests import (
    ChunkManifest,
    ManifestArray,
    ManifestGroup,
    ManifestStore,
)
from virtualizarr.manifests.store import _transform_byte_range, parse_manifest_index
from virtualizarr.manifests.utils import CHUNK_KEY_SEPARATORS, create_v3_array_metadata
from virtualizarr.tests import (
    requires_hdf5plugin,
    requires_imagecodecs,
    requires_minio,
    requires_obstore,
)

if TYPE_CHECKING:
    from obstore.store import ObjectStore


@pytest.mark.parametrize(
    "val,expected",
    [
        (("c/1/23/45", "/"), (1, 23, 45)),
        (("foo/bar/c/1/23/45", "/"), (1, 23, 45)),
        (("c/bar/c/1/23/45", "/"), (1, 23, 45)),
        (("c/c/c/1/23/45", "/"), (1, 23, 45)),
        (("foo/bar/c.1.23.45", "."), (1, 23, 45)),
        (("/foo/bar/c.1.23.45", "."), (1, 23, 45)),
        (("c/bar/c.1.23.45", "."), (1, 23, 45)),
        (("c/c/c.1.23.45", "."), (1, 23, 45)),
        (("c1.2/bar/c.1.23.45", "."), (1, 23, 45)),
        (("c1.2/abc/c.1.23.45", "."), (1, 23, 45)),
        (("c1.2/abc/c", "."), ()),
        (("c1.2/abc/c.0", "."), (0,)),
        (("c1.2/abc/c/0", "/"), (0,)),
    ],
)
def test_parse_manifest_index(
    val,
    expected,
):
    key, chunk_key_encoding = val
    assert (
        parse_manifest_index(key, chunk_key_encoding, expand_pattern=True) == expected
    )


@pytest.mark.parametrize(
    "val",
    [
        (("zarr.json", ".")),
        (("foo/bar/zarr.json", ".")),
    ],
)
def test_parse_manifest_index_raises(val):
    key, separator = val
    with pytest.raises(
        ValueError,
        match=rf"Key {key!r} with separator {separator!r} did not match the expected pattern for nodes in the Zarr hierarchy.",
    ):
        parse_manifest_index(key, separator)


def test_parse_manifest_index_raises_invalid_separator():
    import re

    invalid_separator = ":"
    msg = re.escape(
        f"chunk key separator must be one of {CHUNK_KEY_SEPARATORS}: {invalid_separator}"
    )

    with pytest.raises(ValueError, match=msg):
        parse_manifest_index(
            "foo",
            invalid_separator,  # pyright: ignore[reportArgumentType]
        )


def _generate_manifest_store(
    store: ObjectStore, *, prefix: str, filepath: str
) -> ManifestStore:
    """
    Generate a ManifestStore for testing.

    This puts a sequence of 16 bytes in a file, which can simulate storing
    4 contiguous uncompressed 4-byte chunks (or 8 2-byte chunks, etc). This
    provides an easily understandable structure for testing ManifestStore's
    ability to redirect Zarr chunk key requests and extract subsets of the file.

    Parameters
    ----------
    store
        ObjectStore instance for holding the file
    prefix
        Prefix to use to identify the ObjectStore in the ManifestStore
    filepath
        Filepath for storing temporary testing file

    Returns
    -------
    ManifestStore
    """
    import obstore as obs

    obs.put(
        store,
        filepath,
        b"\x01\x02\x03\x04\x05\x06\x07\x08\x09\x10\x11\x12\x13\x14\x15\x16",
    )
    chunk_dict = {
        "0.0": {"path": f"{prefix}/{filepath}", "offset": 0, "length": 4},
        "0.1": {"path": f"{prefix}/{filepath}", "offset": 4, "length": 4},
        "1.0": {"path": f"{prefix}/{filepath}", "offset": 8, "length": 4},
        "1.1": {"path": f"{prefix}/{filepath}", "offset": 12, "length": 4},
    }
    manifest = ChunkManifest(entries=chunk_dict)
    codecs = [{"configuration": {"endian": "little"}, "name": "bytes"}]
    array_metadata = create_v3_array_metadata(
        shape=(4, 4),
        chunk_shape=(2, 2),
        data_type=np.dtype("int32"),
        codecs=codecs,
        chunk_key_encoding={"name": "default", "separator": "."},
        fill_value=0,
    )
    manifest_array = ManifestArray(metadata=array_metadata, chunkmanifest=manifest)
    scalar_chunk_manifest = ChunkManifest.from_arrays(
        paths=np.array(f"{prefix}/{filepath}", dtype=np.dtypes.StringDType),  # type: ignore
        offsets=np.array(0, dtype=np.uint64),
        lengths=np.array(1, dtype=np.uint64),
    )
    scalar_array_metadata = create_v3_array_metadata(
        shape=(),
        chunk_shape=(),
        data_type=np.dtype("int32"),
        codecs=codecs,
        chunk_key_encoding={"name": "default", "separator": "."},
        fill_value=0,
    )
    scalar_manifest_array = ManifestArray(
        metadata=scalar_array_metadata, chunkmanifest=scalar_chunk_manifest
    )
    manifest_group = ManifestGroup(
        arrays={
            "foo": manifest_array,
            "bar": manifest_array,
            "scalar": scalar_manifest_array,
        },
        groups={"subgroup": ManifestGroup(arrays={"foo": manifest_array})},
        attributes={"Zarr": "Hooray!"},
    )
    registry = ObjectStoreRegistry({prefix: store})
    return ManifestStore(registry=registry, group=manifest_group)


@pytest.fixture()
def local_store(tmpdir):
    import obstore as obs

    store = obs.store.LocalStore()
    filepath = f"{tmpdir}/data.tmp"
    prefix = "file://"
    return _generate_manifest_store(
        store=store,
        prefix=prefix,
        filepath=filepath,
    )


@pytest.fixture()
def s3_store(minio_bucket):
    import obstore as obs

    store = obs.store.S3Store(
        minio_bucket["bucket"],
        aws_endpoint=minio_bucket["endpoint"],
        access_key_id=minio_bucket["username"],
        secret_access_key=minio_bucket["password"],
        virtual_hosted_style_request=False,
        client_options={"allow_http": True},
    )
    filepath = "data.tmp"
    prefix = f"s3://{minio_bucket['bucket']}"
    return _generate_manifest_store(
        store=store,
        prefix=prefix,
        filepath=filepath,
    )


@pytest.fixture()
def local_store_with_inlined(tmpdir):
    """ManifestStore with one array holding three virtual chunks + one inlined chunk at 0.0."""
    store = obs.store.LocalStore()
    filepath = f"{tmpdir}/data.tmp"
    prefix = "file://"
    obs.put(
        store,
        filepath,
        b"\x01\x02\x03\x04\x05\x06\x07\x08\x09\x10\x11\x12",
    )
    chunk_dict = {
        "0.0": {"path": "", "offset": 0, "length": 4, "data": b"\xaa\xbb\xcc\xdd"},
        "0.1": {"path": f"{prefix}/{filepath}", "offset": 0, "length": 4},
        "1.0": {"path": f"{prefix}/{filepath}", "offset": 4, "length": 4},
        "1.1": {"path": f"{prefix}/{filepath}", "offset": 8, "length": 4},
    }
    manifest = ChunkManifest(entries=chunk_dict)
    codecs = [{"configuration": {"endian": "little"}, "name": "bytes"}]
    metadata = create_v3_array_metadata(
        shape=(4, 4),
        chunk_shape=(2, 2),
        data_type=np.dtype("int32"),
        codecs=codecs,
        chunk_key_encoding={"name": "default", "separator": "."},
        fill_value=0,
    )
    marr = ManifestArray(metadata=metadata, chunkmanifest=manifest)
    group = ManifestGroup(arrays={"foo": marr})
    registry = ObjectStoreRegistry({prefix: store})
    return ManifestStore(registry=registry, group=group)


@pytest.fixture()
def empty_memory_store():
    import obstore as obs

    store = obs.store.MemoryStore()
    chunk_dict = {
        "0.0": {"path": "", "offset": 0, "length": 4},
    }
    manifest = ChunkManifest(entries=chunk_dict)
    codecs = [{"configuration": {"endian": "little"}, "name": "bytes"}]
    array_metadata = create_v3_array_metadata(
        shape=(1, 1),
        chunk_shape=(1, 1),
        data_type=np.dtype("int32"),
        codecs=codecs,
        chunk_key_encoding={"name": "default", "separator": "."},
        fill_value=0,
    )
    manifest_array = ManifestArray(metadata=array_metadata, chunkmanifest=manifest)
    sub_group = ManifestGroup(arrays={"foo": manifest_array})
    manifest_group = ManifestGroup(
        arrays={"foo": manifest_array}, groups={"subgroup": sub_group}
    )
    registry = ObjectStoreRegistry({"memory://": store})
    return ManifestStore(registry=registry, group=manifest_group)


@pytest.mark.parametrize(
    "byte_range, expected_start, expected_end",
    [
        (RangeByteRequest(np.int64(4), np.int64(8)), 4, 8),  # type: ignore[arg-type]
        (OffsetByteRequest(np.int64(4)), 4, 100),  # type: ignore[arg-type]
        (SuffixByteRequest(np.int64(4)), 96, 100),  # type: ignore[arg-type]
    ],
)
def test_transform_byte_range_with_numpy_integers(
    byte_range, expected_start, expected_end
):
    """Manifests store offsets as uint64, and zarr can request ranges with int64."""
    # the first integer that a float64 cannot represent
    chunk_start = 2**53 + 1

    result = _transform_byte_range(
        byte_range,
        chunk_start=np.uint64(chunk_start),
        chunk_end_exclusive=np.uint64(chunk_start + 100),
    )

    assert result.start == chunk_start + expected_start
    assert result.end == chunk_start + expected_end
    assert not isinstance(result.start, float)
    assert not isinstance(result.end, float)


@pytest.mark.parametrize(
    "byte_range, expected_start, expected_end",
    [
        (RangeByteRequest(start=90, end=150), 1090, 1100),
        (RangeByteRequest(start=0, end=1000), 1000, 1100),
        (RangeByteRequest(start=100, end=150), 1100, 1100),
        (OffsetByteRequest(offset=90), 1090, 1100),
        (OffsetByteRequest(offset=100), 1100, 1100),
        (SuffixByteRequest(suffix=150), 1000, 1100),
    ],
)
def test_transform_byte_range_clamps_to_chunk(
    byte_range, expected_start, expected_end
):
    result = _transform_byte_range(
        byte_range, chunk_start=1000, chunk_end_exclusive=1100
    )
    assert result == RangeByteRequest(
        start=expected_start, end=expected_end
    )


@pytest.mark.parametrize(
    "byte_range",
    [
        RangeByteRequest(start=101, end=150),
        RangeByteRequest(start=150, end=200),
        OffsetByteRequest(offset=101),
    ],
)
def test_transform_byte_range_raises_past_chunk(byte_range):
    with pytest.raises(ValueError, match="Chunk is 100 bytes long"):
        _transform_byte_range(
            byte_range, chunk_start=1000, chunk_end_exclusive=1100
        )


@requires_obstore
class TestManifestStore:
    def test_manifest_store_properties(self, local_store):
        assert local_store.read_only
        assert local_store.supports_listing
        assert not local_store.supports_deletes
        assert not local_store.supports_writes
        assert not local_store.supports_partial_writes
        assert not local_store.supports_consolidated_metadata

    def test_nbytes(self, manifest_array):
        marr = manifest_array()
        group = ManifestGroup(arrays={"foo": marr})
        store = ManifestStore(group)
        assert store.nbytes_virtual == group.nbytes_virtual == marr.nbytes_virtual

    def test_nbytes_matches_fully_virtual_dataset(self, manifest_array):
        # a fully-virtual store matches the dataset's virtual-only vz.nbytes
        marr = manifest_array(dimension_names=["x", "y"])
        store = ManifestStore(ManifestGroup(arrays={"foo": marr}))
        assert store.nbytes_virtual == store.to_virtual_dataset().vz.nbytes

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "manifest_store",
        ["empty_memory_store"],
    )
    async def test_get_empty_chunk(self, manifest_store, request):
        store = request.getfixturevalue(manifest_store)
        observed = await store.get("foo/c.0.0", prototype=default_buffer_prototype())
        assert observed is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "manifest_store",
        ["empty_memory_store"],
    )
    async def test_get_group_key_fails(self, manifest_store, request):
        store = request.getfixturevalue(manifest_store)
        with pytest.raises(ValueError, match=r"Key requested is a group"):
            await store.get("subgroup", prototype=default_buffer_prototype())

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "key",
        [
            "missing",
            "missing/zarr.json",
            "subgroup/missing/zarr.json",
            "foo/missing/zarr.json",
            "missing/c.0.0",
        ],
    )
    async def test_get_missing_key(self, empty_memory_store, key):
        observed = await empty_memory_store.get(
            key, prototype=default_buffer_prototype()
        )
        assert observed is None

    @pytest.mark.asyncio
    async def test_get_chunk_below_array(self, local_store):
        prototype = default_buffer_prototype()
        assert await local_store.get("foo/c.0.0", prototype=prototype) is not None
        assert await local_store.get("foo/missing/c.0.0", prototype=prototype) is None

    def test_open_missing_node(self, empty_memory_store):
        with pytest.raises(GroupNotFoundError):
            zarr.open_group(empty_memory_store, path="missing", mode="r")
        with pytest.raises(ArrayNotFoundError):
            zarr.open_array(empty_memory_store, path="foo/missing", mode="r")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "manifest_store",
        ["local_store", pytest.param("s3_store", marks=requires_minio)],
    )
    async def test_get_data(self, manifest_store, request):
        store = request.getfixturevalue(manifest_store)
        observed = await store.get("foo/c.0.0", prototype=default_buffer_prototype())
        assert observed.to_bytes() == b"\x01\x02\x03\x04"
        observed = await store.get("foo/c.1.0", prototype=default_buffer_prototype())
        assert observed.to_bytes() == b"\x09\x10\x11\x12"
        observed = await store.get(
            "foo/c.0.0",
            prototype=default_buffer_prototype(),
            byte_range=RangeByteRequest(start=1, end=2),
        )
        assert observed.to_bytes() == b"\x02"
        observed = await store.get(
            "foo/c.0.0",
            prototype=default_buffer_prototype(),
            byte_range=OffsetByteRequest(offset=1),
        )
        assert observed.to_bytes() == b"\x02\x03\x04"
        observed = await store.get(
            "foo/c.0.0",
            prototype=default_buffer_prototype(),
            byte_range=SuffixByteRequest(suffix=2),
        )
        assert observed.to_bytes() == b"\x03\x04"
        observed = await store.get(
            "scalar/c",
            prototype=default_buffer_prototype(),
        )
        assert observed.to_bytes() == b"\x01"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "manifest_store",
        ["local_store", pytest.param("s3_store", marks=requires_minio)],
    )
    @pytest.mark.parametrize(
        "subgroup",
        ["", "subgroup/"],
    )
    async def test_get_metadata(self, manifest_store, request, subgroup):
        store = request.getfixturevalue(manifest_store)
        observed = await store.get(
            f"{subgroup}foo/zarr.json", prototype=default_buffer_prototype()
        )
        metadata = json.loads(observed.to_bytes())
        assert metadata["chunk_grid"]["configuration"]["chunk_shape"] == [2, 2]
        assert metadata["node_type"] == "array"
        assert metadata["zarr_format"] == 3

        observed = await store.get("zarr.json", prototype=default_buffer_prototype())
        metadata = json.loads(observed.to_bytes())
        assert metadata["node_type"] == "group"
        assert metadata["zarr_format"] == 3
        assert metadata["attributes"]["Zarr"] == "Hooray!"

    @pytest.mark.asyncio
    async def test_pickling(self, local_store):
        new_store = pickle.loads(pickle.dumps(local_store))
        assert isinstance(new_store, ManifestStore)
        # Check new store works
        observed = await local_store.get(
            "foo/c.0.0", prototype=default_buffer_prototype()
        )
        assert observed.to_bytes() == b"\x01\x02\x03\x04"
        # Check old store works
        observed = await new_store.get(
            "foo/c.0.0", prototype=default_buffer_prototype()
        )
        assert observed.to_bytes() == b"\x01\x02\x03\x04"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "manifest_store",
        ["local_store", pytest.param("s3_store", marks=requires_minio)],
    )
    async def test_list_dir(self, manifest_store, request) -> None:
        store = request.getfixturevalue(manifest_store)
        observed = await _collect_aiterator(store.list_dir(""))
        assert observed == ("zarr.json", "foo", "bar", "scalar", "subgroup")
        observed = await _collect_aiterator(store.list_dir("scalar"))
        assert observed == ("zarr.json", "c")
        observed = await _collect_aiterator(store.list_dir("scalar/d"))
        assert observed == ()
        observed = await _collect_aiterator(store.list_dir("foo/"))
        assert observed == ("zarr.json", "c.0.0", "c.0.1", "c.1.0", "c.1.1")
        observed = await _collect_aiterator(store.list_dir("subgroup/foo/"))
        assert observed == ("zarr.json", "c.0.0", "c.0.1", "c.1.0", "c.1.1")

    @pytest.mark.asyncio
    async def test_get_inlined_chunk(self, local_store_with_inlined):
        observed = await local_store_with_inlined.get(
            "foo/c.0.0", prototype=default_buffer_prototype()
        )
        assert observed.to_bytes() == b"\xaa\xbb\xcc\xdd"

    @pytest.mark.asyncio
    async def test_get_inlined_chunk_byte_ranges(self, local_store_with_inlined):
        observed = await local_store_with_inlined.get(
            "foo/c.0.0",
            prototype=default_buffer_prototype(),
            byte_range=RangeByteRequest(start=1, end=3),
        )
        assert observed.to_bytes() == b"\xbb\xcc"
        observed = await local_store_with_inlined.get(
            "foo/c.0.0",
            prototype=default_buffer_prototype(),
            byte_range=OffsetByteRequest(offset=1),
        )
        assert observed.to_bytes() == b"\xbb\xcc\xdd"
        observed = await local_store_with_inlined.get(
            "foo/c.0.0",
            prototype=default_buffer_prototype(),
            byte_range=SuffixByteRequest(suffix=2),
        )
        assert observed.to_bytes() == b"\xcc\xdd"

    @pytest.mark.asyncio
    async def test_get_mixed_inlined_and_virtual(self, local_store_with_inlined):
        inlined = await local_store_with_inlined.get(
            "foo/c.0.0", prototype=default_buffer_prototype()
        )
        assert inlined.to_bytes() == b"\xaa\xbb\xcc\xdd"
        virtual = await local_store_with_inlined.get(
            "foo/c.0.1", prototype=default_buffer_prototype()
        )
        assert virtual.to_bytes() == b"\x01\x02\x03\x04"

    @pytest.mark.asyncio
    async def test_list_dir_includes_inlined_chunks(self, local_store_with_inlined):
        observed = await _collect_aiterator(local_store_with_inlined.list_dir("foo/"))
        assert observed == ("zarr.json", "c.0.0", "c.0.1", "c.1.0", "c.1.1")

    @pytest.mark.asyncio
    async def test_store_raises(self, local_store) -> None:
        with pytest.raises(NotImplementedError):
            await local_store.set("foo/zarr.json", 1)
        with pytest.raises(NotImplementedError):
            await local_store.set_if_not_exists("foo/zarr.json", 1)
        with pytest.raises(NotImplementedError):
            await local_store.delete("foo")


@requires_obstore
@requires_hdf5plugin
@requires_imagecodecs
class TestToVirtualXarray:
    @pytest.mark.parametrize(
        "loadable_variables, expected_loadable_variables",
        [
            ([], []),
            (["t"], ["t"]),
            (["T", "t"], ["T", "t"]),
            (["T", "elevation"], ["T", "elevation"]),
            (None, ["t"]),
        ],
    )
    def test_single_group_to_dataset(
        self,
        manifest_array,
        loadable_variables,
        expected_loadable_variables,
    ):
        marr1 = manifest_array(
            shape=(3, 2, 5),
            chunks=(1, 2, 1),
            dimension_names=["x", "y", "t"],
            codecs=None,
        )
        marr2 = manifest_array(
            shape=(3, 2), chunks=(1, 2), dimension_names=["x", "y"], codecs=None
        )
        marr3 = manifest_array(
            shape=(5,), chunks=(5,), dimension_names=["t"], codecs=None
        )

        store = MemoryStore()
        for marr in [marr1, marr2, marr3]:
            unique_paths = list({v["path"] for v in marr.manifest.values()})
            for path in unique_paths:
                obs.put(
                    store,
                    path.split("/")[-1],
                    np.ones(marr.metadata.chunks, dtype=marr.dtype).tobytes(),
                )
        registry = ObjectStoreRegistry({"file://": store})

        manifest_group = ManifestGroup(
            arrays={
                "T": marr1,  # data variable
                "elevation": marr2,  # 2D coordinate
                "t": marr3,  # 1D dimension coordinate
            },
            attributes={"coordinates": "elevation t", "ham": "eggs"},
        )

        manifest_store = ManifestStore(manifest_group, registry=registry)

        vds = manifest_store.to_virtual_dataset(loadable_variables=loadable_variables)
        assert set(vds.variables) == set(["T", "elevation", "t"])
        assert vds.attrs == {"ham": "eggs"}
        assert set(vds.dims) == set(["x", "y", "t"])
        assert set(vds.coords) == set(["elevation", "t"])

        var_name = "T"
        var = vds.variables[var_name]
        assert set(var.dims) == set(["x", "y", "t"])
        if var_name in expected_loadable_variables:
            assert isinstance(var.data, np.ndarray)
        else:
            assert isinstance(var.data, ManifestArray)
            # check dims info is not duplicated in two places
            assert var.data.metadata.dimension_names is None
            assert var.attrs == {}

    def test_loadable_variables_stay_lazy(self, manifest_array, monkeypatch):
        # building the dataset must not read chunks of lazily-indexed loadable variables
        marr = manifest_array(
            shape=(5,), chunks=(1,), dimension_names=["x"], codecs=None
        )
        store = MemoryStore()
        for path in {v["path"] for v in marr.manifest.values()}:
            obs.put(
                store,
                path.split("/")[-1],
                np.ones(marr.metadata.chunks, dtype=marr.dtype).tobytes(),
            )
        registry = ObjectStoreRegistry({"file://": store})
        manifest_store = ManifestStore(
            ManifestGroup(arrays={"data": marr}, attributes={}), registry=registry
        )

        chunk_reads = []
        original_get = ManifestStore.get

        async def counting_get(self, key, *args, **kwargs):
            if key.startswith("data/c"):
                chunk_reads.append(key)
            return await original_get(self, key, *args, **kwargs)

        monkeypatch.setattr(ManifestStore, "get", counting_get)

        vds = manifest_store.to_virtual_dataset(loadable_variables=["data"])
        vds.vz.nbytes
        vds.vz.nrefs()
        assert chunk_reads == []

        vds["data"][:1].values
        assert len(chunk_reads) == 1

    @pytest.mark.parametrize("method", ["to_virtual_dataset", "to_virtual_datatree"])
    def test_empty_loadable_variables_reads_no_chunks(self, manifest_array, method):
        # no store is registered, so trying to read any chunk would raise
        marr = manifest_array(
            shape=(5,), chunks=(5,), dimension_names=["x"], codecs=None
        )
        manifest_store = ManifestStore(
            ManifestGroup(arrays={"x": marr}, attributes={}),
            registry=ObjectStoreRegistry(),
        )

        virtual = getattr(manifest_store, method)(loadable_variables=[])

        assert isinstance(virtual["x"].variable.data, ManifestArray)

    def _store_with_oversized_chunk(self, manifest_array, store):
        # a (non-coordinate) variable whose chunk is larger than its shape, e.g.
        # as produced for a variable along an unlimited dimension - see issue #803
        oversized = manifest_array(
            shape=(5,), chunks=(512,), dimension_names=["x"], codecs=None
        )
        # populate the backing store so the variable can actually be loaded
        for path in {v["path"] for v in oversized.manifest.values()}:
            obs.put(
                store,
                path.split("/")[-1],
                np.ones(oversized.metadata.chunks, dtype=oversized.dtype).tobytes(),
            )
        registry = ObjectStoreRegistry({"file://": store})
        manifest_group = ManifestGroup(arrays={"data": oversized}, attributes={})
        return ManifestStore(manifest_group, registry=registry)

    def test_warns_about_oversized_virtual_chunks(self, manifest_array):
        manifest_store = self._store_with_oversized_chunk(manifest_array, MemoryStore())

        with pytest.warns(UserWarning, match="loadable_variables") as record:
            manifest_store.to_virtual_dataset(loadable_variables=[])
        # the warning must name the offending variable
        assert any("data" in str(w.message) for w in record)

    def test_no_warning_when_oversized_chunk_is_loaded(self, manifest_array):
        manifest_store = self._store_with_oversized_chunk(manifest_array, MemoryStore())

        # loading the variable resolves the issue, so no warning is emitted
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            manifest_store.to_virtual_dataset(loadable_variables=["data"])
        assert not [w for w in record if "loadable_variables" in str(w.message)]

    def test_no_warning_for_regular_chunks(self, manifest_array):
        registry = ObjectStoreRegistry({"file://": MemoryStore()})
        regular = manifest_array(
            shape=(5,), chunks=(5,), dimension_names=["x"], codecs=None
        )
        manifest_group = ManifestGroup(arrays={"data": regular}, attributes={})
        manifest_store = ManifestStore(manifest_group, registry=registry)

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            manifest_store.to_virtual_dataset(loadable_variables=[])
        assert not [w for w in record if "loadable_variables" in str(w.message)]
