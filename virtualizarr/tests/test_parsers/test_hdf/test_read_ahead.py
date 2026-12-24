import struct

import h5py
import numpy as np
import pytest
from obspec_utils.readers import (
    BlockStoreReader,
    BufferedStoreReader,
    EagerStoreReader,
)
from obspec_utils.registry import ObjectStoreRegistry
from obstore.store import LocalStore

from virtualizarr.parsers import HDFParser
from virtualizarr.parsers.hdf._read_ahead import (
    ChunkIndexReadAhead,
    parse_chunk_index_node,
)
from virtualizarr.tests import requires_hdf5plugin, requires_imagecodecs


class CountingStore:
    """A store that counts the calls made to it, and the ranges asked for in each."""

    def __init__(self):
        self._store = LocalStore()
        self.get_ranges_calls: list[int] = []
        self.head_calls = 0

    def get(self, *args, **kwargs):
        return self._store.get(*args, **kwargs)

    def head(self, *args, **kwargs):
        self.head_calls += 1
        return self._store.head(*args, **kwargs)

    def get_ranges(self, path, *, starts, lengths, **kwargs):
        self.get_ranges_calls.append(len(starts))
        return self._store.get_ranges(path, starts=starts, lengths=lengths, **kwargs)


def _write_in_pieces(filepath, *, userblock_size=0):
    """A file whose datasets were written a chunk at a time, so their chunk indexes are spread through it."""
    with h5py.File(filepath, "w", userblock_size=userblock_size) as f:
        one = f.create_dataset(
            "one", shape=(0,), maxshape=(None,), chunks=(4,), dtype="i4"
        )
        two = f.create_dataset(
            "two", shape=(0, 6), maxshape=(None, 6), chunks=(2, 3), dtype="f8"
        )
        for i in range(600):
            one.resize((4 * (i + 1),))
            one[-4:] = i
            two.resize((2 * (i + 1), 6))
            two[-2:] = i
        f.create_dataset("small", data=np.arange(10), chunks=(5,))
        f["contiguous"] = np.arange(5.0)


def _manifests(store):
    return {
        name: (
            array.manifest._paths.tolist(),
            array.manifest._offsets.tolist(),
            array.manifest._lengths.tolist(),
        )
        for name, array in store._group.arrays.items()
    }


@pytest.fixture(params=[0, 512], ids=["no-userblock", "userblock"])
def written_in_pieces(tmp_path, request):
    filepath = tmp_path / "pieces.h5"
    _write_in_pieces(str(filepath), userblock_size=request.param)
    return tmp_path, filepath


@requires_hdf5plugin
@requires_imagecodecs
class TestReadAhead:
    def test_same_result_as_without(self, written_in_pieces):
        _, filepath = written_in_pieces
        url = f"file://{filepath}"
        results = []
        for read_ahead in (True, False):
            registry = ObjectStoreRegistry({"file://": LocalStore()})
            store = HDFParser(read_ahead=read_ahead)(url=url, registry=registry)
            results.append(_manifests(store))
        assert results[0] == results[1]
        assert len(results[0]["one"][1]) == 600

    def test_nodes_are_read_ahead(self, written_in_pieces):
        _, filepath = written_in_pieces
        store = CountingStore()
        path = str(filepath).lstrip("/")
        reader = ChunkIndexReadAhead(
            BlockStoreReader(store, path, block_size=4096), store, path
        )
        with h5py.File(reader, "r") as f:
            for name, n_chunks in (("one", 600), ("two", 1200)):
                info = []
                f[name].id.chunk_iter(info.append)
                assert len(info) == n_chunks
        # The nodes under each root came in calls that each fetched many of them
        assert reader._nodes
        assert max(store.get_ranges_calls) > 1

    def test_reads_of_nodes_come_from_memory(self, written_in_pieces):
        _, filepath = written_in_pieces
        store = CountingStore()
        path = str(filepath).lstrip("/")
        reader = ChunkIndexReadAhead(
            BlockStoreReader(store, path, block_size=4096), store, path
        )
        with h5py.File(reader, "r") as f:
            f["one"].id.chunk_iter(lambda info: None)
            calls = len(store.get_ranges_calls)
            f["one"].id.get_chunk_info(599)
            f["one"].id.chunk_iter(lambda info: None)
        assert len(store.get_ranges_calls) == calls

    def test_off_by_default(self, written_in_pieces):
        _, filepath = written_in_pieces
        url = f"file://{filepath}"
        counting = CountingStore()
        registry = ObjectStoreRegistry({"file://": counting})
        store = HDFParser()(url=url, registry=registry)
        assert len(store._group.arrays["one"].manifest._offsets) == 600
        # BlockStoreReader asks for one block at a time here; nothing is read ahead
        assert set(counting.get_ranges_calls) == {1}

    def test_no_extra_requests_for_small_file(self, tmp_path):
        filepath = tmp_path / "small.h5"
        with h5py.File(filepath, "w") as f:
            f.create_dataset("small", data=np.arange(10), chunks=(5,))
        counting = CountingStore()
        registry = ObjectStoreRegistry({"file://": counting})
        HDFParser(read_ahead=True)(url=f"file://{filepath}", registry=registry)
        assert counting.head_calls == 1
        assert counting.get_ranges_calls == [1]

    def test_not_used_when_file_is_in_memory(self, written_in_pieces):
        _, filepath = written_in_pieces
        counting = CountingStore()
        registry = ObjectStoreRegistry({"file://": counting})
        parser = HDFParser(reader_factory=EagerStoreReader, read_ahead=True)
        parser(url=f"file://{filepath}", registry=registry)
        assert counting.get_ranges_calls == []

    def test_failed_request_falls_back_to_normal_reads(self, written_in_pieces):
        _, filepath = written_in_pieces

        class FailsOnManyRanges(CountingStore):
            """BlockStoreReader asks for one block at a time here, so only reading ahead fails."""

            def get_ranges(self, path, *, starts, lengths, **kwargs):
                if len(starts) > 1:
                    self.get_ranges_calls.append(len(starts))
                    raise OSError("simulated failure")
                return super().get_ranges(
                    path, starts=starts, lengths=lengths, **kwargs
                )

        url = f"file://{filepath}"
        failing = FailsOnManyRanges()
        results = []
        for store, read_ahead in ((failing, True), (LocalStore(), False)):
            registry = ObjectStoreRegistry({"file://": store})
            parsed = HDFParser(read_ahead=read_ahead)(url=url, registry=registry)
            results.append(_manifests(parsed))
        assert results[0] == results[1]
        # It isn't tried again for the other datasets
        assert sum(n > 1 for n in failing.get_ranges_calls) == 1

    def test_without_get_ranges(self, written_in_pieces):
        _, filepath = written_in_pieces

        class NoGetRanges:
            def get(self, *args, **kwargs):
                return LocalStore().get(*args, **kwargs)

            def get_range(self, *args, **kwargs):
                return LocalStore().get_range(*args, **kwargs)

            def head(self, *args, **kwargs):
                return LocalStore().head(*args, **kwargs)

        url = f"file://{filepath}"
        registry = ObjectStoreRegistry({"file://": NoGetRanges()})
        parser = HDFParser(reader_factory=BufferedStoreReader, read_ahead=True)
        store = parser(url=url, registry=registry)
        assert len(store._group.arrays["one"].manifest._offsets) == 600


def test_parse_chunk_index_node(tmp_path):
    filepath = tmp_path / "pieces.h5"
    _write_in_pieces(str(filepath))
    data = filepath.read_bytes()
    nodes = []
    start = data.find(b"TREE")
    while start >= 0:
        nodes.append(start)
        start = data.find(b"TREE", start + 1)
    parsed = [parse_chunk_index_node(data[n : n + 4096], len(data)) for n in nodes]
    roots = [p for p in parsed if p is not None and p[0] > 0]
    assert roots
    for level, children in roots:
        assert all(data[c : c + 4] == b"TREE" for c in children)


def test_parse_ignores_other_nodes():
    assert parse_chunk_index_node(b"TREE" + bytes([0, 0]) + bytes(100), 1000) is None
    assert parse_chunk_index_node(b"SNOD" + bytes(100), 1000) is None
    assert parse_chunk_index_node(b"TREE", 1000) is None


def _index_node(level: int, children: list[int], node_size: int) -> bytes:
    """A node of the chunk index of a 1D dataset."""
    header = b"TREE" + struct.pack("<BBH", 1, level, len(children)) + b"\xff" * 16
    # chunk size, filter mask, chunk offset, element offset, child address
    body = b"".join(
        struct.pack("<IIQQQ", 16, 0, 4 * i, 0, child)
        for i, child in enumerate(children)
    )
    last_key = struct.pack("<IIQQ", 16, 0, 4 * len(children), 0)
    return (header + body + last_key).ljust(node_size, b"\0")


def test_repeated_children_are_fetched_once(tmp_path):
    """Every entry of each node points at the same node, one level down."""
    node_size, entries, root_level = 512, 8, 4
    superblock = b"\x89HDF\r\n\x1a\n".ljust(node_size, b"\0")
    nodes = [
        _index_node(root_level - i, [(i + 2) * node_size] * entries, node_size)
        for i in range(root_level + 1)
    ]
    filepath = tmp_path / "repeated.bin"
    filepath.write_bytes(superblock + b"".join(nodes) + bytes(node_size))

    store = CountingStore()
    path = str(filepath).lstrip("/")
    reader = ChunkIndexReadAhead(BlockStoreReader(store, path), store, path)
    reader.read(8)
    reader.seek(node_size)
    reader.read(node_size)
    # One block for the reader itself, then one node for each level below the root
    assert store.get_ranges_calls == [1] + [1] * root_level


def test_limit_for_all_indexes_together(tmp_path):
    """Each index fits in the file, but not all of them, because their nodes overlap."""
    node_size, roots = 512, 8
    superblock = b"\x89HDF\r\n\x1a\n".ljust(node_size, b"\0")
    first_child = (roots + 1) * node_size
    nodes = [
        _index_node(1, [first_child + 16 * i, first_child + 16 * i + 8], node_size)
        for i in range(roots)
    ]
    filepath = tmp_path / "overlapping.bin"
    filepath.write_bytes(superblock + b"".join(nodes) + bytes(2 * node_size))

    path = str(filepath).lstrip("/")
    reader = ChunkIndexReadAhead(
        BlockStoreReader(LocalStore(), path), LocalStore(), path
    )
    reader.read(8)
    for i in range(roots):
        reader.seek((i + 1) * node_size)
        reader.read(node_size)
    fetched_bytes = sum(len(node) for node in reader._nodes.values())
    assert 0 < fetched_bytes <= filepath.stat().st_size
