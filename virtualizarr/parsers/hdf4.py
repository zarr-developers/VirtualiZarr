"""Parser for the HDF4 format.

An HDF4 file is a collection of tagged elements, located by a linked list of data
descriptors. Each array (a "scientific data set") is described by small elements
which point to one another and finally to its data, so a ChunkManifest can be built
from those alone.

See the HDF4 Specification and Developer's Guide, and for linked blocks, compressed
data and chunks the layouts in hblocks.c, hcomp.c and hchunks.c of the HDF4 library.
"""

from __future__ import annotations

import math
import struct
import warnings
from collections.abc import Iterable
from typing import Any, NamedTuple

import numpy as np
from obspec_utils.protocols import ReadableFile
from obspec_utils.readers import BlockStoreReader
from obspec_utils.registry import ObjectStoreRegistry

from virtualizarr.manifests import (
    ChunkManifest,
    ManifestArray,
    ManifestGroup,
    ManifestStore,
)
from virtualizarr.manifests.utils import create_v3_array_metadata
from virtualizarr.parsers.utils import encode_cf_fill_value
from virtualizarr.utils import determine_chunk_grid_shape

_MAGIC = b"\x0e\x03\x13\x01"

# Tags of the elements that describe arrays. A tag and a reference number together
# identify an element.
_TAG_LINKED_BLOCK = 20
_TAG_COMPRESSED = 40
_TAG_NUMBER_TYPE = 106
_TAG_DIMENSIONS = 701
_TAG_DATA = 702
_TAG_TABLE_HEADER = 1962
_TAG_TABLE = 1963
_TAG_GROUP = 1965

# Set in the tag of a "special" element, which holds a description of how its data is
# stored instead of the data. The description starts with one of these codes.
_SPECIAL = 0x4000
_SPECIAL_LINKED = 1
_SPECIAL_COMPRESSED = 3
_SPECIAL_CHUNKED = 5

# The offset of an element that was never written.
_NO_OFFSET = 0xFFFFFFFF

# Classes of the groups and tables that make up the tree of arrays.
_CLASS_ROOT = "CDF0.0"
_CLASS_VARIABLE = "Var0.0"
_CLASS_UNLIMITED_DIMENSION = "UDim0.0"
_CLASS_ATTRIBUTE = "Attr0.0"

_DEFLATE = 4
_UNSUPPORTED_COMPRESSION = {
    1: "run-length",
    2: "n-bit",
    3: "skipping Huffman",
    5: "szip",
}

# Codes 3 and 4 are for text.
_NUMBER_TYPES = {
    3: "S1",
    4: "S1",
    5: "f4",
    6: "f8",
    20: "i1",
    21: "u1",
    22: "i2",
    23: "u2",
    24: "i4",
    25: "u4",
    26: "i8",
    27: "u8",
}
# Added to the code of an attribute's type if it is little-endian.
_LITTLE_ENDIAN = 0x4000

# NASA products store their global metadata as ODL text blobs under these names.
_ODL_METADATA_PREFIXES = ("CoreMetadata.", "ArchiveMetadata.", "StructMetadata.")


# Offset and length of a contiguous part of the file.
_Piece = tuple[int, int]


class _Element(NamedTuple):
    offset: int
    length: int
    special: bool


class _Group(NamedTuple):
    name: str
    group_class: str
    # Tag and reference number of each member.
    members: list[tuple[int, int]]


class _Table(NamedTuple):
    name: str
    table_class: str
    # Number type of the first field, which is the only one that attributes have.
    type_code: int


class _Layout(NamedTuple):
    """How an array's data is divided into chunks."""

    shape: tuple[int, ...]
    chunk_shape: tuple[int, ...]
    # The pieces of the file that hold each chunk, by its place in the chunk grid.
    # Chunks that were never written are left out, or have no pieces.
    chunks: dict[tuple[int, ...], list[_Piece]]
    compressed: bool = False
    # The bytes of the value to use for chunks that were never written, if recorded.
    fill_value: bytes | None = None


def _text(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace")


def _sized_text(contents: bytes, start: int) -> tuple[str, int]:
    """Read text that follows its own length, returning it and where it ends."""
    (length,) = struct.unpack_from(">H", contents, start)
    end = start + 2 + length
    return _text(contents[start + 2 : end]), end


def _dtype(type_code: int, little_endian: bool) -> np.dtype:
    if type_code not in _NUMBER_TYPES:
        raise ValueError(f"unknown HDF4 number type {type_code}")
    return np.dtype(_NUMBER_TYPES[type_code]).newbyteorder(
        "<" if little_endian else ">"
    )


class _HDF4File:
    """Reads the elements of an HDF4 file."""

    def __init__(self, f: ReadableFile):
        self._f = f
        magic = self.read_bytes(0, len(_MAGIC))
        if magic != _MAGIC:
            raise ValueError(
                f"not an HDF4 file: expected magic {_MAGIC!r}, got {magic!r}"
            )

        self.elements: dict[tuple[int, int], _Element] = {}
        block = len(_MAGIC)
        visited: set[int] = set()
        while block:
            if block in visited:
                raise ValueError(
                    "HDF4 file is malformed: its descriptor blocks form a loop"
                )
            visited.add(block)
            count, next_block = struct.unpack(">HI", self.read_bytes(block, 6))
            descriptors = self.read_bytes(block + 6, 12 * count)
            for tag, ref, offset, length in struct.iter_unpack(">HHII", descriptors):
                if offset != _NO_OFFSET:
                    self.elements[tag & ~_SPECIAL, ref] = _Element(
                        offset, length, special=bool(tag & _SPECIAL)
                    )
            block = next_block

    def read_bytes(self, offset: int, length: int) -> bytes:
        self._f.seek(offset)
        contents = self._f.read(length)
        if len(contents) < length:
            raise ValueError(
                f"HDF4 file is truncated: wanted {length} bytes at offset {offset}, "
                f"got {len(contents)}"
            )
        return contents

    def storage(self, tag: int, ref: int) -> tuple[int | None, bytes]:
        """Read a special element's code and description. Other elements have neither."""
        element = self.elements.get((tag, ref))
        if element is None or not element.special:
            return None, b""
        description = self.read_bytes(element.offset, element.length)
        return struct.unpack_from(">H", description)[0], description

    def pieces(self, tag: int, ref: int) -> list[_Piece]:
        """Locate an element, which is in several pieces if stored as linked blocks.

        An element that was never written has no pieces.
        """
        if (tag, ref) not in self.elements:
            return []
        code, description = self.storage(tag, ref)
        if code is None:
            return [self.elements[tag, ref][:2]]
        if code != _SPECIAL_LINKED:
            raise ValueError(f"HDF4 storage type {code} is not supported")
        if tag == _TAG_LINKED_BLOCK:
            raise ValueError("HDF4 file is malformed: its linked blocks are nested")

        remaining, _, _, table = struct.unpack_from(">IIIH", description, 2)
        pieces: list[_Piece] = []
        visited: set[int] = set()
        while table:
            if table in visited:
                raise ValueError(
                    "HDF4 file is malformed: its linked blocks form a loop"
                )
            visited.add(table)
            # Each table of blocks starts with a reference to the next table.
            refs = self.read(_TAG_LINKED_BLOCK, table)
            table, *block_refs = struct.unpack(f">{len(refs) // 2}H", refs)
            for block_ref in filter(None, block_refs):
                offset, length, _ = self.elements[_TAG_LINKED_BLOCK, block_ref]
                # The last block is usually longer than the data left to store in it.
                length = min(length, remaining)
                remaining -= length
                if pieces and sum(pieces[-1]) == offset:
                    # This block continues where the previous one ended.
                    offset, previous_length = pieces.pop()
                    length += previous_length
                pieces.append((offset, length))
        return pieces

    def read(self, tag: int, ref: int) -> bytes:
        return b"".join(self.read_bytes(*piece) for piece in self.pieces(tag, ref))

    def group(self, ref: int) -> _Group:
        contents = self.read(_TAG_GROUP, ref)
        (count,) = struct.unpack_from(">H", contents)
        tags = struct.unpack_from(f">{count}H", contents, 2)
        refs = struct.unpack_from(f">{count}H", contents, 2 + 2 * count)
        name, end = _sized_text(contents, 2 + 4 * count)
        group_class, _ = _sized_text(contents, end)
        return _Group(name, group_class, list(zip(tags, refs)))

    def root(self) -> _Group:
        """The group whose members are the file's arrays, dimensions and attributes."""
        for tag, ref in self.elements:
            if tag == _TAG_GROUP:
                group = self.group(ref)
                if group.group_class == _CLASS_ROOT:
                    return group
        raise ValueError(
            "no arrays found: an HDF4 file can also hold raster images, tables, and "
            "arrays written through the old DFSD interface, but they are not supported"
        )

    def table(self, ref: int) -> _Table:
        header = self.read(_TAG_TABLE_HEADER, ref)
        field_count, type_code = struct.unpack_from(">HH", header, 8)
        # Skip the type, size, offset and order of every field, then their names.
        position = 10 + 8 * field_count
        for _ in range(field_count):
            _, position = _sized_text(header, position)
        name, position = _sized_text(header, position)
        table_class, _ = _sized_text(header, position)
        return _Table(name, table_class, type_code)

    def attributes(self, group: _Group) -> dict[str, Any]:
        """Read a group's attributes, which are stored as tables with one field."""
        attributes = {}
        for tag, ref in group.members:
            if tag != _TAG_TABLE_HEADER:
                continue
            table = self.table(ref)
            if table.table_class != _CLASS_ATTRIBUTE:
                continue
            raw = self.read(_TAG_TABLE, ref)
            dtype = _dtype(
                table.type_code & ~_LITTLE_ENDIAN,
                little_endian=bool(table.type_code & _LITTLE_ENDIAN),
            )
            if dtype.kind == "S":
                attributes[table.name] = _text(raw)
            else:
                values = np.frombuffer(raw, dtype).tolist()
                attributes[table.name] = values[0] if len(values) == 1 else values
        return attributes

    def number_type(self, ref: int) -> np.dtype:
        _, type_code, _, number_class = self.read(_TAG_NUMBER_TYPE, ref)
        # 0 and 1 both mean big-endian, and 4 little-endian. The others are the native
        # formats of VAX, Cray and other old computers.
        if number_class not in (0, 1, 4):
            raise ValueError(f"unsupported HDF4 number format {number_class}")
        return _dtype(type_code, little_endian=number_class == 4)

    def shape(self, ref: int) -> tuple[int, ...]:
        contents = self.read(_TAG_DIMENSIONS, ref)
        (rank,) = struct.unpack_from(">H", contents)
        return struct.unpack_from(f">{rank}I", contents, 2)

    def layout(
        self, ref: int, shape: tuple[int, ...], itemsize: int, unlimited: bool
    ) -> _Layout:
        """Locate the chunks of an array."""
        only_chunk = (0,) * len(shape)
        code, description = self.storage(_TAG_DATA, ref)
        if code == _SPECIAL_CHUNKED:
            return self._chunked_layout(shape, description)
        if code == _SPECIAL_COMPRESSED:
            pieces = self._compressed_pieces(description)
            return _Layout(shape, shape, {only_chunk: pieces}, compressed=True)

        pieces = self.pieces(_TAG_DATA, ref)
        written = sum(length for _, length in pieces)
        if unlimited:
            # The recorded number of records can be out of date, so count them.
            shape = (written // (math.prod(shape[1:]) * itemsize), *shape[1:])
        if not pieces:
            return _Layout(shape, shape, {})
        nbytes = math.prod(shape) * itemsize
        if written < nbytes:
            raise ValueError(f"only {written} of its {nbytes} bytes were written")
        if len(pieces) == 1 and not unlimited:
            [(offset, _)] = pieces
            return _Layout(shape, shape, {only_chunk: [(offset, nbytes)]})

        # An array that grew is in many pieces, so make a chunk of each record. Always
        # do so for unlimited arrays, for files with different numbers of records to
        # have the same chunk shape.
        records = _split(pieces, shape[0], nbytes // max(shape[0], 1))
        chunks = {(i, *only_chunk[1:]): record for i, record in enumerate(records)}
        return _Layout(shape, (1, *shape[1:]), chunks)

    def _chunked_layout(self, shape: tuple[int, ...], description: bytes) -> _Layout:
        flags, _, _, _, _, table_ref, _, _, ndim = struct.unpack_from(
            ">IIIIHHHHI", description, 7
        )
        compressed = flags & 0xFF == _SPECIAL_COMPRESSED
        # Each dimension has a flag, its length, and the length of a chunk along it.
        chunk_shape = struct.unpack_from(f">{3 * ndim}I", description, 35)[2::3]
        position = 35 + 12 * ndim
        (fill_nbytes,) = struct.unpack_from(">I", description, position)
        fill_value = description[position + 4 : position + 4 + fill_nbytes]

        chunks = {}
        rows = self.read(_TAG_TABLE, table_ref)
        for *index, tag, chunk_ref in struct.iter_unpack(f">{ndim}IHH", rows):
            chunks[tuple(index)] = (
                self._compressed_pieces(self.storage(tag, chunk_ref)[1])
                if compressed
                else self.pieces(tag, chunk_ref)
            )
        return _Layout(shape, chunk_shape, chunks, compressed, fill_value)

    def _compressed_pieces(self, description: bytes) -> list[_Piece]:
        ref, _, compression = struct.unpack_from(">HHH", description, 8)
        if compression != _DEFLATE:
            name = _UNSUPPORTED_COMPRESSION.get(compression, compression)
            raise ValueError(f"{name} compression is not supported")
        return self.pieces(_TAG_COMPRESSED, ref)


def _split(pieces: list[_Piece], count: int, nbytes: int) -> list[list[_Piece]]:
    """Divide data into its first ``count`` parts of ``nbytes`` each."""
    parts: list[list[_Piece]] = [[] for _ in range(count)]
    position = 0
    for offset, length in pieces:
        while length and position < count * nbytes:
            part, done = divmod(position, nbytes)
            taken = min(length, nbytes - done)
            parts[part].append((offset, taken))
            offset += taken
            length -= taken
            position += taken
    return parts


def _parse_odl(text: str) -> dict[str, str]:
    """Flatten the OBJECT/VALUE pairs of ODL text into individual attributes."""
    attributes = {}
    name = None
    for line in text.split("\n"):
        if "OBJECT" in line:
            name = line.split()[-1]
        if "VALUE" in line and name is not None:
            attributes[name] = line.split()[-1].strip('"')
    return attributes


def _default_fill_value(dtype: np.dtype) -> bytes | float | int:
    """The value that the HDF4 library returns for data that was never written."""
    if dtype.kind == "S":
        return b""
    if dtype.kind == "f":
        return 9.969209968386869e36
    # One above the lowest signed integer, whose bits unsigned types reinterpret.
    half_range = 2 ** (8 * dtype.itemsize - 1)
    return half_range + 1 if dtype.kind == "u" else -half_range + 1


def _dimension_names(name: str, shape: tuple[int, ...]) -> list[str]:
    # The empty variables that mean "nothing was recorded" share one dimension.
    if shape == (0,):
        return ["0"]
    axes = ["x", "y", "z", *(f"axis{i}" for i in range(3, len(shape)))]
    return [f"{name}_{axis}" for axis in axes[: len(shape)]]


def _chunk_entry(file: _HDF4File, url: str, pieces: list[_Piece]) -> dict[str, Any]:
    if len(pieces) == 1:
        [(offset, length)] = pieces
        return {"path": url, "offset": offset, "length": length}
    # A reference holds only one byte range, so inline a chunk that needs several.
    data = b"".join(file.read_bytes(*piece) for piece in pieces)
    return {"path": "", "offset": 0, "length": len(data), "data": data}


def _build_manifest_array(
    file: _HDF4File, group: _Group, name: str, url: str
) -> tuple[ManifestArray, dict[str, int]]:
    """Build a ManifestArray for one array, also returning its dimensions' lengths."""
    refs = dict(group.members)
    dtype = file.number_type(refs[_TAG_NUMBER_TYPE])
    dimensions = [file.group(ref) for tag, ref in group.members if tag == _TAG_GROUP]
    layout = file.layout(
        # No element has the reference number 0, so this is for data never written.
        refs.get(_TAG_DATA, 0),
        file.shape(refs[_TAG_DIMENSIONS]),
        dtype.itemsize,
        unlimited=any(
            dimension.group_class == _CLASS_UNLIMITED_DIMENSION
            for dimension in dimensions
        ),
    )
    dimension_sizes = dict(zip((d.name for d in dimensions), layout.shape))

    attributes = dimension_sizes | file.attributes(group)
    fill_value = _default_fill_value(dtype)
    if "_FillValue" in attributes:
        recorded = attributes.pop("_FillValue")
        try:
            fill_value = np.array(recorded, dtype).item()
        except (OverflowError, ValueError):
            # HDF4 lets it have another type than the array.
            warnings.warn(
                f"Ignoring the _FillValue of {name!r}, because {recorded!r} is not a "
                f"single {dtype.name} value"
            )
        else:
            # Xarray cannot decode this attribute if the array holds text.
            if dtype.kind != "S":
                attributes["_FillValue"] = encode_cf_fill_value(fill_value, dtype)
    if layout.fill_value is not None:
        # Differs from the attribute if that was set after the array was chunked.
        fill_value = np.frombuffer(layout.fill_value, dtype)[0].item()

    # Zarr forbids a zero-length chunk edge, so a variable with a zero-length
    # dimension keeps a positive chunk shape over an empty chunk grid.
    chunk_shape = tuple(max(edge, 1) for edge in layout.chunk_shape)
    zlib = {"name": "numcodecs.zlib", "configuration": {}}
    metadata = create_v3_array_metadata(
        shape=layout.shape,
        data_type=dtype,
        chunk_shape=chunk_shape,
        codecs=[zlib] if layout.compressed else None,
        fill_value=fill_value,
        attributes=attributes,
        dimension_names=_dimension_names(name, layout.shape),
    )
    manifest = ChunkManifest(
        entries={
            ".".join(map(str, index)) or "0": _chunk_entry(file, url, pieces)
            for index, pieces in layout.chunks.items()
            if pieces
        },
        shape=determine_chunk_grid_shape(layout.shape, chunk_shape),
    )
    return ManifestArray(metadata=metadata, chunkmanifest=manifest), dimension_sizes


class HDF4Parser:
    """Create a [ManifestStore][virtualizarr.manifests.ManifestStore] from an HDF4 file.

    Every scientific data set in the file becomes an array. Raster images and tables,
    which HDF4 stores separately, are ignored.

    An array's dimensions are named after it, e.g. `lat_x` and `lat_y`. The names that the
    file gives them are recorded as attributes, which hold the lengths of the dimensions.

    An array with an unlimited dimension gets one chunk per record. HDF4 can store a record
    in several places, which one reference can't describe, so the data of such a record is
    copied into the ManifestStore.

    Parameters
    ----------
    group
        The group within the file to be used as the Zarr root group for the ManifestStore.
        All of a file's arrays are read into one group, so only the root group exists.
    skip_variables
        Variables in the file that will be ignored when creating the ManifestStore.
    """

    def __init__(
        self,
        group: str | None = None,
        skip_variables: Iterable[str] | None = None,
    ):
        self.group = group
        self.skip_variables = skip_variables

    def __call__(
        self,
        url: str,
        registry: ObjectStoreRegistry,
    ) -> ManifestStore:
        """
        Parse the metadata and byte offsets from a given HDF4 file to produce a VirtualiZarr ManifestStore.

        Parameters
        ----------
        url
            The URL of the input HDF4 file (e.g., "s3://bucket/file.hdf").
        registry
            An [ObjectStoreRegistry][obspec_utils.registry.ObjectStoreRegistry] for resolving urls and reading data.

        Returns
        -------
        ManifestStore
            A ManifestStore that provides a Zarr representation of the parsed HDF4 file.
        """
        if self.group not in (None, "", "/"):
            raise ValueError(
                "All of an HDF4 file's arrays are read into a single root group, so "
                f'group="{self.group}" cannot be opened'
            )

        store, path_in_store = registry.resolve(url)
        file = _HDF4File(BlockStoreReader(store=store, path=path_in_store))
        root = file.root()
        groups = [file.group(ref) for tag, ref in root.members if tag == _TAG_GROUP]
        variables = [g for g in groups if g.group_class == _CLASS_VARIABLE]

        skip = set(self.skip_variables or ())
        names: set[str] = set()
        arrays = {}
        dimension_sizes: dict[str, int] = {}
        for index, variable in enumerate(variables):
            # HDF4 lets several arrays share a name, but Zarr doesn't.
            name = variable.name
            while name in names:
                name = f"{name}_{index}"
            names.add(name)
            if name in skip:
                continue
            try:
                arrays[name], sizes = _build_manifest_array(file, variable, name, url)
            except ValueError as error:
                raise ValueError(
                    f"Cannot virtualize {name!r}: {error}. "
                    f"Pass skip_variables=[{name!r}] to exclude it."
                ) from error
            dimension_sizes |= sizes

        odl_attributes: dict[str, Any] = {}
        attributes = {}
        for name, value in file.attributes(root).items():
            if name.startswith(_ODL_METADATA_PREFIXES):
                odl_attributes |= _parse_odl(value)
            else:
                attributes[name] = value

        manifest_group = ManifestGroup(
            arrays=arrays, attributes=odl_attributes | dimension_sizes | attributes
        )
        return ManifestStore(group=manifest_group, registry=registry)
