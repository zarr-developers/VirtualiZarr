from __future__ import annotations

import re
from collections.abc import (
    Callable,
    ItemsView,
    Iterable,
    Iterator,
    KeysView,
    ValuesView,
)
from pathlib import PosixPath
from typing import Any, NewType, NotRequired, TypedDict, cast
from urllib.parse import urlparse

import numpy as np

from virtualizarr.manifests.utils import (
    ChunkKeySeparator,
    compiled_chunk_pattern,
    parse_manifest_index,
)
from virtualizarr.types import ChunkKey


def _is_uri(path: str) -> bool:
    """Check if a path is a URI by looking for a scheme."""
    return bool(urlparse(path).scheme)


# Sentinel path values used in the paths array to distinguish chunk states.
# Missing chunks have no data anywhere; inlined chunks have data in _inlined dict.
MISSING_CHUNK_PATH = ""
INLINED_CHUNK_PATH = "__inlined__"


class ChunkEntry(TypedDict):
    path: str
    offset: int
    length: int
    data: NotRequired[bytes]

    @classmethod  # type: ignore[misc]
    def with_validation(
        cls,
        *,
        path: str,
        offset: int,
        length: int,
        inlined_data: bytes | None = None,
        fs_root: str | None = None,
    ) -> "ChunkEntry":
        """
        Constructor which validates each part of the chunk entry.

        Parameters
        ----------
        fs_root
            The root of the filesystem on which these references were generated.
            Required if any (likely kerchunk-generated) paths are relative in order to turn them into absolute paths (which virtualizarr requires).
        inlined_data
            Raw bytes for inlined (in-memory) chunks. When present, path/offset/length are ignored.
        """

        # note: we can't just use `__init__` or a dataclass' `__post_init__` because we need `fs_root` to be an optional kwarg
        if inlined_data is not None:
            if len(inlined_data) == 0:
                raise ValueError(zero_length_chunk_error_message())
            return ChunkEntry(
                path=INLINED_CHUNK_PATH,
                offset=0,
                length=len(inlined_data),
                data=inlined_data,
            )
        if path != MISSING_CHUNK_PATH:
            path = validate_and_normalize_path_to_uri(path, fs_root=fs_root)
            if length == 0:
                raise ValueError(zero_length_chunk_error_message(path=path))
        validate_byte_range(offset=offset, length=length)
        return ChunkEntry(path=path, offset=offset, length=length)


def validate_and_normalize_path_to_uri(path: str, fs_root: str | None = None) -> str:
    """
    Makes all paths into fully-qualified absolute URIs, or raises.

    See https://en.wikipedia.org/wiki/File_URI_scheme

    Parameters
    ----------
    fs_root
        The root of the filesystem on which these references were generated.
        Required if any (likely kerchunk-generated) paths are relative in order to turn them into absolute paths (which virtualizarr requires).
    """
    if path in (MISSING_CHUNK_PATH, INLINED_CHUNK_PATH):
        # sentinel values are allowed through (missing chunks and inlined chunks)
        return path
    elif _is_uri(path):
        return path  # path is already in URI form
    else:
        # must be a posix filesystem path (absolute or relative)
        # using PosixPath here ensures a clear error would be thrown on windows (whose paths and platform are not officially supported)
        _path = PosixPath(path)

        # only posix paths can possibly not be absolute
        if not _path.is_absolute():
            if fs_root is None:
                raise ValueError(
                    f"paths in the manifest must be absolute posix paths or URIs, but got {path}, and fs_root was not specified"
                )
            return convert_relative_path_to_absolute(_path, fs_root)

        return _path.as_uri()


def convert_relative_path_to_absolute(path: PosixPath, fs_root: str) -> str:
    # normalize file:// URIs to plain posix paths
    if fs_root.startswith("file:///"):
        fs_root = fs_root.removeprefix("file://")

    # remote URI root (s3://, gs://, https://, ...) — just concat
    if _is_uri(fs_root):
        return fs_root.removesuffix("/") + "/" + str(path)

    # local posix root
    _fs_root = PosixPath(fs_root)
    if not _fs_root.is_absolute() or _fs_root.suffix:
        raise ValueError(
            f"fs_root must be an absolute filesystem directory path or URI "
            f"(e.g. /data, file:///data, s3://bucket/), but got {fs_root}"
        )
    return (_fs_root / path).resolve().as_uri()


def zero_length_chunk_error_message(
    *, path: str | None = None, index: tuple[int, ...] | None = None
) -> str:
    """Build the error message raised when a chunk reference has zero length."""
    subject = "inlined chunk" if path is None else f"chunk reference to {path!r}"
    at = "" if index is None else f" at index {index}"
    return (
        f"Found a zero-length {subject}{at}. A chunk must decode to the full chunk "
        "shape, so no valid chunk is ever zero bytes long. To record that a chunk is "
        "not stored at all (as in a sparse array), give it the empty path "
        f"{MISSING_CHUNK_PATH!r} instead, which reads back as the array's fill_value "
        "without fetching anything."
    )


def validate_byte_range(*, offset: Any, length: Any) -> None:
    """Raise if byte offset or length has invalid type or value"""

    if isinstance(offset, np.integer):
        _offset = int(offset)
    elif isinstance(offset, int):
        _offset = offset
    else:
        raise TypeError(
            f"chunk entry byte offset must of type int, but got type {type(offset)}"
        )
    if _offset < 0:
        raise ValueError(
            f"chunk entry byte offset must be a positive integer, but got offset={_offset}"
        )

    if isinstance(length, np.integer):
        _length = int(length)
    elif isinstance(length, int):
        _length = length
    else:
        raise TypeError(
            f"chunk entry byte offset must of type int, but got type {type(length)}"
        )
    if _length < 0:
        raise ValueError(
            f"chunk entry byte offset must be a positive integer, but got offset={_length}"
        )


ChunkDict = NewType("ChunkDict", dict[ChunkKey, ChunkEntry])


class ChunkManifest:
    """
    In-memory representation of a single Zarr chunk manifest.

    Stores the manifest internally as numpy arrays, so the most efficient way to create this object is via the `.from_arrays` constructor classmethod.

    The manifest can be converted to or from a dictionary which looks like this

    ```
    {
        "0.0.0": {"path": "s3://bucket/foo.nc", "offset": 100, "length": 100},
        "0.0.1": {"path": "s3://bucket/foo.nc", "offset": 200, "length": 100},
        "0.1.0": {"path": "s3://bucket/foo.nc", "offset": 300, "length": 100},
        "0.1.1": {"path": "s3://bucket/foo.nc", "offset": 400, "length": 100},
    }
    ```

    using the .__init__() and .dict() methods, so users of this class can think of the manifest as if it were a dict mapping zarr chunk keys to byte ranges.

    (See the chunk manifest SPEC proposal in https://github.com/zarr-developers/zarr-specs/issues/287.)

    Validation is done when this object is instantiated, and this class is immutable,
    so it's not possible to have a ChunkManifest object that does not represent a valid grid of chunks.
    """

    _paths: np.ndarray[Any, np.dtypes.StringDType]
    _offsets: np.ndarray[Any, np.dtype[np.uint64]]
    _lengths: np.ndarray[Any, np.dtype[np.uint64]]
    _inlined: dict[tuple[int, ...], bytes]

    def __init__(
        self,
        entries: dict,
        shape: tuple[int, ...] | None = None,
        separator: ChunkKeySeparator = ".",
    ) -> None:
        """
        Create a ChunkManifest from a dictionary mapping zarr chunk keys to byte ranges.

        Parameters
        ----------
        entries
            Chunk keys and byte range information, as a dictionary of the form

            ```
            {
                "0.0.0": {"path": "s3://bucket/foo.nc", "offset": 100, "length": 100},
                "0.0.1": {"path": "s3://bucket/foo.nc", "offset": 200, "length": 100},
                "0.1.0": {"path": "s3://bucket/foo.nc", "offset": 300, "length": 100},
                "0.1.1": {"path": "s3://bucket/foo.nc", "offset": 400, "length": 100},
            }
            ```

            Entries may also include a ``data`` key with raw bytes for inlined (in-memory) chunks::

                {"0.0": {"path": "", "offset": 0, "length": 4, "data": b"\\x00\\x01\\x02\\x03"}}

        separator
            The chunk key separator, as specified by the array's chunk_key_encoding
            metadata. Either "." (default/v2 encoding) or "/" (default encoding).
        """
        if shape is None and not entries:
            raise ValueError("need a chunk grid shape if no chunks given")

        # TODO do some input validation here first?
        validate_chunk_keys(entries.keys(), separator)

        if shape is None:
            shape = get_chunk_grid_shape(entries.keys(), separator)

        # Initializing to empty implies that entries with path=MISSING_CHUNK_PATH are treated as missing chunks
        paths = cast(  # `np.empty` apparently is type hinted as if the output could have Any dtype
            np.ndarray[Any, np.dtypes.StringDType],
            np.empty(shape=shape, dtype=np.dtypes.StringDType()),
        )
        offsets = np.empty(shape=shape, dtype=np.dtype("uint64"))
        lengths = np.empty(shape=shape, dtype=np.dtype("uint64"))

        inlined: dict[tuple[int, ...], bytes] = {}

        _virtual_keys = {"path", "offset", "length"}
        _inlined_keys = {"path", "offset", "length", "data"}

        # populate the arrays
        for key, entry in entries.items():
            if not isinstance(entry, dict) or set(entry) not in (
                _virtual_keys,
                _inlined_keys,
            ):
                msg = (
                    "Each chunk entry must be a dict with keys 'path', 'offset', 'length' "
                    f"(and optionally 'data'), but got {entry}"
                )
                raise ValueError(msg)

            split_key = () if shape == () else parse_manifest_index(key, separator)

            if "data" in entry:
                # Inlined chunk: store bytes in the sparse dict
                if len(entry["data"]) == 0:
                    raise ValueError(zero_length_chunk_error_message(index=split_key))
                inlined[split_key] = entry["data"]
                paths[split_key] = INLINED_CHUNK_PATH
                offsets[split_key] = 0
                lengths[split_key] = len(entry["data"])
            else:
                entry = ChunkEntry.with_validation(  # type: ignore[attr-defined]
                    path=entry["path"],
                    offset=entry["offset"],
                    length=entry["length"],
                )
                paths[split_key] = entry["path"]
                offsets[split_key] = entry["offset"]
                lengths[split_key] = entry["length"]

        self._paths = paths
        self._offsets = offsets
        self._lengths = lengths
        self._inlined = inlined

    @classmethod
    def from_arrays(
        cls,
        *,
        paths: np.ndarray[Any, np.dtypes.StringDType],
        offsets: np.ndarray[Any, np.dtype[np.uint64]],
        lengths: np.ndarray[Any, np.dtype[np.uint64]],
        validate_paths: bool = True,
        inlined: dict[tuple[int, ...], bytes] | None = None,
    ) -> "ChunkManifest":
        """
        Create manifest directly from numpy arrays containing the path and byte range information.

        Useful if you want to avoid the memory overhead of creating an intermediate dictionary first,
        as these 3 arrays are what will be used internally to store the references.

        Parameters
        ----------
        paths
            Array containing the paths to the chunks
        offsets
            Array containing the byte offsets of the chunks
        lengths
            Array containing the byte lengths of the chunks
        validate_paths
            Check that entries in the manifest are valid paths (e.g. that local paths are absolute not relative).
            Set to False to skip validation for performance reasons.
        inlined
            Dictionary mapping chunk grid indices to raw bytes for inlined (in-memory) chunks.
            Paths at these indices should be ``INLINED_CHUNK_PATH``.
        """

        # check types
        if not isinstance(paths, np.ndarray):
            raise TypeError(f"paths must be a numpy array, but got type {type(paths)}")
        if not isinstance(offsets, np.ndarray):
            raise TypeError(
                f"offsets must be a numpy array, but got type {type(offsets)}"
            )
        if not isinstance(lengths, np.ndarray):
            raise TypeError(
                f"lengths must be a numpy array, but got type {type(lengths)}"
            )

        # check dtypes
        if paths.dtype != np.dtypes.StringDType():  # type: ignore[attr-defined]
            raise ValueError(
                f"paths array must have a numpy variable-length string dtype, but got dtype {paths.dtype}"
            )
        if offsets.dtype != np.dtype("uint64"):
            raise ValueError(
                f"offsets array must have 64-bit unsigned integer dtype, but got dtype {offsets.dtype}"
            )
        if lengths.dtype != np.dtype("uint64"):
            raise ValueError(
                f"lengths array must have 64-bit unsigned integer dtype, but got dtype {lengths.dtype}"
            )

        # check shapes
        shape = paths.shape
        if offsets.shape != shape:
            raise ValueError(
                f"Shapes of the arrays must be consistent, but shapes of paths array and offsets array do not match: {paths.shape} vs {offsets.shape}"
            )
        if lengths.shape != shape:
            raise ValueError(
                f"Shapes of the arrays must be consistent, but shapes of paths array and lengths array do not match: {paths.shape} vs {lengths.shape}"
            )

        # A zero length is only meaningful for chunks which aren't stored at all.
        # Comparing the paths array is ~30x more expensive than scanning lengths, so only
        # do it for manifests which actually contain zero lengths.
        zero_length = lengths == 0
        if zero_length.any():
            invalid = zero_length & (paths != MISSING_CHUNK_PATH)
            if invalid.any():
                # argmax gives the first offending chunk without materializing the
                # position of every other one, which may be most of the manifest
                first = tuple(
                    int(i)
                    for i in np.unravel_index(int(np.argmax(invalid)), invalid.shape)
                )
                offending_path = str(paths[first])
                raise ValueError(
                    zero_length_chunk_error_message(
                        path=None
                        if offending_path == INLINED_CHUNK_PATH
                        else offending_path,
                        index=first,
                    )
                )

        if validate_paths:
            vectorized_validation_fn = np.vectorize(
                validate_and_normalize_path_to_uri, otypes=[np.dtypes.StringDType()]
            )  # type: ignore[attr-defined]
            paths = vectorized_validation_fn(paths)

        obj = object.__new__(cls)
        obj._paths = paths
        obj._offsets = offsets
        obj._lengths = lengths
        obj._inlined = inlined if inlined is not None else {}

        return obj

    @property
    def ndim_chunk_grid(self) -> int:
        """
        Number of dimensions in the chunk grid.

        Not the same as the dimension of an array backed by this chunk manifest.
        """
        return self._paths.ndim

    @property
    def shape_chunk_grid(self) -> tuple[int, ...]:
        """
        Number of separate chunks along each dimension.

        Not the same as the shape of an array backed by this chunk manifest.
        """
        return self._paths.shape

    def __repr__(self) -> str:
        n_inlined = len(self._inlined)
        if n_inlined:
            return f"ChunkManifest<shape={self.shape_chunk_grid}, inlined_chunks={n_inlined}>"
        return f"ChunkManifest<shape={self.shape_chunk_grid}>"

    @property
    def nbytes(self) -> int:
        """
        Size required to hold these references in memory in bytes.

        Note this is not the size of the referenced chunks if they were actually loaded into memory,
        this is only the size of the pointers to the chunk locations.
        If you were to load the data into memory it would be ~1e6x larger for 1MB chunks.

        For inlined chunks, includes the size of the actual chunk data stored in memory.
        """
        inlined_bytes = sum(len(v) for v in self._inlined.values())
        return (
            self._paths.nbytes
            + self._offsets.nbytes
            + self._lengths.nbytes
            + inlined_bytes
        )

    @property
    def nbytes_stored(self) -> int:
        """
        Total size in bytes of the chunk data stored for this manifest.

        Sums the stored length of every non-missing chunk, including inlined
        chunks. Unlike `nbytes`, which measures the in-memory references, this
        approximates the on-disk (e.g. compressed) size of the data.
        """
        return int(self._lengths[self._paths != MISSING_CHUNK_PATH].sum())

    def __getitem__(self, key: ChunkKey) -> ChunkEntry:
        indices = parse_manifest_index(key)
        if indices in self._inlined:
            data = self._inlined[indices]
            return ChunkEntry(
                path=INLINED_CHUNK_PATH, offset=0, length=len(data), data=data
            )
        path = self._paths[indices]
        offset = self._offsets[indices]
        length = self._lengths[indices]
        # TODO fix bug here - types of path, offset, length should be coerced
        return ChunkEntry(path=path, offset=offset, length=length)

    def __iter__(self) -> Iterator[ChunkKey]:
        # TODO make this work for numpy arrays
        raise NotImplementedError()
        # return iter(self._paths.keys())

    def __len__(self) -> int:
        return self._paths.size

    def keys(self) -> KeysView:
        return self.dict().keys()

    def values(self) -> ValuesView:
        return self.dict().values()

    def items(self) -> ItemsView:
        return self.dict().items()

    def dict(self) -> ChunkDict:  # type: ignore[override]
        """
        Convert the entire manifest to a nested dictionary.

        The returned dict will be of the form

        ```
        {
            "0.0.0": {"path": "s3://bucket/foo.nc", "offset": 100, "length": 100},
            "0.0.1": {"path": "s3://bucket/foo.nc", "offset": 200, "length": 100},
            "0.1.0": {"path": "s3://bucket/foo.nc", "offset": 300, "length": 100},
            "0.1.1": {"path": "s3://bucket/foo.nc", "offset": 400, "length": 100},
        }
        ```

        Entries whose path is ``MISSING_CHUNK_PATH`` will be interpreted as missing chunks and omitted from the dictionary.
        Entries whose path is ``INLINED_CHUNK_PATH`` have their data stored in memory and are included.
        """
        if self._paths.size == 0:
            # a zero-length array has no chunks, and np.nditer refuses zero-sized operands
            return cast(ChunkDict, {})

        coord_vectors = np.mgrid[
            tuple(slice(None, length) for length in self.shape_chunk_grid)
        ]

        # TODO consolidate each occurrence of this np.nditer pattern
        d = {}
        for *inds, path, offset, length in np.nditer(
            [*coord_vectors, self._paths, self._offsets, self._lengths],
            flags=("refs_ok",),
        ):
            idx = tuple(int(i) for i in inds)
            if idx in self._inlined:
                d[join(inds)] = ChunkEntry(
                    path=INLINED_CHUNK_PATH,
                    offset=0,
                    length=len(self._inlined[idx]),
                    data=self._inlined[idx],
                )
            elif path.item() != MISSING_CHUNK_PATH:
                d[join(inds)] = dict(
                    path=path.item(), offset=offset.item(), length=length.item()
                )

        return cast(
            ChunkDict,
            d,
        )

    def __eq__(self, other: Any) -> bool:
        """Two manifests are equal if all of their entries are identical."""
        paths_equal = (self._paths == other._paths).all()
        offsets_equal = (self._offsets == other._offsets).all()
        lengths_equal = (self._lengths == other._lengths).all()
        inlined_equal = self._inlined == other._inlined
        return paths_equal and offsets_equal and lengths_equal and inlined_equal

    def get_entry(self, indices: tuple[int, ...]) -> ChunkEntry | None:
        """Look up a chunk entry by grid indices. Returns None for missing chunks (empty path)."""
        path = self._paths[indices]
        if path == "":
            return None
        offset = self._offsets[indices]
        length = self._lengths[indices]
        return ChunkEntry(path=path, offset=offset, length=length)

    def elementwise_eq(self, other: "ChunkManifest") -> np.ndarray:
        """Return boolean array where True means that chunk entry matches."""
        equal = (
            (self._paths == other._paths)
            & (self._offsets == other._offsets)
            & (self._lengths == other._lengths)
        )
        # For inlined chunks, paths/offsets/lengths can agree while bytes differ.
        # Force False at any position where the two manifests disagree on inlined data.
        for chunk_key in set(self._inlined) | set(other._inlined):
            if self._inlined.get(chunk_key) != other._inlined.get(chunk_key):
                equal[chunk_key] = False
        return equal

    def iter_nonempty_paths(self) -> Iterator[str]:
        """Yield all real (non-missing, non-inlined) paths in the manifest."""
        for path in self._paths.flat:
            if path and path != INLINED_CHUNK_PATH:
                yield path

    def iter_refs(self) -> Iterator[tuple[tuple[int, ...], ChunkEntry]]:
        """Yield (grid_indices, chunk_entry) for every non-missing chunk."""
        if self._paths.size == 0:
            # a zero-length array has no chunks, and np.nditer refuses zero-sized operands
            return

        coord_vectors = np.mgrid[
            tuple(slice(None, length) for length in self.shape_chunk_grid)
        ]
        for *inds, path, offset, length in np.nditer(
            [*coord_vectors, self._paths, self._offsets, self._lengths],
            flags=("refs_ok",),
        ):
            if path.item() != "":
                idx = tuple(int(i) for i in inds)
                yield (
                    idx,
                    ChunkEntry(
                        path=path.item(), offset=offset.item(), length=length.item()
                    ),
                )

    def rename_paths(
        self,
        new: str | Callable[[str], str],
    ) -> "ChunkManifest":
        """
        Rename paths to chunks in this manifest.

        Accepts either a string, in which case this new path will be used for all chunks, or
        a function which accepts the old path and returns the new path.

        Parameters
        ----------
        new
            New path to use for all chunks, either as a string, or as a function which accepts and returns strings.

        Returns
        -------
        manifest

        See Also
        --------
        ManifestArray.rename_paths

        Examples
        --------
        Rename paths to reflect moving the referenced files from local storage to an S3 bucket.

        >>> def local_to_s3_url(old_local_path: str) -> str:
        ...     from pathlib import Path
        ...
        ...     new_s3_bucket_url = "http://s3.amazonaws.com/my_bucket/"
        ...
        ...     filename = Path(old_local_path).name
        ...     return str(new_s3_bucket_url / filename)
        >>>
        >>> manifest.rename_paths(local_to_s3_url)  # doctest: +SKIP
        """
        if isinstance(new, str):
            renamed_paths = np.full_like(self._paths, fill_value=new)
        elif callable(new):
            vectorized_rename_fn = np.vectorize(new, otypes=[np.dtypes.StringDType()])  # type: ignore[attr-defined]
            renamed_paths = vectorized_rename_fn(self._paths)
        else:
            raise TypeError(
                f"Argument 'new' must be either a string or a callable that accepts and returns strings, but got type {type(new)}"
            )

        return self.from_arrays(
            paths=renamed_paths,
            offsets=self._offsets,
            lengths=self._lengths,
            validate_paths=True,
            inlined=dict(self._inlined),
        )


def join(inds: Iterable[Any]) -> ChunkKey:
    return cast(ChunkKey, ".".join(str(i) for i in list(inds)))


def get_ndim_from_key(key: str, separator: ChunkKeySeparator = ".") -> int:
    """Get number of dimensions implied by key, e.g. '4.5.6' -> 3"""
    return len(parse_manifest_index(key, separator))


def validate_chunk_keys(
    chunk_keys: Iterable[ChunkKey], separator: ChunkKeySeparator = "."
) -> None:
    if not chunk_keys:
        return
    pattern = compiled_chunk_pattern(separator)
    # Check if all keys have the correct form
    for key in chunk_keys:
        if not re.match(pattern, key):
            raise ValueError(f"Invalid format for chunk key: '{key}'")

    # Check if all keys have the same number of dimensions
    first_key, *other_keys = list(chunk_keys)
    ndim = get_ndim_from_key(first_key, separator)
    for key in other_keys:
        other_ndim = get_ndim_from_key(key, separator)
        if other_ndim != ndim:
            raise ValueError(
                f"Inconsistent number of dimensions between chunk key {key} and {first_key}: {other_ndim} vs {ndim}"
            )


def get_chunk_grid_shape(
    chunk_keys: Iterable[ChunkKey], separator: ChunkKeySeparator = "."
) -> tuple[int, ...]:
    # find max chunk index along each dimension
    chunk_keys = tuple(chunk_keys)

    if chunk_keys == ("c",):
        # Scalar array, cannot be split
        return ()
    zipped_indices = zip(
        *map(lambda key: parse_manifest_index(key, separator), chunk_keys)
    )
    chunk_grid_shape = tuple(
        max(indices_along_one_dim) + 1 for indices_along_one_dim in zipped_indices
    )
    return chunk_grid_shape
