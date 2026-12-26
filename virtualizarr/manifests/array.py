import dataclasses
import warnings
from typing import TYPE_CHECKING, Any, Callable, Union, cast

import numpy as np
import xarray as xr
from zarr.core.metadata.v3 import ArrayV3Metadata

import virtualizarr.manifests.utils as utils
from virtualizarr.manifests.array_api import (
    MANIFESTARRAY_HANDLED_ARRAY_FUNCTIONS,
    _isnan,
    transpose,
)
from virtualizarr.manifests.indexing import T_Indexer, index
from virtualizarr.manifests.manifest import ChunkManifest
from virtualizarr.manifests.utils import ChunkKeySeparator
from virtualizarr.utils import determine_chunk_grid_shape

if TYPE_CHECKING:
    from zarr.core.metadata.v3 import RegularChunkGridMetadata
else:
    try:
        from zarr.core.metadata.v3 import RegularChunkGridMetadata  # zarr-python>3.1.6
    except ImportError:
        from zarr.core.metadata.v3 import (
            RegularChunkGrid as RegularChunkGridMetadata,  # zarr-python<=3.1.6
        )


class ManifestArray:
    """
    Virtualized array representation of the chunk data in a single Zarr Array.

    Supports concatenation / stacking, but only if the two arrays to be concatenated have the same codecs.

    Cannot be directly altered.

    Implements subset of the array API standard such that it can be wrapped by xarray.
    Doesn't store the zarr array name, zattrs or ARRAY_DIMENSIONS, as instead those can be stored on a wrapping xarray object.
    """

    _manifest: ChunkManifest
    _metadata: ArrayV3Metadata

    def __init__(
        self,
        metadata: ArrayV3Metadata | dict,
        chunkmanifest: dict | ChunkManifest,
    ) -> None:
        """
        Create a ManifestArray directly from the metadata of a zarr array and the manifest of chunks.

        Parameters
        ----------
        metadata : dict or ArrayV3Metadata
        chunkmanifest : dict or ChunkManifest
        """

        if isinstance(metadata, ArrayV3Metadata):
            _metadata = metadata
        else:
            # try unpacking the dict
            _metadata = ArrayV3Metadata(**metadata)

        if not isinstance(_metadata.chunk_grid, RegularChunkGridMetadata):
            raise NotImplementedError(
                f"Only RegularChunkGrid is currently supported for chunk size, but got type {type(_metadata.chunk_grid)}"
            )

        if isinstance(chunkmanifest, ChunkManifest):
            _chunkmanifest = chunkmanifest
        elif isinstance(chunkmanifest, dict):
            separator = cast(
                ChunkKeySeparator,
                getattr(_metadata.chunk_key_encoding, "separator", "."),
            )
            if _metadata.shape == ():
                if len(chunkmanifest) > 1:
                    raise ValueError(
                        "A scalar ManifestArray can have at most one chunk entry, "
                        f"got {len(chunkmanifest)}."
                    )
                entries = chunkmanifest
                if chunkmanifest:
                    only_key = next(iter(chunkmanifest))
                    if only_key not in ("0", "c", ""):
                        raise ValueError(
                            f"Invalid chunk key {only_key!r} for a scalar ManifestArray; "
                            "expected 'c', '0', or ''."
                        )
                    if only_key == "":
                        entries = {"0": chunkmanifest[""]}
                _chunkmanifest = ChunkManifest(
                    entries=entries, shape=(), separator=separator
                )
            elif not chunkmanifest:
                chunk_grid_shape = determine_chunk_grid_shape(
                    _metadata.shape, utils.manifest_chunk_shape(_metadata)
                )
                _chunkmanifest = ChunkManifest(
                    entries=chunkmanifest,
                    shape=chunk_grid_shape,
                    separator=separator,
                )
            else:
                _chunkmanifest = ChunkManifest(
                    entries=chunkmanifest, separator=separator
                )
        else:
            raise TypeError(
                f"chunkmanifest arg must be of type ChunkManifest or dict, but got type {type(chunkmanifest)}"
            )

        if _chunkmanifest.ndim_chunk_grid != len(_metadata.shape):
            raise ValueError(
                f"ManifestArray metadata has {len(_metadata.shape)} dimensions "
                f"(shape={_metadata.shape}), but chunkmanifest has "
                f"{_chunkmanifest.ndim_chunk_grid} dimensions "
                f"(shape_chunk_grid={_chunkmanifest.shape_chunk_grid})."
            )
            
        self._metadata = _metadata
        self._manifest = _chunkmanifest

    @property
    def manifest(self) -> ChunkManifest:
        return self._manifest

    @property
    def metadata(self) -> ArrayV3Metadata:
        return self._metadata

    @property
    def dtype(self) -> np.dtype:
        """The native dtype of the data (typically a numpy dtype)"""
        zdtype = self.metadata.data_type
        dtype = zdtype.to_native_dtype()
        return dtype

    @property
    def shape(self) -> tuple[int, ...]:
        """
        Array shape by number of elements along each dimension.
        """
        return self.metadata.shape

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    def __repr__(self) -> str:
        return f"ManifestArray<shape={self.shape}, dtype={self.dtype}, chunks={self.metadata.chunks}>"

    @property
    def nbytes_virtual(self) -> int:
        """
        The total number of bytes required to hold these virtual references in memory in bytes.

        Notes
        -----
        This is not the size of the referenced array if it were actually loaded into memory (use `.nbytes`),
        this is only the size of the pointers to the chunk locations.
        If you were to load the data into memory it would be ~1e6x larger for 1MB chunks.
        """
        # note: we don't name this method `.nbytes` as we don't want xarray's repr to use it
        return self.manifest.nbytes

    def __array_function__(self, func, types, args, kwargs) -> Any:
        """
        Hook to teach this class what to do if np.concat etc. is called on it.

        Use this instead of __array_namespace__ so that we don't make promises we can't keep.
        """

        if func not in MANIFESTARRAY_HANDLED_ARRAY_FUNCTIONS:
            return NotImplemented

        # Note: this allows subclasses that don't override
        # __array_function__ to handle ManifestArray objects. Plain ndarrays are
        # also permitted among the argument types because some handled functions
        # legitimately mix them with ManifestArrays — e.g. np.where, whose boolean
        # condition arrives as an ndarray during xarray's reindex/alignment fill.
        if not all(issubclass(t, (ManifestArray, np.ndarray)) for t in types):
            return NotImplemented

        return MANIFESTARRAY_HANDLED_ARRAY_FUNCTIONS[func](*args, **kwargs)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs) -> Any:
        """We have to define this in order to convince xarray that this class is a duckarray, even though we will never support ufuncs."""
        if ufunc == np.isnan:
            return _isnan(self.shape)
        return NotImplemented

    def __array__(
        self, dtype: np.typing.DTypeLike | None = None, copy: bool | None = None
    ) -> np.ndarray:
        raise NotImplementedError(
            "ManifestArray holds virtual references to chunks in archival files and "
            "cannot be converted into a numpy array or pandas Index. This usually means "
            "an xarray operation (e.g. alignment, a value comparison during concat/merge, "
            "or building a repr) tried to read the array's values. To make the values "
            "available, either pass the variable's name in `loadable_variables` when "
            "opening so it is read into memory, or write the virtual dataset to a "
            "Zarr/Icechunk store and reopen it."
        )

    def __eq__(  # type: ignore[override]
        self,
        other: Union[int, float, bool, np.ndarray, "ManifestArray"],
    ) -> np.ndarray:
        """
        Element-wise equality checking.

        Returns a numpy array of booleans.
        """
        if isinstance(other, (int, float, bool, np.ndarray)):
            # TODO what should this do when comparing against numpy arrays?
            return np.full(shape=self.shape, fill_value=False, dtype=np.dtype(bool))
        elif not isinstance(other, ManifestArray):
            raise TypeError(
                f"Cannot check equality between a ManifestArray and an object of type {type(other)}"
            )

        if self.shape != other.shape:
            raise NotImplementedError("Unsure how to handle broadcasting like this")

        if not self.metadata.to_dict() == other.metadata.to_dict():
            return np.full(shape=self.shape, fill_value=False, dtype=np.dtype(bool))
        else:
            if self.manifest == other.manifest:
                return np.full(shape=self.shape, fill_value=True, dtype=np.dtype(bool))
            else:
                # TODO this doesn't yet do what it should - it simply returns all False if any of the chunk entries are different.
                # What it should do is return True for the locations where the chunk entries are the same.
                warnings.warn(
                    "__eq__ currently is over-cautious, returning an array of all False if any of the chunk entries don't match.",
                    UserWarning,
                )

                # do chunk-wise comparison
                equal_chunks = self.manifest.elementwise_eq(other.manifest)

                if not equal_chunks.all():
                    # TODO expand chunk-wise comparison into an element-wise result instead of just returning all False
                    return np.full(
                        shape=self.shape, fill_value=False, dtype=np.dtype(bool)
                    )
                else:
                    raise RuntimeWarning("Should not be possible to get here")

    def transpose(self, *axes: int) -> "ManifestArray":
        """
        Permute the axes of the array, like `numpy.ndarray.transpose`, without reading any data.

        See [transpose][virtualizarr.manifests.array_api.transpose].
        """
        if len(axes) == 1 and not isinstance(axes[0], int):
            axes = tuple(axes[0])
        return transpose(self, axes or None)

    @property
    def T(self) -> "ManifestArray":
        return self.transpose()

    def astype(self, dtype: np.dtype, /, *, copy: bool = True) -> "ManifestArray":
        """Cannot change the dtype, but needed because xarray will call this even when it's a no-op."""
        if not np.issubdtype(self.dtype, dtype):
            raise NotImplementedError()
        else:
            return self

    def __getitem__(
        self,
        key: T_Indexer,
        /,
    ) -> "ManifestArray":
        """
        Index into this ManifestArray, returning a new ManifestArray view over a subset of chunks.

        Supports only chunk-aligned selections. A ManifestArray only stores references to where
        each chunk's bytes live, never their decoded values, so any indexer that would split into
        the interior of a chunk would require loading the underlying data — which defeats the
        point of a virtual array. Selections that would do so raise ``SubChunkIndexingError``
        (a ``ValueError`` subclass); this is a permanent constraint, not a missing feature.

        Supported indexers (and tuples thereof):

        - ``Ellipsis`` and ``None`` — no-ops and new-axis insertion.
        - ``slice`` with ``step == 1`` whose start and stop land on chunk boundaries
          (``stop == axis_length`` is also allowed, so a partial final chunk can be selected).
          Slice indexers preserve the axis.
        - ``int`` — drops the indexed axis, following numpy / array-API semantics. Only legal
          when ``chunk_size == 1`` along that axis; otherwise picking a single element would
          require splitting a chunk.
        - Slice along the largest-stride storage axis of an **uncompressed** array that fits
          entirely within one source chunk — handled by rewriting the chunk reference's byte
          offset/length rather than splitting bytes. Useful for picking a single timestep from
          a multi-row chunk on a parser like the netCDF3 one. The eligible-axis is axis 0 for
          a plain ``[BytesCodec]`` array (C-order) or axis ``order[0]`` of a prepended
          ``[TransposeCodec(order=...), BytesCodec]`` (e.g. the last axis for F-order).

        Anything else — fancy indexing with arrays, misaligned slices, ``step != 1`` —
        raises ``SubChunkIndexingError`` or ``NotImplementedError``.

        Parameters
        ----------
        key
            A basic indexer or tuple of basic indexers, one per array axis (with ``Ellipsis``
            and ``None`` allowed as per the array API).

        Returns
        -------
        ManifestArray
            A new array whose ``ChunkManifest`` references only the selected chunks.
        """
        return index(self, key)

    def rename_paths(
        self,
        new: str | Callable[[str], str],
    ) -> "ManifestArray":
        """
        Rename paths to chunks in this array's manifest.

        Accepts either a string, in which case this new path will be used for all chunks, or
        a function which accepts the old path and returns the new path.

        Parameters
        ----------
        new
            New path to use for all chunks, either as a string, or as a function which accepts and returns strings.

        Returns
        -------
        ManifestArray

        See Also
        --------
        ChunkManifest.rename_paths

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
        >>> marr.rename_paths(local_to_s3_url)  # doctest: +SKIP
        """
        renamed_manifest = self.manifest.rename_paths(new)
        return ManifestArray(metadata=self.metadata, chunkmanifest=renamed_manifest)

    def with_fill_value_only(self, fill_value: Any) -> "ManifestArray":
        """
        Return a new ManifestArray with the same schema (shape, chunks, codecs,
        dimension names, attributes) as this one, but with an empty chunk
        manifest and the given ``fill_value``.

        Reads from any chunk in the result return ``fill_value`` (see the Zarr V3
        spec for missing-chunk semantics). This is useful as a typed placeholder
        for a variable that is absent from one source but present in others — e.g.
        concatenating with real data along a new axis without materializing chunks.

        Parameters
        ----------
        fill_value
            The scalar value to store on the metadata; every read from the
            resulting array returns this value.
        """
        # dataclasses.replace bypasses the to_dict/from_dict roundtrip used in
        # copy_and_replace_metadata, which can't accept raw NaN scalars (to_dict
        # serializes NaN to the JSON string "NaN")
        new_metadata = dataclasses.replace(self.metadata, fill_value=fill_value)
        empty_manifest = ChunkManifest(
            entries={},
            shape=determine_chunk_grid_shape(
                self.shape, utils.manifest_chunk_shape(self.metadata)
            ),
        )
        return ManifestArray(metadata=new_metadata, chunkmanifest=empty_manifest)

    def to_virtual_variable(self) -> xr.Variable:
        """
        Create a "virtual" xarray.Variable containing the contents of one zarr array.

        The returned variable will be "virtual", i.e. it will wrap a single ManifestArray object.
        """

        # The xarray data model stores dimension names and arbitrary extra metadata outside of the wrapped array class,
        # so to avoid that information being duplicated we strip it from the ManifestArray before wrapping it.
        if self.metadata.dimension_names is not None:
            dims = self.metadata.dimension_names
        elif self.ndim == 0:
            dims = ()
        else:
            raise ValueError(
                f"Cannot create virtual variable from {self.ndim}-dimensional array without dimension names."
            )
        attrs = self.metadata.attributes
        stripped_metadata = utils.copy_and_replace_metadata(
            self.metadata, new_dimension_names=None, new_attributes={}
        )
        stripped_marr = ManifestArray(
            chunkmanifest=self.manifest, metadata=stripped_metadata
        )

        return xr.Variable(
            data=stripped_marr,
            dims=dims,
            attrs=attrs,
        )
