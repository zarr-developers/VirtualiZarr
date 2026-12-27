from __future__ import annotations

import base64
import math
from collections.abc import Iterable
from typing import cast

import numpy as np
import ujson
from obspec_utils.registry import ObjectStoreRegistry
from xarray.backends.zarr import FillValueCoder
from zarr.core.common import JSON
from zarr.core.metadata import ArrayV3Metadata

from virtualizarr.codecs import (
    zarr_codec_config_to_v3,
)
from virtualizarr.manifests import (
    ChunkManifest,
    ManifestArray,
    ManifestGroup,
)
from virtualizarr.manifests.manifest import (
    ChunkEntry,
    ChunkKey,
    join,
    validate_and_normalize_path_to_uri,
)
from virtualizarr.manifests.utils import create_v3_array_metadata
from virtualizarr.types.kerchunk import (
    KerchunkArrRefs,
    KerchunkStoreRefs,
)
from virtualizarr.utils import determine_chunk_grid_shape


def from_kerchunk_refs(decoded_arr_refs_zarray, zattrs) -> "ArrayV3Metadata":
    """
    Convert a decoded zarr array (.zarray) reference to an ArrayV3Metadata object.
    This function processes the given decoded Zarr array reference dictionary,
    to construct and return an ArrayV3Metadata object based on the provided information.

    Parameters
    ----------
    decoded_arr_refs_zarray
        A dictionary containing the decoded Zarr array reference information.
        Expected keys include "dtype", "fill_value", "zarr_format", "filters",
        "compressor", "chunks", and "shape".

    Returns
    -------
    ArrayV3Metadata

    Raises
    ------
    ValueError
        If the Zarr format specified in the input dictionary is not 2 or 3.
    """
    # A structured dtype round-trips through kerchunk's JSON as a list of
    # ``[name, format]`` (and optionally shape) lists, but ``np.dtype`` requires
    # each field spec to be a tuple -- coerce the inner lists back to tuples.
    raw_dtype = decoded_arr_refs_zarray["dtype"]
    if isinstance(raw_dtype, list):
        raw_dtype = [tuple(field) for field in raw_dtype]
    dtype = np.dtype(raw_dtype)

    # coerce type of fill_value as kerchunk can be inconsistent with this
    fill_value = decoded_arr_refs_zarray["fill_value"]
    if np.issubdtype(dtype, np.floating) and (
        fill_value is None or fill_value == "NaN" or fill_value == "nan"
    ):
        fill_value = np.nan
    elif dtype.fields is not None and isinstance(fill_value, str):
        # kerchunk encodes a structured dtype's fill_value as base64-encoded raw
        # bytes; decode it into a structured scalar that zarr-v3 can cast.
        fill_value = np.frombuffer(base64.b64decode(fill_value), dtype=dtype)[0]

    # Zarr format 2 attributes hold a plain _FillValue, but xarray expects a float
    # one to be encoded in format 3.
    cf_fill_value = zattrs.get("_FillValue")
    if dtype.kind == "f" and isinstance(cf_fill_value, (int, float)):
        zattrs = {**zattrs, "_FillValue": FillValueCoder.encode(cf_fill_value, dtype)}

    zarr_format = int(decoded_arr_refs_zarray["zarr_format"])
    if zarr_format not in (2, 3):
        raise ValueError(f"Zarr format must be 2 or 3, but got {zarr_format}")
    filters = (
        decoded_arr_refs_zarray.get("filters", []) or []
    )  # Ensure filters is a list
    compressor = decoded_arr_refs_zarray.get("compressor")  # Might be None

    # compressor may be None, a single codec config dict (standard zarr v2), or
    # a list of codec config dicts; normalize to a list before unpacking.
    if compressor is None:
        compressor = []
    elif isinstance(compressor, dict):
        compressor = [compressor]
    codec_configs = [*filters, *compressor]
    numcodec_configs = [zarr_codec_config_to_v3(config) for config in codec_configs]
    dimension_names = decoded_arr_refs_zarray["dimension_names"]
    # A zero-length dimension has no chunks, but kerchunk reports a chunk edge of
    # 0 for it, which Zarr v3 rejects (edges must be >= 1). Coerce 0 -> 1.
    chunk_shape = tuple(c or 1 for c in decoded_arr_refs_zarray["chunks"])
    return create_v3_array_metadata(
        chunk_shape=chunk_shape,
        data_type=dtype,
        codecs=numcodec_configs,
        fill_value=fill_value,
        shape=tuple(decoded_arr_refs_zarray["shape"]),
        dimension_names=dimension_names,
        attributes=zattrs,
    )


def manifestgroup_from_kerchunk_refs(
    refs: KerchunkStoreRefs,
    group: str | None = None,
    fs_root: str | None = None,
    skip_variables: Iterable[str] | None = None,
    registry: ObjectStoreRegistry | None = None,
) -> ManifestGroup:
    """
    Construct a ManifestGroup from a dictionary of kerchunk references.

    Parameters
    ----------
    refs
        The Kerchunk references, as a dictionary.
    group
        Default is to build a store from the root group.
    fs_root
        The root of the fsspec filesystem on which these references were generated.
        Required if any paths are relative in order to turn them into absolute paths (which virtualizarr requires).
    skip_variables
        Variables to ignore when creating the ManifestGroup.
    registry
        An [ObjectStoreRegistry][obspec_utils.registry.ObjectStoreRegistry] that covers the files that the references
        point to. Required if any reference is to a whole file, in order to look up the file's size.

    Returns
    -------
    ManifestGroup
        ManifestGroup representation of the virtual chunk references.
    """
    if _is_zarr_v3_refs(refs):
        return _manifestgroup_from_zarr_v3_refs(
            refs,
            group=group,
            fs_root=fs_root,
            skip_variables=skip_variables,
            registry=registry,
        )

    # both group=None and group='' mean to read root group
    if group:
        refs = extract_group(refs, group)

    arr_names = find_var_names(refs)
    if skip_variables:
        arr_names = [var for var in arr_names if var not in skip_variables]

    # TODO support iterating over multiple nested groups
    marrs = {
        arr_name: manifestarray_from_kerchunk_refs(
            refs, arr_name, fs_root=fs_root, registry=registry
        )
        for arr_name in arr_names
    }

    # TODO probably need to parse the group-level attributes more here
    attributes = fully_decode_arr_refs(refs["refs"]).get(".zattrs", {})

    manifestgroup = ManifestGroup(arrays=marrs, attributes=attributes)
    return manifestgroup


def _is_zarr_v3_refs(refs: KerchunkStoreRefs) -> bool:
    """Whether these references hold Zarr format 3 metadata, which is stored under ``zarr.json`` keys."""
    return any(
        key == "zarr.json" or key.endswith("/zarr.json") for key in refs["refs"].keys()
    )


def _decode_json_ref(value: str | bytes | dict) -> dict:
    """Kerchunk stores metadata as JSON text, but references built in memory may hold dictionaries."""
    return value if isinstance(value, dict) else ujson.loads(value)


def _manifestgroup_from_zarr_v3_refs(
    refs: KerchunkStoreRefs,
    group: str | None = None,
    fs_root: str | None = None,
    skip_variables: Iterable[str] | None = None,
    registry: ObjectStoreRegistry | None = None,
) -> ManifestGroup:
    """
    Construct a ManifestGroup from kerchunk references that hold Zarr format 3 metadata.

    Each group and array is described by one ``zarr.json`` reference, and chunk keys
    follow the array's chunk key encoding (``c/0/0`` by default).
    """
    store_refs = refs["refs"]
    prefix = f"{group.strip('/')}/" if group and group.strip("/") else ""

    group_metadata_key = f"{prefix}zarr.json"
    group_metadata = (
        _decode_json_ref(store_refs[group_metadata_key])
        if group_metadata_key in store_refs
        else None
    )
    if group_metadata is None or group_metadata.get("node_type") != "group":
        found_groups = [
            key.removesuffix("zarr.json")
            for key, value in store_refs.items()
            if (key == "zarr.json" or key.endswith("/zarr.json"))
            and _decode_json_ref(value).get("node_type") == "group"
        ]
        raise ValueError(f'Group "{prefix}" not found in {found_groups}')

    skip = set(skip_variables or ())
    marrs = {}
    for key, value in store_refs.items():
        # only arrays directly inside this group, i.e. "<prefix><name>/zarr.json"
        name, _, rest = key.removeprefix(prefix).partition("/")
        if not key.startswith(prefix) or rest != "zarr.json" or name in skip:
            continue
        array_metadata = _decode_json_ref(value)
        if array_metadata.get("node_type") != "array":
            continue
        metadata = ArrayV3Metadata.from_dict(array_metadata)

        array_prefix = f"{prefix}{name}/"
        chunk_dict = {
            # the manifest of a scalar array has a single entry, which kerchunk keys "0"
            join(
                _decode_chunk_key(metadata, chunk_key.removeprefix(array_prefix))
                or (0,)
            ): chunk_ref
            for chunk_key, chunk_ref in store_refs.items()
            if chunk_key.startswith(array_prefix) and chunk_key != key
        }
        marrs[name] = _manifestarray_from_chunk_dict(
            chunk_dict, metadata, fs_root=fs_root, registry=registry
        )

    return ManifestGroup(arrays=marrs, attributes=group_metadata.get("attributes", {}))


def _decode_chunk_key(metadata: ArrayV3Metadata, chunk_key: str) -> tuple[int, ...]:
    """The grid indices of a chunk key, following the array's chunk key encoding."""
    encoding = metadata.chunk_key_encoding.to_dict()
    separator = cast(dict, encoding.get("configuration", {})).get("separator")
    if encoding["name"] == "default":
        separator = separator or "/"
        if chunk_key == "c":
            return ()
        indices = chunk_key.removeprefix(f"c{separator}")
    else:
        separator = separator or "."
        indices = chunk_key
    if len(metadata.shape) == 0:
        return ()
    try:
        return tuple(int(index) for index in indices.split(separator))
    except ValueError as e:
        raise ValueError(
            f"Could not interpret {chunk_key!r} as a chunk key with the chunk key encoding {encoding}"
        ) from e


def extract_group(vds_refs: KerchunkStoreRefs, group: str) -> KerchunkStoreRefs:
    """
    Extract only the part of the kerchunk reference dict that is relevant to a single HDF group.

    Parameters
    ----------
    vds_refs
    group
        Should be a non-empty string
    """
    hdf_groups = [
        k.removesuffix(".zgroup") for k in vds_refs["refs"].keys() if ".zgroup" in k
    ]

    # Ensure supplied group kwarg is consistent with kerchunk keys
    if not group.endswith("/"):
        group += "/"
    if group.startswith("/"):
        group = group.removeprefix("/")

    if group not in hdf_groups:
        raise ValueError(f'Group "{group}" not found in {hdf_groups}')

    # Filter by group prefix and remove prefix from all keys
    groupdict = {
        k.removeprefix(group): v
        for k, v in vds_refs["refs"].items()
        if k.startswith(group)
    }
    # Also remove group prefix from _ARRAY_DIMENSIONS
    for k, v in groupdict.items():
        if isinstance(v, str):
            groupdict[k] = v.replace("\\/", "/").replace(group, "")

    vds_refs["refs"] = groupdict

    return KerchunkStoreRefs(vds_refs)


def manifestarray_from_kerchunk_refs(
    refs: KerchunkStoreRefs,
    var_name: str,
    fs_root: str | None = None,
    registry: ObjectStoreRegistry | None = None,
) -> ManifestArray:
    """Create a single ManifestArray by reading specific keys of a kerchunk references dict."""

    arr_refs = extract_array_refs(refs, var_name)

    # TODO probably need to update internals of this to use ArrayV3Metadata more neatly
    chunk_dict, metadata, zattrs = parse_array_refs(arr_refs)
    # we want to remove the _ARRAY_DIMENSIONS from the final variables' .attrs
    return _manifestarray_from_chunk_dict(
        chunk_dict, metadata, fs_root=fs_root, registry=registry
    )


def _manifestarray_from_chunk_dict(
    chunk_dict: dict,
    metadata: ArrayV3Metadata,
    fs_root: str | None = None,
    registry: ObjectStoreRegistry | None = None,
) -> ManifestArray:
    """Create a single ManifestArray from an array's metadata and its chunk references, keyed like ``"0.0"``."""
    if chunk_dict:
        chunk_grid_shape = determine_chunk_grid_shape(
            metadata.shape,
            metadata.chunks,
        )
        manifest = manifest_from_kerchunk_chunk_dict(
            chunk_dict, fs_root=fs_root, shape=chunk_grid_shape, registry=registry
        )
        marr = ManifestArray(metadata=metadata, chunkmanifest=manifest)
    elif len(metadata.shape) != 0:
        # empty variables don't have physical chunks, but zarray shows that the variable
        # is at least 1D

        shape = determine_chunk_grid_shape(
            metadata.shape,
            metadata.chunks,
        )
        manifest = ChunkManifest(entries={}, shape=shape)
        marr = ManifestArray(metadata=metadata, chunkmanifest=manifest)
    else:
        # This means we encountered a scalar variable of dimension 0,
        # very likely that it actually has no numeric value and its only purpose
        # is to communicate dataset attributes.
        marr = metadata.fill_value

    return marr


def manifest_from_kerchunk_chunk_dict(
    kerchunk_chunk_dict: dict[ChunkKey, str | tuple[str] | tuple[str, int, int]],
    fs_root: str | None = None,
    shape: tuple[int, ...] | None = None,
    registry: ObjectStoreRegistry | None = None,
) -> ChunkManifest:
    """Create a single ChunkManifest from the mapping of keys to chunk information stored inside kerchunk array refs."""

    chunk_entries: dict[ChunkKey, ChunkEntry] = {}
    for k, v in kerchunk_chunk_dict.items():
        if isinstance(v, (str, bytes)):
            # Kerchunk inline form: a raw string (interpreted as bytes) or, when
            # prefixed with "base64:", a base64-encoded payload.
            raw = v.encode() if isinstance(v, str) else v
            if raw.startswith(b"base64:"):
                data = base64.b64decode(raw[len(b"base64:") :])
            else:
                data = raw
            chunk_entries[k] = ChunkEntry(
                path="", offset=0, length=len(data), data=data
            )
        elif isinstance(v, (tuple, list)):
            chunk_entries[k] = chunkentry_from_kerchunk(
                v, fs_root=fs_root, registry=registry
            )
        else:
            raise TypeError(f"Unexpected type {type(v)} for chunk value: {v}")
    return ChunkManifest(entries=chunk_entries, shape=shape)


def chunkentry_from_kerchunk(
    path_and_byte_range_info: tuple[str] | tuple[str, int, int],
    fs_root: str | None = None,
    registry: ObjectStoreRegistry | None = None,
) -> ChunkEntry:
    """Create a single validated ChunkEntry object from whatever kerchunk contains under that chunk key."""
    if not isinstance(path_and_byte_range_info, list):
        raise TypeError(
            f"Malformed Kerchunk chunk reference found. Expected JSON to deserialize to a list, but got type {type(path_and_byte_range_info)}"
        )

    if len(path_and_byte_range_info) == 1:
        path = path_and_byte_range_info[0]

        if isinstance(path, str):
            # Kerchunk uses a single string path with no offset or length as shorthand to mean "point to this entire file"
            if registry is None:
                raise ValueError(
                    f"A registry is required to look up the size of {path}, which a reference points to as a whole"
                )
            url = validate_and_normalize_path_to_uri(path, fs_root=fs_root)
            store, path_in_store = registry.resolve(url)
            offset = 0
            length = store.head(path_in_store)["size"]

        else:
            if isinstance(path, float) and math.isnan(path):
                # if path was a JSON NULL we should treat the chunk as missing (this is part of the Kerchunk Parquet references spec)
                path = ""
                offset = 0
                length = 0
            else:
                raise TypeError(
                    f"Malformed Kerchunk chunk reference found. The JSON found deserialized to a single-element list, and hence expected element to be a string, but found value {path}, of type {type(path)}"
                )

    else:
        path, offset, length = path_and_byte_range_info

    return ChunkEntry.with_validation(  # type: ignore[attr-defined]
        path=path, offset=offset, length=length, fs_root=fs_root
    )


def find_var_names(ds_reference_dict: KerchunkStoreRefs) -> list[str]:
    """Find the names of zarr variables in this store/group."""

    refs = ds_reference_dict["refs"]

    found_var_names = []
    for key in refs.keys():
        # has to capture "foo/.zarray", but ignore ".zgroup", ".zattrs", and "subgroup/bar/.zarray"
        # TODO this might be a sign that we shoulzd introduce a KerchunkGroupRefs type and cut down the references before getting to this point...
        if key not in (".zgroup", ".zattrs", ".zmetadata"):
            first_part, second_part, *_ = key.split("/")
            if second_part == ".zarray":
                found_var_names.append(first_part)

    return found_var_names


def extract_array_refs(
    ds_reference_dict: KerchunkStoreRefs, var_name: str
) -> KerchunkArrRefs:
    """Extract only the part of the kerchunk reference dict that is relevant to this one zarr array"""

    found_var_names = find_var_names(ds_reference_dict)

    refs = ds_reference_dict["refs"]
    if var_name in found_var_names:
        # TODO these function probably have more loops in them than they need to...

        arr_refs = {
            key.split("/")[1]: refs[key]
            for key in refs.keys()
            if var_name == key.split("/")[0]
        }

        return fully_decode_arr_refs(arr_refs)

    else:
        raise KeyError(
            f"Could not find zarr array variable name {var_name}, only {found_var_names}"
        )


def parse_array_refs(
    arr_refs: KerchunkArrRefs,
) -> tuple[dict, ArrayV3Metadata, dict[str, JSON]]:
    zattrs = arr_refs.pop(".zattrs", {})
    dims = zattrs.pop("_ARRAY_DIMENSIONS")
    zarray = arr_refs.pop(".zarray")
    zarray["dimension_names"] = dims
    metadata = from_kerchunk_refs(zarray, zattrs)
    chunk_dict = arr_refs

    return chunk_dict, metadata, zattrs


def fully_decode_arr_refs(d: dict) -> KerchunkArrRefs:
    """
    Only have to do this because kerchunk.SingleHdf5ToZarr apparently doesn't bother converting .zarray and .zattrs contents to dicts, see https://github.com/fsspec/kerchunk/issues/415 .
    """

    sanitized = d.copy()
    for k, v in d.items():
        if k.startswith("."):
            # ensure contents of .zattrs and .zarray are python dictionaries
            sanitized[k] = ujson.loads(v)

    return cast(KerchunkArrRefs, sanitized)
