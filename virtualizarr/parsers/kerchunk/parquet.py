import io
import itertools
import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import obstore
from obspec_utils.registry import ObjectStoreRegistry

from virtualizarr.manifests import ManifestStore
from virtualizarr.manifests.manifest import validate_and_normalize_path_to_uri
from virtualizarr.parsers.kerchunk.translator import manifestgroup_from_kerchunk_refs
from virtualizarr.parsers.zarr.common import join_url
from virtualizarr.types.kerchunk import (
    KerchunkStoreRefs,
)
from virtualizarr.utils import ceildiv, determine_chunk_grid_shape, soft_import


class KerchunkParquetParser:
    """Create a [ManifestStore][virtualizarr.manifests.ManifestStore] from a Kerchunk Parquet references directory.

    Parameters
    ----------
    group
        The group within the input Kerchunk Parquet references to be used as the Zarr root group for the ManifestStore.
    fs_root
        The qualifier to be used for chunk references containing relative paths.
    skip_variables
        Variables in the Kerchunk Parquet references that will be ignored when creating the ManifestStore.
    """

    def __init__(
        self,
        group: str | None = None,
        fs_root: str | None = None,
        skip_variables: Iterable[str] | None = None,
    ):
        self.group = group
        self.fs_root = fs_root
        self.skip_variables = skip_variables

    def __call__(
        self,
        url: str,
        registry: ObjectStoreRegistry,
    ) -> ManifestStore:
        """
        Parse the metadata and byte offsets from a given Kerchunk Parquet directory to produce a
        VirtualiZarr ManifestStore.

        Parameters
        ----------
        url
            The URL of the input parquet directory (e.g., "s3://bucket/my-kerchunk-references.parq").
        registry
            An [ObjectStoreRegistry][obspec_utils.registry.ObjectStoreRegistry] for resolving urls and reading data.

        Returns
        -------
        ManifestStore
            A ManifestStore which provides a Zarr representation based on the parsed Kerchunk Parquet directory.
        """

        uri = validate_and_normalize_path_to_uri(url, fs_root=Path.cwd().as_uri())
        refs = KerchunkStoreRefs({"refs": _read_references(registry, uri)})

        manifestgroup = manifestgroup_from_kerchunk_refs(
            refs,
            group=self.group,
            fs_root=self.fs_root,
            skip_variables=self.skip_variables,
            registry=registry,
        )

        return ManifestStore(group=manifestgroup, registry=registry)


def _read_references(registry: ObjectStoreRegistry, url: str) -> dict[str, Any]:
    """
    Read every reference in a Kerchunk Parquet directory.

    The kerchunk .parquet storage format isn't actually a parquet, but a directory. It
    holds the Zarr metadata of the whole store in a `.zmetadata` JSON file, and the
    references to each array's chunks in a numbered series of parquets. Each parquet has
    a row for each of the next `record_size` chunks, in C order.
    """
    contents = json.loads(_read_file(registry, join_url(url, ".zmetadata")))
    metadata, record_size = contents["metadata"], contents["record_size"]

    refs: dict[str, Any] = {key: json.dumps(value) for key, value in metadata.items()}
    for key, zarray in metadata.items():
        if not key.endswith("/.zarray"):
            continue
        array_path = key.removesuffix("/.zarray")

        # the only chunk of a scalar array has the key "0"
        chunk_grid_shape = determine_chunk_grid_shape(
            zarray["shape"], zarray["chunks"]
        ) or (1,)
        chunk_indices = itertools.product(*map(range, chunk_grid_shape))

        for n in range(ceildiv(math.prod(chunk_grid_shape), record_size)):
            indices = list(itertools.islice(chunk_indices, record_size))
            rows = _read_parquet(registry, join_url(url, f"{array_path}/refs.{n}.parq"))
            # the last parquet is padded with empty rows, which zip ignores
            for index, (path, offset, size, inlined) in zip(indices, rows):
                chunk_key = f"{array_path}/{'.'.join(map(str, index))}"
                if inlined is not None:
                    refs[chunk_key] = inlined
                elif path is not None:
                    # an offset and size of zero refer to the whole file
                    whole_file = offset == size == 0
                    refs[chunk_key] = [path] if whole_file else [path, offset, size]

    return refs


def _read_parquet(registry: ObjectStoreRegistry, url: str) -> list[tuple]:
    """Read one parquet of references, as (path, offset, size, inlined data) rows."""
    try:
        contents = _read_file(registry, url)
    except (FileNotFoundError, obstore.exceptions.NotFoundError):
        # a parquet is only written if at least one of its chunks exists
        return []

    arro3_io = soft_import("arro3.io", "reading Kerchunk Parquet references")
    try:
        table = arro3_io.read_parquet(io.BytesIO(contents)).read_all()
        columns = [
            table[name].to_pylist()
            if name in table.column_names
            else [None] * table.num_rows
            for name in ("path", "offset", "size", "raw")
        ]
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as e:
        # arro3 panics on some damaged files, and a panic isn't an Exception
        raise ValueError(f"{url} is not a valid Parquet file") from e

    return list(zip(*columns))


def _read_file(registry: ObjectStoreRegistry, url: str) -> bytes:
    store, path_in_store = registry.resolve(url)
    return bytes(store.get(path_in_store).buffer())
