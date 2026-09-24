# Data structures

This page explains how VirtualiZarr works, by introducing the core data structures one-by-one.

## Chunk Manifests

In the Zarr model N-dimensional arrays are stored as a series of compressed chunks, each labelled by a chunk key which indicates its position in the array.
Whilst conventionally each of these Zarr chunks are a separate compressed binary file stored within a Zarr Store, there is no reason why these chunks could not actually already exist as part of another file (e.g. a netCDF file), and be loaded by reading a specific byte range from this pre-existing file.

A "Chunk Manifest" is a list of chunk keys and their corresponding byte ranges in specific files, grouped together such that all the chunks form part of one Zarr-like array.
For example, a chunk manifest for a 3-dimensional array made up of 4 chunks from the same file might look like this:

```python
{
    "0.0.0": {"path": "s3://bucket/foo.nc", "offset": 100, "length": 100},
    "0.0.1": {"path": "s3://bucket/foo.nc", "offset": 200, "length": 100},
    "0.1.0": {"path": "s3://bucket/foo.nc", "offset": 300, "length": 100},
    "0.1.1": {"path": "s3://bucket/foo.nc", "offset": 400, "length": 100},
}
```

Notice that in this case the `"path"` attributes all point to a single a netCDF file `"foo.nc"` stored in a remote S3 bucket.
A single chunk manifest can store references to any number of chunks, spread across any number of files, in any number of locations.

Note there is no need for the files the chunk manifest refers to to be local, or even to be currently accessible to your code (but you will need to be able to access them when you intend to read the actual chunk data!).

The virtual dataset we created in the [usage guide](../how_to/usage.md) above contains multiple chunk manifests stored in-memory, which we can see by pulling one out as a python dictionary.

```python
marr = vds['air'].data
manifest = marr.manifest
manifest.dict()
```

```python
{'0.0.0': {'path': 'file:///work/data/air.nc', 'offset': 15419, 'length': 7738000}}
```

In this case we can see that the `"air"` variable contains only one chunk, the bytes for which live in the `file:///work/data/air.nc` file, at the location given by the `'offset'` and `'length'` attributes.

The [virtualizarr.manifests.ChunkManifest][] class is virtualizarr's internal in-memory representation of this manifest.

### Constructing a `ChunkManifest`

There are multiple ways to construct a `ChunkManifest` directly.

#### From a dictionary

Pass a dict of chunk keys to byte-range entries to `ChunkManifest`:

```python exec="on" session="chunk-manifest" source="material-block"
from virtualizarr.manifests import ChunkManifest

manifest = ChunkManifest(
    entries={
        "0.0.0": {"path": "s3://bucket/foo.nc", "offset": 100, "length": 100},
        "0.0.1": {"path": "s3://bucket/foo.nc", "offset": 200, "length": 100},
        "0.1.0": {"path": "s3://bucket/foo.nc", "offset": 300, "length": 100},
        "0.1.1": {"path": "s3://bucket/foo.nc", "offset": 400, "length": 100},
    }
)
```

A chunk manifest has a chunk grid shape, which represents the number of chunks along each dimension. In the example above the chunk grid has shape `(1, 2, 2)`: 1 chunk along the first dimension and 2 chunks along each of the other two.

This shape is inferred automatically from the entries, however you can also pass an explicit `shape` argument.
This is required when `entries` is empty (no chunks yet), and it can also be used to declare a larger chunk grid than the keys alone imply (for example, a sparse or partially-filled grid):

#### From an empty manifest with a known grid shape

```python exec="on" session="chunk-manifest" source="material-block"
from virtualizarr.manifests import ChunkManifest

manifest = ChunkManifest(entries={}, shape=(4, 8))
```

!!! note
    `shape` here is the **chunk grid shape** — the number of chunks in each dimension — not the shape of the underlying data array.
    For example, an array of shape `(1000, 50, 100)` stored as a single chunk has a manifest with chunk grid shape `(1, 1, 1)`.

#### From numpy arrays

For large manifests, constructing the dictionary first can be memory-intensive.
`ChunkManifest.from_arrays` lets you build a manifest directly from numpy arrays, which is the same internal representation used by the class:

```python exec="on" session="chunk-manifest" source="material-block"
import numpy as np
from virtualizarr.manifests import ChunkManifest

paths   = np.asarray(["s3://bucket/foo.nc", "s3://bucket/bar.nc"], dtype=np.dtypes.StringDType())
offsets = np.asarray([100, 200], dtype=np.uint64)
lengths = np.asarray([100, 100], dtype=np.uint64)

manifest = ChunkManifest.from_arrays(paths=paths, offsets=offsets, lengths=lengths)
```

### Chunk states

Every position in a `ChunkManifest` is in one of three states, distinguished by the value of `path` in its entry:

| State    | `path`                                | Meaning                                                                                      |
|----------|---------------------------------------|----------------------------------------------------------------------------------------------|
| Virtual  | a real URI (e.g., `"s3://bucket/foo.nc"`) | Chunk lives at the given byte range in an external file.                                  |
| Missing  | `""` (`MISSING_CHUNK_PATH`)           | Chunk is absent. Reads return the array's `fill_value`.                                      |
| Inlined  | `"__inlined__"` (`INLINED_CHUNK_PATH`)| Raw bytes for the chunk are stored in memory in the manifest's `_inlined` dict (see below).  |

Parser authors are free to mix all three states within a single manifest.

### Inlined chunks

So far every chunk in the manifest has pointed to a byte range in some external file.
A `ChunkManifest` can also hold **inlined chunks**: the raw chunk bytes are carried directly inside the manifest itself, rather than referenced from an external file.

Inlined chunks are useful for small variables — coordinate arrays, dimension labels, scalar metadata — where the overhead of a remote read exceeds the cost of just carrying the bytes along.

Inlined chunks are produced by [parsers](custom_parsers.md), not by end users; there is no way to request them via `loadable_variables`. If you are writing a custom parser for a format that stores small inlined references (e.g., Kerchunk JSON), you can emit them using the constructors below.

Internally, inlined chunks live in a sparse dictionary `_inlined: dict[tuple[int, ...], bytes]` on the `ChunkManifest`, keyed by chunk grid index. The corresponding entry in the paths array is set to the `INLINED_CHUNK_PATH` sentinel.

To create a manifest with inlined chunks, pass entries with a `data` key:

```python
from virtualizarr.manifests import ChunkManifest

manifest = ChunkManifest(
    entries={
        "0.0": {"path": "s3://bucket/foo.nc", "offset": 100, "length": 100},
        "0.1": {"path": "", "offset": 0, "length": 4, "data": b"\x00\x01\x02\x03"},
    }
)
```

Or via `from_arrays` with the `inlined` parameter:

```python
import numpy as np
from virtualizarr.manifests import ChunkManifest

manifest = ChunkManifest.from_arrays(
    paths=np.asarray(["s3://bucket/foo.nc", ""], dtype=np.dtypes.StringDType()),
    offsets=np.asarray([100, 0], dtype=np.uint64),
    lengths=np.asarray([100, 4], dtype=np.uint64),
    inlined={(1,): b"\x00\x01\x02\x03"},
)
```

Inlined chunks participate in all manifest operations: concatenation and stacking shift their indices, broadcasting both prepends singleton dimensions to their keys and replicates the bytes (by reference) across every position of an expanded axis, equality compares the inlined bytes, pickling carries the data along (for Dask/multiprocessing), `ManifestStore` reads return them directly from memory, and `nbytes` includes their size.

## `ManifestArray` class

A Zarr array is defined not just by the location of its constituent chunk data, but by its array-level attributes such as `shape` and `dtype`.
The [virtualizarr.manifests.ManifestArray][] class stores both the array-level attributes and the corresponding chunk manifest.

```python
marr
```

```
ManifestArray<shape=(2920, 25, 53), dtype=int16, chunks=(2920, 25, 53)>
```

```python
marr.manifest
```

```
ChunkManifest<shape=(1, 1, 1)>
```

```python
marr.metadata
```

```
ArrayV3Metadata(shape=(2920, 25, 53),
                data_type=<DataType.float64: 'float64'>,
                chunk_grid=RegularChunkGrid(chunk_shape=(2920, 25, 53)),
                chunk_key_encoding=DefaultChunkKeyEncoding(name='default',
                                                           separator='/'),
                fill_value=np.float64(-327.67),
                codecs=(FixedScaleOffset(codec_name='numcodecs.fixedscaleoffset', codec_config={'scale': 100.0, 'offset': 0, 'dtype': '<f8', 'astype': '<i2'}),
                        BytesCodec(endian=<Endian.little: 'little'>)),
                attributes={'GRIB_id': 11,
                            'GRIB_name': 'TMP',
                            'actual_range': [185.16000366210938,
                                             322.1000061035156],
                            'dataset': 'NMC Reanalysis',
                            'level_desc': 'Surface',
                            'long_name': '4xDaily Air temperature at sigma '
                                         'level 995',
                            'parent_stat': 'Other',
                            'precision': 2,
                            'statistic': 'Individual Obs',
                            'units': 'degK',
                            'var_desc': 'Air temperature'},
                dimension_names=None,
                zarr_format=3,
                node_type='array',
                storage_transformers=())
```

A `ManifestArray` can therefore be thought of as a virtualized representation of a single Zarr array.

As it defines various array-like methods, a `ManifestArray` can often be treated like a ["duck array"](https://docs.xarray.dev/en/stable/user-guide/duckarrays.html) - i.e. other libraries can treat it as an multidimensional array without special casing for its type or content.
In particular, concatenation of multiple `ManifestArray` objects can be done via merging their chunk manifests into one (including automatic re-labelling of their chunk keys).

```python
import numpy as np

concatenated = np.concatenate([marr, marr], axis=0)
concatenated
```

```
ManifestArray<shape=(5840, 25, 53), dtype=int16, chunks=(2920, 25, 53)>
```

```python
concatenated.manifest.dict()
```

```
{'0.0.0': {'path': 'file:///work/data/air.nc', 'offset': 15419, 'length': 7738000},
 '1.0.0': {'path': 'file:///work/data/air.nc', 'offset': 15419, 'length': 7738000}}
```

This concatenation property is what allows us to combine the data from multiple files on disk into a single Zarr store containing arrays of many chunks.

!!! note
    As a single Zarr array has only one array-level set of compression codecs by definition, concatenation of arrays from files saved to disk with differing codecs cannot be achieved through concatenation of `ManifestArray` objects.

    Implementing this feature will require a more abstract and general notion of concatenation, see [GH issue #5](https://github.com/zarr-developers/VirtualiZarr/issues/5). See the [FAQ](faq.md#can-my-specific-data-be-virtualized) for other restrictions on what data can be virtualized.

Remember that you cannot load values from a `ManifestArray` directly.

```python
vds['air'].values
```

```python
NotImplementedError: ManifestArrays can't be converted into numpy arrays or pandas Index objects
```

The whole point is to manipulate references to the data without actually loading any data.

!!! note
    You can index into a `ManifestArray` as long as the selection aligns with chunk boundaries — slicing through the interior of a chunk would require loading the chunk's bytes, which a virtual array deliberately cannot do.
    Chunk-aligned integer and slice indexing is supported, including mixed integer + slice indexers; integer indexers drop the indexed axis as in numpy. Misaligned selections raise `SubChunkIndexingError`.
    As a special case, an **uncompressed** array supports slicing _within_ a single source chunk along its largest-stride storage axis — the result is a new chunk reference with a bumped byte offset and a smaller length, no data loaded. This works for `[BytesCodec]` arrays (C-order; the axis is axis 0) and `[TransposeCodec(order=...), BytesCodec]` arrays (the axis is `order[0]` — e.g. the last axis for F-order). Useful for picking out a row from a multi-row chunk produced by a parser like the netCDF3 one.
    Arbitrary fancy indexing (e.g. with a boolean mask or integer array) is not supported, since it would generally require loading data.

!!! note
    You can also transpose a `ManifestArray`, or a virtual dataset with `vds.transpose(...)`, without loading data. The chunk manifest is reordered so each chunk keeps its byte range under its new key. If a chunk extends along more than one of the axes that change order, a `transpose` codec is added so readers reorder each chunk's elements after decoding it, and they then read that array a whole chunk at a time. When the axes a chunk extends along keep their order, as for an array stored one row per chunk, nothing else changes. Sharded arrays can't be transposed yet. Zarr V2 metadata has no `transpose` codec, so to write such an array to kerchunk references use `zarr_format=3`.

## Zarr Groups

The full Zarr model (for a single group) includes multiple arrays, array names, named dimensions, group-level metadata and metadata on each array.
Whilst the a single duck-typed `ManifestArray` cannot store all of this information, a dictionary containing one or more `ManifestArrays` plus something to store the group-level metadata can.
VirtualiZarr has two different ways of doing this internally, which are used for different purposes.

## `ManifestGroup` and `ManifestStore` classes

A `ManifestGroup` is a dedicated class that contains multiple `ManifestArray`, plus group-level metadata.
It is designed to act similar to a Zarr group, such that a named collection of one or more `ManifestGroup` objects can be combined together to form a `ManifestStore`.

Parsers return a `ManifestStore`, which `open_virtual_dataset` converts into a virtual dataset, loading any `loadable_variables` from it.
A `ManifestStore` fetches chunk bytes through the [object store registry](registry.md) it was created with.

You only need to use `ManifestStore` or `ManifestGroup` directly if you're planning to [write your own custom parser](custom_parsers.md) for an unsupported archival file format, or to [write a file to Icechunk without going via xarray](../how_to/usage.md#writing-to-icechunk-without-xarray), for instance because its structure doesn't fit [xarray's data model](#how-the-zarr-and-xarray-data-models-differ).

## "Virtual" Xarray Datasets

An alternate way to represent the contents of an entire Zarr group is to use an `xarray.Dataset` as the container of one or more `ManifestArray` objects.

This is what the virtual datasets we created in the usage guide represent - all the information in one entire Zarr group, but held as references to on-disk chunks instead of as in-memory arrays.
Any `ManifestGroup` (or single-group `ManifestStore`) can be converted to a virtual dataset.

The reason for having this alternate representation is that then problem of combining many archival files into one virtual Zarr store therefore becomes just a matter of opening each file using `open_virtual_dataset` and using [xarray's various combining functions](https://docs.xarray.dev/en/stable/user-guide/combining.html) to combine them into one aggregate virtual dataset.
See the [usage guide on combining virtual datasets](../how_to/usage.md#combining-virtual-datasets) for more information.

!!! note
    In theory we could then invert the mapping to convert the virtual xarray Dataset back to a `ManifestStore` before persisting to the Icechunk/Kerchunk formats, but we don't currently do that, mainly because it makes handling loaded variables more complex.

## How the Zarr and xarray data models differ

VirtualiZarr can use xarray to combine virtual references because the two data models are close: a Zarr group of arrays with named dimensions maps onto an [xarray.Dataset][] of variables.
Wrapping `ManifestArray` objects in xarray means VirtualiZarr doesn't have to reimplement named-dimension handling or functions like `concat` and `merge`.
The models are not identical: xarray adds constraints that Zarr doesn't have, and the two representations keep some metadata in different places.

### Structures valid in Zarr but not in xarray

| Structure | Zarr | xarray |
| --- | --- | --- |
| An array with no dimension names | Valid: `dimension_names` is optional | Can't be opened: every variable needs a name for each dimension |
| An array that repeats a dimension name, such as `("x", "x")` | Valid | Warns "Duplicate dimension names present", and many operations don't support it |
| Sibling arrays that share a dimension name at different lengths, like the levels of a multiscale image pyramid | Valid: each array's shape is independent | A Dataset gives each dimension one length, so this raises "conflicting sizes for dimension" |
| A subgroup that reuses one of its parent's dimension names at a different length | Valid | An [xarray.DataTree][] requires each node to align with its parents, so this raises "not aligned with its parents" |

Parsers can still represent all of these, because a `ManifestStore` follows the Zarr model.
Converting such a store to a virtual dataset or datatree either fails or, for repeated dimension names, warns. You can instead write it to Icechunk directly with [ManifestStore.to_icechunk][virtualizarr.manifests.ManifestStore.to_icechunk], as shown in [the usage guide](../how_to/usage.md#writing-to-icechunk-without-xarray).

### Where each representation keeps metadata

| | `ManifestArray` and `ManifestGroup` | Virtual xarray Dataset |
| --- | --- | --- |
| Dimension names | `ManifestArray.metadata.dimension_names` | `Variable.dims` |
| Array attributes | `ManifestArray.metadata.attributes` | `Variable.attrs` |
| Group attributes | `ManifestGroup.metadata.attributes` | `Dataset.attrs` |
| Which variables are coordinates | Not part of the Zarr model; a file may record it in a CF `coordinates` attribute on each array | `Dataset.coords`, which `vds.vz.to_icechunk` writes as a `coordinates` attribute on each group |
| CF encoding, such as `scale_factor`, `_FillValue` or time `units` | Array attributes, with values left encoded | Virtual variables: the same attributes, still not decoded. Loaded variables: decoded, with the encoding moved to `Variable.encoding` |

When a `ManifestGroup` becomes a virtual dataset, each array's dimension names and attributes move onto its xarray variable, and the wrapped `ManifestArray` no longer carries them.
xarray then keeps track of them as you combine datasets, and `vds.vz.to_icechunk` writes them from the variables.
`ManifestStore.to_icechunk` instead writes each `ManifestArray`'s own metadata, so if you combine `ManifestArray` objects yourself with functions such as `np.concatenate`, the dimension names they hold are the ones that get stored.

### Loaded variables only exist in xarray

[Loading a variable](faq.md#why-would-i-want-to-load-variables-using-loadable_variables) replaces its `ManifestArray` with an in-memory array, which only an xarray Dataset can hold alongside virtual variables.
A `ManifestStore` has no loaded variables. Everything it writes stays a reference, apart from any chunks the parser inlined.
