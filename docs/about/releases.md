# Release notes

## v2.9.1 (unreleased)

### New Features

### Breaking changes

### Bug fixes

- A dataset whose `_FillValue` attribute holds a vector, as the NASA VIIRS land products
  write, is virtualized with those values in `missing_value` instead. CF requires
  `_FillValue` to be a scalar, and the parse previously failed to encode the attribute;
  xarray masks the same values from `missing_value` on read.
  Closes [#1165](https://github.com/zarr-developers/VirtualiZarr/issues/1165),
  fixed in [#1170](https://github.com/zarr-developers/VirtualiZarr/pull/1170).
  By [rise11hx-cmyk](https://github.com/rise11hx-cmyk).

### Documentation

### Internal changes

## v2.9.0 (23rd December 2026)

VirtualiZarr no longer needs `kerchunk`: `HDF4Parser` now reads HDF4 files itself, and Kerchunk Parquet references are read and written with `arro3-io`. As a result, `HDF4Parser` and `KerchunkParquetParser` no longer accept `reader_options`, and the `hdf4` extra is removed. VirtualiZarr also no longer depends on `universal-pathlib`, and the `remote` extra is removed. `HDF4Parser` also returns the right values for floating-point arrays, which used to be silently wrong. `HDFParser(read_ahead=True)` reads chunk indexes ahead, in parallel, which was 4-14x faster in our tests on remote files whose chunk indexes are spread through the file. `HDFParser` now also keeps attributes that are arrays of one element as lists, except in netCDF-4 files. Virtual datasets can now be transposed, and uncompressed ones can be sliced within a chunk in more cases. Also fixes writing to existing Icechunk groups: `mode="a"` no longer fails for scalar arrays or for data from `ZarrParser`, and `region` no longer overwrites the group's attributes. Several parsers now raise an error for malformed files, instead of hanging or returning wrong values. The minimum versions of Zarr-Python and numcodecs are now 3.5.0 and 0.18.0.

### New Features

- `to_kerchunk(format="parquet")` no longer requires the `kerchunk` library. It writes the same references with
  `arro3-io`, which the `kerchunk` extra now installs instead of `fastparquet` and `pandas`. Opening them with
  `engine="kerchunk"` still requires `fastparquet`, so install that yourself if you do.
  Part of [#1099](https://github.com/zarr-developers/VirtualiZarr/issues/1099).
  By [Tom Nicholas](https://github.com/TomNicholas).
- `ManifestArray` can be transposed, with `.transpose()`, `.T`, `np.transpose` or `np.permute_dims`, so
  `vds.transpose(...)` works on virtual datasets. No data is read: the chunk manifest is reordered, and a `transpose`
  codec is added only when a chunk extends along axes whose order changes. An existing `transpose` codec, as on
  Fortran-ordered arrays, is combined with the new order, and dropped if they cancel.
  ([#163](https://github.com/zarr-developers/VirtualiZarr/issues/163),
  [#872](https://github.com/zarr-developers/VirtualiZarr/issues/872)).
  By [Ben Dichter](https://github.com/bendichter).
- `HDFParser(read_ahead=True)` reads the chunk index of each chunked dataset ahead, a level at a time, fetching the nodes
  of a level in parallel with the store's `get_ranges`, instead of one request per node as h5py walks it. On remote
  files whose chunk indexes are spread through the file this made parsing 4-14x faster in our tests, and the result is
  unchanged. It is off by default, because it makes parsing slower for files whose indexes are stored close together,
  such as cloud-optimized files. ([#1140](https://github.com/zarr-developers/VirtualiZarr/issues/1140)).
  By [Ben Dichter](https://github.com/bendichter).
- `HDF4Parser` now reads HDF4 files itself instead of going through `kerchunk.hdf4.HDF4ToZarr`, so virtualizing an
  HDF4 file no longer requires `kerchunk`. It reads through the `ObjectStoreRegistry` like every other native parser,
  rather than opening the file with fsspec. It also supports uncompressed arrays, text arrays, and arrays with more than
  two dimensions or an unlimited one, all of which used to raise an error.
  Part of [#1099](https://github.com/zarr-developers/VirtualiZarr/issues/1099).
  By [Tom Nicholas](https://github.com/TomNicholas).

### Breaking changes

- `HDF4Parser` no longer accepts a `reader_options` argument. It configured kerchunk's fsspec backend, which the parser
  no longer uses; storage configuration belongs to the `ObjectStoreRegistry` passed to the parser.
  By [Tom Nicholas](https://github.com/TomNicholas).
- The `hdf4` extra has been removed. The HDF4 parser now needs nothing beyond virtualizarr's core dependencies, so
  install plain `virtualizarr` instead.
  By [Tom Nicholas](https://github.com/TomNicholas).
- `HDF4Parser` now raises a `ValueError` for files without arrays, such as those that hold only raster images or tables,
  and for arrays whose compression it doesn't support. Before, some of those files gave an empty store, and the arrays
  only failed when read.
  By [Tom Nicholas](https://github.com/TomNicholas).
- The `remote` extra has been removed, and `universal-pathlib` is no longer a dependency, so installing VirtualiZarr no
  longer installs `fsspec`. Everything is read through the `ObjectStoreRegistry` instead. If your own code needs `fsspec`,
  `s3fs`, `aiohttp` or `requests`, install them yourself.
  By [Tom Nicholas](https://github.com/TomNicholas).
- `KerchunkParquetParser` no longer accepts `reader_options`. It now reads the references through the
  `ObjectStoreRegistry` it is given, as `KerchunkJSONParser` does, so register a store that covers the references as well
  as the data they point to. The `kerchunk_parquet` extra now only adds `arro3-io`, instead of `fastparquet` and
  `virtualizarr[remote]`.
  By [Tom Nicholas](https://github.com/TomNicholas).
- Minimum required version of Zarr-Python is now `3.5.0` (previously `3.1.6`), and minimum required version of
  numcodecs is now `0.18.0` (previously `0.15.1`).
  By [Tom Nicholas](https://github.com/TomNicholas).
- `HDFParser` keeps an attribute that is an array of one element as a list of one, except in netCDF-4 files.
  It used to make every such attribute a scalar, which netCDF-4 needs, because it writes an attribute with one value
  that way. In other HDF5 files the two are different, and a list of one name, for example, became a string. Scalar
  attributes are scalars as before, and so are the CF attributes that only ever have one value, such as `_FillValue`,
  `units` and `scale_factor`.
  ([#1139](https://github.com/zarr-developers/VirtualiZarr/issues/1139)).
  By [Ben Dichter](https://github.com/bendichter).

### Bug fixes

- `np.stack` and `np.expand_dims` now interpret negative axes relative to the output rank
  of a `ManifestArray`. For example, `axis=-1` inserts the new dimension at the end.
  By [Chorispora](https://github.com/Chorispora).
- `HDF4Parser` now returns the right values for floating-point arrays and attributes. They were read with the wrong
  byte order, so for example the latitudes and longitudes in MOD05_L2 files were silently wrong. It also no longer cuts
  attributes that hold several values, such as `valid_range`, to the first one, drops arrays that share their name with
  another, or returns 0 instead of the fill value for data that was never written.
  By [Tom Nicholas](https://github.com/TomNicholas).
- `HDFParser` now raises a `ValueError` for compound values with a member that NumPy has no equivalent type for, such as
  a bfloat16, because h5py doesn't read them correctly ([h5py/h5py#3041](https://github.com/h5py/h5py/pull/3041)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Passing `loadable_variables=[]` no longer reads any chunks. Previously the dimension coordinates were still read and
  decoded, and then thrown away.
  By [Tom Nicholas](https://github.com/TomNicholas).
- Partial reads of virtual chunks through the `ManifestStore` now work when Zarr-Python requests a byte range using
  numpy integers, as it can from version 3.5.0. Previously the position in the file became a float, which older
  versions of obstore reject with a `TypeError`.
  By [Tom Nicholas](https://github.com/TomNicholas).
- Variables passed as `loadable_variables` are no longer read in full while building the virtual dataset.
  Internal checks for `ManifestArray`s now avoid `Variable.data`, so these variables stay lazily indexed until accessed.
  Closes [#1148](https://github.com/zarr-developers/VirtualiZarr/issues/1148),
  fixed in [#1151](https://github.com/zarr-developers/VirtualiZarr/pull/1151).
  By [Tom Nicholas](https://github.com/TomNicholas).
- `HDFParser` now raises a `NotImplementedError` for datasets with external storage, an HDF5 feature that keeps their
  values in other files. Previously numbers were silently read as zeros, and compound values that contain strings were
  read from those files, whether or not the `ObjectStoreRegistry` covered them.
  By [Tom Nicholas](https://github.com/TomNicholas).
- `to_kerchunk(format="parquet")` no longer raises a `KeyError` for datasets that have a scalar variable.
  By [Tom Nicholas](https://github.com/TomNicholas).
- `KerchunkParquetParser` now raises a `ValueError` if one of the Parquet files is damaged. Previously the chunks listed in
  that file were silently treated as missing. References with missing chunks can now also be opened when both pandas 3 and
  `pyarrow` are installed.
  By [Tom Nicholas](https://github.com/TomNicholas).
- `HDFParser` can now open HDF5 files in which a dimension scale was never saved, which failed with *"Unspecified error in
  H5DSiterate_scales"* ([h5py/h5py#2412](https://github.com/h5py/h5py/issues/2412)). Such a dimension gets a
  `phony_dim_N` name, like one without a scale.
  By [Tom Nicholas](https://github.com/TomNicholas).
- Slicing an uncompressed virtual array within a single chunk now trims inlined chunks to the selected
  rows, as it already did for virtual chunk references. Previously the inlined chunk kept all of its
  bytes, so reading the sliced array failed with *"cannot reshape array"*.
  Closes [#1153](https://github.com/zarr-developers/VirtualiZarr/issues/1153).
  By [Raphael Fakhri](https://github.com/RaphaelFakhri).
- Writing a `ZarrParser` dataset to Icechunk with `mode="a"` onto existing arrays no longer fails on
  `chunk_key_encoding`.
  Closes [#1183](https://github.com/zarr-developers/VirtualiZarr/issues/1183),
  fixed in [#1185](https://github.com/zarr-developers/VirtualiZarr/pull/1185).
  By [Selman Özleyen](https://github.com/selmanozleyen).
- Writing to Icechunk with `mode="a"` onto existing scalar arrays, such as grid mapping variables, no longer fails on
  `dimension_names`.
  By [Tom Nicholas](https://github.com/TomNicholas).
- `ZarrParser` and `ZippedZarrParser` now find the chunks of Zarr V3 arrays that use the `"v2"` chunk key
  encoding, such as arrays migrated from V2 by zarr-python's `migrate_to_v3`. Their chunk keys were looked for
  under a `c` prefix, so the manifest silently came back empty.
  Closes [#1175](https://github.com/zarr-developers/VirtualiZarr/issues/1175).
  By [Robert Banick](https://github.com/rbanick).
- `ManifestStore.get` now returns `None` for keys that don't exist, instead of the closest parent node,
  so opening a missing group or array raises `GroupNotFoundError` / `ArrayNotFoundError`.
  Closes [#1181](https://github.com/zarr-developers/VirtualiZarr/issues/1181),
  fixed in [#1184](https://github.com/zarr-developers/VirtualiZarr/pull/1184).
  By [Selman Özleyen](https://github.com/selmanozleyen).
- Sub-chunk slicing of uncompressed arrays now applies along the first axis, in storage order, whose chunk length
  is greater than 1, rather than only axis 0. Arrays with one time step per chunk, such as NetCDF-3 files with a
  `(1, level, y, x)` chunk, can now be sliced along `level` without loading data.
  Closes [#1167](https://github.com/zarr-developers/VirtualiZarr/issues/1167).
  By [Rich Signell](https://github.com/rsignell).
- `to_kerchunk` no longer silently drops array-to-bytes codecs other than `bytes`, such as a custom codec from a
  third-party parser, when writing Zarr format 2 metadata (the default). Such a codec is now written into the
  `.zarray` filters, in pipeline order. A codec that numcodecs has no equivalent for, such as the FITS ASCII table
  codec or sharding, now raises a `ValueError` that suggests `zarr_format=3`, rather than producing references whose
  chunks can't be decoded.
  Closes [#770](https://github.com/zarr-developers/VirtualiZarr/issues/770).
  By [maoji-y](https://github.com/maoji-y).
- `HDFParser` now checks the size of each stored chunk before it reads strings, object references or compound values
  from it, and raises a `ValueError` if the size is wrong. HDF5 only checks this itself from version 2.2.0, and h5py's
  wheels include an older one. Compound values with strings or references can no longer be read from an HDF5 virtual
  dataset, because its chunks belong to other datasets.
  By [Tom Nicholas](https://github.com/TomNicholas).
- Fixed the type hints of `vds.vz.to_kerchunk`, so that type checkers accept `to_kerchunk(format="dict")` without a
  `filepath`. Type checking also passes with xarray 2026.12.0 again.
  By [Tom Nicholas](https://github.com/TomNicholas).
- `KerchunkJSONParser` and `KerchunkParquetParser` now look up the size of a file that a reference points to as a whole
  through the `ObjectStoreRegistry`, like everything else they read. Previously they opened the path with
  `universal-pathlib`, whether or not the registry covered it. References to whole files that the registry doesn't cover
  now raise a `ValueError`, and relative paths to whole files are now resolved with `fs_root`.
  By [Tom Nicholas](https://github.com/TomNicholas).
- Kerchunk references that hold Zarr format 2 metadata can now be opened when a float variable has a plain number as
  its `_FillValue` attribute, as `to_kerchunk` writes for loaded variables. Previously, this failed with versions of
  xarray before 2026.12.0, for example with *"Failed to decode fill_value: expected str or bytes"*.
  Fixes the kerchunk case of [#989](https://github.com/zarr-developers/VirtualiZarr/issues/989).
  By [Tom Nicholas](https://github.com/TomNicholas).
- `ENVIParser` now reads long header lines in time proportional to their length, where a line of many spaces could
  previously take seconds or more.
  By [Tom Nicholas](https://github.com/TomNicholas).
- `HDFParser` now raises a `ValueError` if a file's links to groups would make it copy more than 10,000 groups and
  arrays. It copies a group for each link to it, so if every group links to the next one twice, the number of copies
  doubles with each level, and parsing could use up all memory. A group that links to itself, or to a group above it,
  now raises the same error, where a hard link used to end in a `RecursionError`.
  `HDFParser(links_and_references=True)` opens both kinds of file, because it records links instead of copying their
  targets.
  By [Tom Nicholas](https://github.com/TomNicholas).
- `HDF4Parser` now raises a `ValueError` for malformed files whose blocks form a loop, instead of never finishing.
  By [Tom Nicholas](https://github.com/TomNicholas).
- Writing to a `region` with `to_icechunk` now keeps the existing group's attributes, as xarray's `to_zarr` does.
  Previously they were overwritten by the attributes of the dataset being written, and coordinates missing from that
  dataset could become data variables.
  Fixed in [#1189](https://github.com/zarr-developers/VirtualiZarr/pull/1189).
  By [Rise](https://github.com/rise11hx-cmyk).

### Documentation

- Added a [security policy](https://github.com/zarr-developers/VirtualiZarr/security/policy), which explains how to report a
  vulnerability privately.
  By [Tom Nicholas](https://github.com/TomNicholas).
- New [Supported file formats](../supported_formats.md) page listing every file format VirtualiZarr can read, including formats that are another format underneath (e.g. `.h5ad` is HDF5). It links to each format's parser and package, and gives domain tags and caveats. Also adds an API reference page for `ENVIParser`.
  By [Tom Nicholas](https://github.com/TomNicholas).
- The examples that open local files now limit the `LocalStore` to the directory that holds the files, using
  `LocalStore(prefix=...)`. The "Local" tab of the [usage guide](../how_to/usage.md) also now defines the variables that
  the next example needs.
  By [Tom Nicholas](https://github.com/TomNicholas).
- The README and the documentation homepage now link to Tom's talk at the 2026 ESIP meeting.
  ([#1136](https://github.com/zarr-developers/VirtualiZarr/pull/1136)) By [Tom Nicholas](https://github.com/TomNicholas).

### Internal changes

- The Zarr parsers now describe how an array's chunk keys are laid out with zarr-python's own chunk key encoding
  classes, replacing the internal `ZarrFormat` enum. Its name was misleading, because Zarr V3 arrays can use the
  `"v2"` chunk key encoding.
  By [Tom Nicholas](https://github.com/TomNicholas).
- Fixed a test that failed with zarr 3.5.0. It used a Delta filter for 64-bit integers on an array of 32-bit integers,
  which zarr now refuses to write.
  By [Tom Nicholas](https://github.com/TomNicholas).
- Added a roundtrip test that reads kerchunk references with fsspec, as kerchunk's xarray engine does, rather than with
  our own parsers.
  By [Tom Nicholas](https://github.com/TomNicholas).
- The actions used by the GitHub Actions workflows, and the actions those use, are now pinned to commits in a
  [workflow lockfile](https://docs.github.com/actions/concepts/security/workflow-dependency-lockfiles)
  (`.github/workflows/actions.lock`), and Dependabot is configured to keep them current. A new workflow runs
  [zizmor](https://docs.zizmor.sh/) on changes to the workflows and the Dependabot config, the test workflows now use
  a read-only token by default, and no workflow leaves checkout credentials on disk.
  By [Max Jones](https://github.com/maxrjones).
- The check that `HDFParser` uses to recognize netCDF-4 files now reads the attributes of dimension scales itself, like
  the rest of the parser, and is no longer slow for groups that are deep inside others.
  By [Tom Nicholas](https://github.com/TomNicholas).
- What `HDFParser` reads ahead is now limited to the size of the file for all chunk indexes together, instead of for each
  one, so that a malformed file with many arrays can't use up all memory.
  By [Tom Nicholas](https://github.com/TomNicholas).
- Neither the tests nor the library itself need `kerchunk` any more. Roundtrip tests now read data back through a
  `ManifestStore`.
  By [Tom Nicholas](https://github.com/TomNicholas).
- Pinned `python-dateutil` below version 3 in the pixi environments, because `botocore` doesn't support version 3.
  ([#1146](https://github.com/zarr-developers/VirtualiZarr/pull/1146)) By [Ben Dichter](https://github.com/bendichter).
- Ruff now targets Python 3.12, the oldest version that VirtualiZarr supports.
  ([#1162](https://github.com/zarr-developers/VirtualiZarr/pull/1162)) By [Francesco Pezzella](https://github.com/FrancescoPezzella).

## v2.8.0 (14th October 2026)

The FITS and netCDF3 parsers have been reimplemented without an external dependency on `kerchunk` — `FITSParser` now exposes every data HDU and reads ASCII tables, and `NetCDF3Parser` supports CDF-5. As a result both parsers no longer accept `reader_options`, and the `netcdf3` extra is removed. Separately, zero-length chunk references are now rejected everywhere, by every `ChunkManifest` constructor. A prototype `ENVIParser` reads ENVI raster files. `HDFParser` is faster, reading each chunked dataset's chunk index once instead of three times, and gains support for variable-length strings, compound datasets, and (opt-in) HDF5 links and object references. `to_kerchunk` can write Zarr format 3 metadata, and `open_virtual_mfdataset` accepts configured executor instances.

### New Features

- Added a prototype `ENVIParser`, which reads ENVI raster files (flat binary data with a companion `.hdr` text
  header). It supports BSQ, BIL and BIP interleave, all ENVI numeric dtypes, both byte orders, and whole-file gzip
  compression. By default (`split_chunks_along_outer_axis=True`) it splits the data into one chunk per band (BSQ) or
  line (BIL/BIP), so partial reads don't fetch the whole file; gzip-compressed files are always a single chunk. It
  raises on header options it can't represent without rearranging bytes, such as non-"ENVI Standard" file types,
  framed layouts, or a data file whose size doesn't match the header.
  By [Tom Nicholas](https://github.com/TomNicholas).
- [`open_virtual_mfdataset`][virtualizarr.open_virtual_mfdataset] now accepts an
  instantiated [`concurrent.futures.Executor`][] through the `parallel` kwarg, allowing
  callers to configure and reuse an executor. Executor classes remain supported
  temporarily with a deprecation warning. Caller-supplied instances are not shut
  down by VirtualiZarr. Closes
  [#801](https://github.com/zarr-developers/VirtualiZarr/issues/801).
- With `HDFParser(links_and_references=True)`, HDF5 **object reference attributes** become `ref` objects,
  `{"ref": {"node": ...}}` with the target's path relative to the node, instead of `h5py.Reference` objects that
  can't be written to JSON. An array of references becomes a list, with `null` for a null reference, and the
  [`ref` convention](https://github.com/R-CF/zarr_convention_ref) is registered in `zarr_conventions`. Region
  references are left as they were. Part of [#1124](https://github.com/zarr-developers/VirtualiZarr/issues/1124).
  By [Ben Dichter](https://github.com/bendichter).

- With `HDFParser(links_and_references=True)`, HDF5 **links** are recorded instead of copied. A soft link, an external
  link, or a second name of an object with more than one hard link is stored in the attributes of its group as
  `"links_references": {"links": {name: {"ref": {"node": ...}}}}`, following the draft
  [Links and Object References convention](https://github.com/catalystneuro/zarr-links-references) and the
  [`ref` convention](https://github.com/R-CF/zarr_convention_ref). An external link's file becomes an absolute `uri`,
  and a soft link whose target doesn't exist is recorded rather than failing the parse. Without the flag, links are
  copied as before. Part of [#1124](https://github.com/zarr-developers/VirtualiZarr/issues/1124).
  By [Ben Dichter](https://github.com/bendichter).

- `HDFParser` reads **compound datasets with variable-length string or object reference fields**, which used to
  raise a `ValueError` (#1104). They are read at parse time into a `struct` with fixed-length unicode fields, each as
  wide as its longest value, and stored as inlined chunks. String fields always work; reference fields need
  `links_and_references=True`, hold the paths of their targets, and are listed in
  `"links_references": {"references": [...]}`. Part of
  [#1124](https://github.com/zarr-developers/VirtualiZarr/issues/1124).
  By [Ben Dichter](https://github.com/bendichter).
- `HDFParser(links_and_references=True)` reads datasets of HDF5 **object references**, which used to raise
  `NotImplementedError`. Each reference is resolved at parse time to the path of its target, relative to the array,
  and stored as an inlined string chunk, following the draft
  [Links and Object References convention](https://github.com/catalystneuro/zarr-links-references). The flag is off by
  default while the convention is settled, and the error now mentions it. Part of
  [#1124](https://github.com/zarr-developers/VirtualiZarr/issues/1124).
  By [Ben Dichter](https://github.com/bendichter).
- `NetCDF3Parser` now reads the netCDF3 header itself instead of going through
  `kerchunk.netCDF3.NetCDF3ToZarr`, so virtualizing a netCDF3 file no longer requires
  `kerchunk` or `scipy`. It reads the header through the `ObjectStoreRegistry` like every
  other native parser, rather than opening the file with fsspec.
  By [Tom Nicholas](https://github.com/TomNicholas).
- `NetCDF3Parser` now supports CDF-5 (the 64-bit-data variant), alongside CDF-1 (classic)
  and CDF-2 (64-bit offset). CDF-5 files, and the unsigned and 64-bit integer types only
  CDF-5 can represent, could not be virtualized before because scipy cannot read them.
  By [Tom Nicholas](https://github.com/TomNicholas).
- `HDFParser` now reads **variable-length string** datasets. Their chunks hold pointers into the HDF5 global heap
  rather than the strings, so the strings are read at parse time and stored as inlined chunks encoded with
  `vlen-utf8`. They can be loaded with `loadable_variables` and written to Icechunk and kerchunk, and the
  parse-time warning that they could not be read is gone. Writing a variable-length string array to kerchunk now
  also emits the `vlen-utf8` filter that Zarr v2 needs to read it. Closes
  [#1120](https://github.com/zarr-developers/VirtualiZarr/issues/1120).
  By [Ben Dichter](https://github.com/bendichter).
- `FITSParser` now reads FITS files natively and no longer depends on kerchunk — the `fits`
  extra installs only `astropy`. It also exposes *every* data HDU in a file rather than just
  the first, and reads ASCII tables (`TABLE` HDUs), which previously failed because no codec
  was registered to decode them.
  By [Tom Nicholas](https://github.com/TomNicholas).
- `FITSParser` now maps an integer image's `BLANK` keyword to a `_FillValue` attribute, so
  undefined pixels are masked on read. The sentinel is scaled alongside the data when `BSCALE`
  or `BZERO` is present.
  By [Tom Nicholas](https://github.com/TomNicholas).
- `to_kerchunk` can write references that hold Zarr format 3 metadata, with `zarr_format=3`
  for the `json` and `dict` formats, and `KerchunkJSONParser` reads them back. The default
  is still Zarr format 2, since kerchunk's xarray backend only opens format 2 references.
  ([#768](https://github.com/zarr-developers/VirtualiZarr/issues/768)).
  By [Ben Dichter](https://github.com/bendichter).

### Performance

- `HDFParser` now reads each chunked dataset's chunk index once instead of three times, cutting the requests needed
  to build a manifest by about two-thirds for files whose chunk index is larger than HDF5's metadata cache.
  By [Ian Hunt-Isaak](https://github.com/ianhi).

### Breaking changes

- `FITSParser` no longer accepts `reader_options`. It reads through the `ObjectStoreRegistry`
  it is given rather than through fsspec, so fsspec-specific `storage_options` no longer apply;
  configure credentials on the store you register instead.
  By [Tom Nicholas](https://github.com/TomNicholas).
- `FITSParser` now returns one array per data HDU instead of only the first, and names each
  HDU's axes after that HDU (`SCI_y`, `SCI_x`) rather than using a shared `y`/`x`. Separate
  HDUs routinely disagree about the length of a given axis, which a shared name cannot express.
  By [Tom Nicholas](https://github.com/TomNicholas).
- `FITSParser` now raises on binary table (`BINTABLE`) HDUs, which it previously accepted and
  returned byte-swapped values for. A binary table's columns form a big-endian structured dtype,
  and the Zarr v3 `struct` data type cannot record its fields' byte order. Pass `skip_variables`
  to exclude such HDUs.
  By [Tom Nicholas](https://github.com/TomNicholas).
- `NetCDF3Parser` no longer accepts a `reader_options` argument. It configured kerchunk's
  fsspec backend, which the parser no longer uses; storage configuration belongs to the
  `ObjectStoreRegistry` passed to the parser. By [Tom Nicholas](https://github.com/TomNicholas).
- The `netcdf3` extra has been removed. The netCDF3 parser now needs nothing beyond
  virtualizarr's core dependencies, so `pip install virtualizarr[netcdf3]` no longer
  resolves — install plain `virtualizarr` instead. It previously pulled in `kerchunk`,
  `scipy` and `virtualizarr[remote]` (`fsspec`, `requests`, `aiohttp`, `s3fs`), none of
  which the parser uses any more. By [Tom Nicholas](https://github.com/TomNicholas).
- Creating a `ChunkManifest` (and so a `ManifestArray`) containing a zero-length chunk reference
  now raises `ValueError`. A chunk must decode to the full chunk shape, so no valid chunk is ever
  zero bytes long, and such a reference can only fail at read time - after it has been written to
  a store. Applies to virtual and inlined references alike, via every constructor
  (`ChunkManifest`, `ChunkManifest.from_arrays`, `ChunkEntry.with_validation`).
  A chunk which simply isn't stored - as in a sparse array - should be given the empty path
  instead, which reads back as the array's `fill_value` and fetches nothing.
  This catches bugs like [virtual-tiff#108](https://github.com/virtual-zarr/virtual-tiff/issues/108),
  where sparse GeoTIFF tiles (`offset = 0, byteCount = 0`) became references that committed
  successfully to Icechunk and only failed on read. Closes
  [#1088](https://github.com/zarr-developers/VirtualiZarr/issues/1088).
  By [Tom Nicholas](https://github.com/TomNicholas).

### Bug fixes

- Concatenating regularly-chunked arrays no longer fails just because the *last* input
  has a shorter trailing chunk than its declared chunk size - a common pattern when
  combining several regularly-chunked files, scenes, or tiles of differing lengths. A
  partial chunk on any earlier input is still rejected, since that would leave a short
  chunk with more data appended after it, which a regular chunk grid can't represent
  without rewriting bytes.
  By [Tom Nicholas](https://github.com/TomNicholas).
- Scaled FITS images are now decoded correctly. `BSCALE` was previously passed straight to
  `FixedScaleOffset`, which divides rather than multiplies on decode, so every scaled image
  came back scaled by `1/BSCALE` instead of `BSCALE`.
  By [Tom Nicholas](https://github.com/TomNicholas).
- FITS ASCII table columns are now located by `TBCOL`, and parsed allowing Fortran `D` exponents
  and blank (undefined) fields. The previous approach assumed columns tiled the row with a
  one-byte separator between them, which is not how the format works.
  By [Tom Nicholas](https://github.com/TomNicholas).
- The netCDF3 parser now preserves the `_FillValue` attribute, so sentinel values decode to
  NaN instead of surviving into the loaded data. The kerchunk backend it previously used
  explicitly excludes `_FillValue` from the attributes it copies, following a Zarr V2
  convention where `fill_value` and `attrs["_FillValue"]` were conflated. Closes
  [#982](https://github.com/zarr-developers/VirtualiZarr/issues/982).
  By [Tom Nicholas](https://github.com/TomNicholas).
- `ZarrParser` no longer emits manifest paths as `file:/...` when the registry's store is
  rooted at the filesystem root (`file:///`). The store root URI was stripped of every
  trailing slash, mangling the scheme so Icechunk's virtual chunk container prefix never
  matched. By [Tom Nicholas](https://github.com/TomNicholas).
- Writing to Icechunk with `mode="a"` now raises a `ValueError` if an array of the same
  name already exists with different metadata, for example if it used a different codec.
  Previously the new references were written under the old metadata, so reads silently
  returned wrong values.
  By [Ian Hunt-Isaak](https://github.com/ianhi).
- `HDFParser` no longer fails on HDF5 files with attributes stored as arrays of
  fixed-length byte strings. Such an attribute is now read as a list of `str`, one per
  element, keeping the array's shape.
  By [Ian Hunt-Isaak](https://github.com/ianhi).

### Documentation

- New how-to guide, [HDF5 links and object references](../how_to/hdf5_links_references.md), for the
  `links_and_references` option of `HDFParser`, and the `HDFParser` docstring now describes reference attributes.
  Part of [#1124](https://github.com/zarr-developers/VirtualiZarr/issues/1124). By [Ben Dichter](https://github.com/bendichter).
- Expanded the documentation homepage and removed a no-longer-needed warning suppression from the usage guide.
  ([#1106](https://github.com/zarr-developers/VirtualiZarr/pull/1106)) By [Ian Hunt-Isaak](https://github.com/ianhi).
- The README and documentation homepage now note kerchunk's maintenance status.
  ([#1131](https://github.com/zarr-developers/VirtualiZarr/pull/1131)) By [Tom Nicholas](https://github.com/TomNicholas).
- Updated the scalability section of the FAQ with a performance comparison, and with Icechunk's ability to handle
  over 7 billion virtual chunk references.
  ([#1085](https://github.com/zarr-developers/VirtualiZarr/pull/1085)) By [Tom Nicholas](https://github.com/TomNicholas).
- Added `.bzip2` to the format tiers diagram.
  ([#1083](https://github.com/zarr-developers/VirtualiZarr/pull/1083)) By [Tom Nicholas](https://github.com/TomNicholas).
- Updated the PyPI development status to Production/Stable.
  ([#1084](https://github.com/zarr-developers/VirtualiZarr/pull/1084)) By [Tom Nicholas](https://github.com/TomNicholas).
- New explanation page, [The object store registry](../explanation/registry.md), covering why
  `open_virtual_dataset` needs a registry, which steps read through it, and how to set one up
  for cloud and local files. The Local tab in the usage guide now registers `"file:///"`, so
  it works for more than one file. ([#1105](https://github.com/zarr-developers/VirtualiZarr/pull/1105)) By [Ian Hunt-Isaak](https://github.com/ianhi).
- Document how to concatenate along a scalar (non-dimension) coordinate, e.g. one timestep per file, in the usage docs. The coordinate must be passed in `loadable_variables` so xarray can build an index for the new dimension.
  ([#1015](https://github.com/zarr-developers/VirtualiZarr/pull/1015)).
  By [Max Jones](https://github.com/maxrjones).

### Internal changes

- Tests now use the Chainguard MinIO image (`cgr.dev/chainguard/minio`), since MinIO no longer publishes images to
  quay.io or Docker Hub, and use the non-deprecated `MINIO_ROOT_USER`/`MINIO_ROOT_PASSWORD` variables. Closes
  [#1110](https://github.com/zarr-developers/VirtualiZarr/issues/1110). By [Tom Nicholas](https://github.com/TomNicholas).
- Fixed an intermittent test deadlock caused by an `h5py.File` leaked from `test_cf_fill_value`, using a new
  `open_hdf5` test helper. ([#1107](https://github.com/zarr-developers/VirtualiZarr/pull/1107)) By [Ian Hunt-Isaak](https://github.com/ianhi).
- Made `test_manifest_repr` independent of the zarr version, since zarr 3.4 added `extra_fields` to the repr of `GroupMetadata`.
  By [Ben Dichter](https://github.com/bendichter).

## v2.7.3 (7th August 2026)

Makes virtualizing `.zarr.zip` archives dramatically cheaper — building a zipped store's member index now takes a single request instead of one per member, a 6.8x throughput improvement when virtualizing many archives — and fixes sharded virtual arrays losing their shard configuration when concatenated, stacked, broadcast or indexed.

### New Features

### Performance

- Building the member index of a zipped Zarr store no longer costs one request per member.
  Member data offsets are now derived from the central directory, which has already been
  read, and verified for free against the archive's layout; only archives whose local
  headers genuinely disagree with it (`zipfile`'s `force_zip64`, Info-ZIP's `zip`) still
  pay for a read of every local header. For a 336-member archive on remote object storage
  this took `parse_zip_index` from 337 requests to 1, and cut the wall time of
  `open_virtual_dataset` from ~7.8 s to ~1.3 s per archive - a 6.8x improvement in
  throughput when virtualizing many archives at once, which is request-rate bound.
  By [Tom Nicholas](https://github.com/TomNicholas).

### Breaking changes

### Bug fixes

- Concatenating, stacking, broadcasting or indexing virtual arrays that use the `sharding_indexed` codec
  now works. Operations that add or remove a length-1 axis realign the shard's inner `chunk_shape` to
  match the array's new dimensionality, instead of leaving a stale config that zarr rejects with
  *"The shard's `chunk_shape` and array's `shape` need to have the same number of dimensions."*
  Relatedly, operations on a sharded array now consistently treat a *shard* as the unit that a chunk
  manifest entry locates — previously they used `ArrayV3Metadata.chunks`, which zarr defines as the
  *inner* chunk shape when sharding is in play, so e.g. a stacked sharded array came out with an inner
  chunk shape as its outer chunk grid. Closes
  [#1076](https://github.com/zarr-developers/VirtualiZarr/issues/1076).
  By [Tom Nicholas](https://github.com/TomNicholas).

### Documentation

### Internal changes

- Added `virtualizarr.manifests.utils.manifest_chunk_shape`, the shape of the region that one chunk
  manifest entry locates (a shard, for sharded arrays), and used it in place of `ArrayV3Metadata.chunks`
  wherever that meaning was intended.
  By [Tom Nicholas](https://github.com/TomNicholas).


## v2.7.2 (5th August 2026)

Adds a `ZippedZarrParser` for virtualizing `.zarr.zip` archives without ever unzipping them, lazy support for xarray's `reindex`/`align`/`concat` over virtual arrays, and `nbytes_virtual` on `ManifestGroup`/`ManifestStore`. Also fixes a batch of `ZarrParser` chunk-key bugs (custom separators, S3 directory markers, Zarr V2 `dimension_separator="/"`), zero-length arrays in `ChunkManifest` and `HDF4Parser`, string-dtype fill values in the HDF5 parser, and big-endian structured dtypes in the bytes codec. The docs gain a *"Can my file format be virtualized?"* FAQ entry, illustrated by a diagram of how file formats relate to cloud object storage.

### New Features

- Added [ManifestGroup.nbytes_virtual][virtualizarr.manifests.ManifestGroup.nbytes_virtual] and
  [ManifestStore.nbytes_virtual][virtualizarr.manifests.ManifestStore.nbytes_virtual] — mirroring `ds.vz.nbytes`. Closes
  [#798](https://github.com/zarr-developers/VirtualiZarr/issues/798).
  By [Raphael Hagen](https://github.com/norlandrhagen).

- `ds.reindex`, `xr.align(join="outer")`, and `xr.concat` now work over virtual arrays and stay lazy, instead of
  being rejected as fancy indexing. `ManifestArray` handles xarray's alignment indexer at the array-protocol
  layer: each target chunk must be either entirely missing — emitted as a null-path manifest entry, which Zarr
  reads back as the array's `fill_value` — or a contiguous run exactly filling one source chunk, whose reference
  is reused. Anything else would require materializing chunks, and raises. Closes
  [#382](https://github.com/zarr-developers/VirtualiZarr/issues/382),
  [#882](https://github.com/zarr-developers/VirtualiZarr/issues/882) and
  [#883](https://github.com/zarr-developers/VirtualiZarr/issues/883).
  By [Sean Harkins](https://github.com/sharkinsspatial).

- Zipped Zarr stores (e.g. `.zarr.zip` files) can now be virtualized via the new
  [ZippedZarrParser][virtualizarr.parsers.ZippedZarrParser]. The archive's central directory is read with a
  handful of range requests and each chunk becomes a virtual reference to a byte range within
  the archive itself, so no unzipping is ever needed — at ingestion or read time. Supports Zarr
  V2 and V3, hierarchical groups, and remote archives on object storage; only archives with
  uncompressed (`STORED`) members are supported, which is the default for
  `zarr.storage.ZipStore`. Part of [#604](https://github.com/zarr-developers/VirtualiZarr/issues/604).
  By [Tom Nicholas](https://github.com/TomNicholas).

### Bug fixes

- Fix `ZarrParser` and `ZippedZarrParser` silently returning an **empty chunk manifest** for a Zarr V3 array
  whose `chunk_key_encoding` separator is `"."` (chunk keys like `air/c.0.0` rather than `air/c/0/0`), which
  made such an array read back as entirely fill-value with no error raised. The chunk key prefix was
  hardcoded to `air/c/`, which matches no such key. It is now derived from the array's separator, and
  `ZarrParser` lists the array's own directory rather than that prefix, since `obstore` matches a list prefix
  one whole path component at a time and so would match nothing at all for a prefix ending mid-component
  (`air/c.`). Closes [#1069](https://github.com/zarr-developers/VirtualiZarr/issues/1069).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Fix `ZarrParser` raising `ValueError: invalid literal for int()` when a store contains zero-byte
  "directory marker" objects, which are common on S3 (created by e.g. `aws s3 sync`, `s3fs`, or
  `boto3.put_object(Key=prefix + "/")`). `obstore` strips the trailing slash from such a key before it
  reaches the parser, so it could not be filtered out by its trailing slash and was instead parsed as a
  chunk coordinate. Rather than matching markers by name, only keys shaped like a genuine chunk key — a
  literal descendant of the array's chunks prefix with exactly one coordinate component per dimension —
  are now treated as chunks, which also covers markers for *nested* chunk subdirectories (e.g. `air/c/0/`
  alongside the chunk `air/c/0/0`).
  By [Sanjay Santhanam](https://github.com/Sanjays2402) and [Tom Nicholas](https://github.com/TomNicholas).
- Fix `ZarrParser` raising `ValueError: invalid literal for int()` for Zarr V2 stores written with
  `dimension_separator="/"` (chunk keys like `data/0/0`). The on-disk separator was hardcoded to
  `"."` for V2 instead of reading the array's `dimension_separator`.
  By [Tom Nicholas](https://github.com/TomNicholas).
- Fix `ChunkManifest.dict()` raising `ValueError: Iteration of zero-sized operands is not enabled` for a zero-length
  array (a chunk grid shape containing a `0`), which also broke `.keys()`/`.values()`/`.items()` and writing such a
  variable to Kerchunk references. A zero-length array legitimately has no chunks, so `dict()` now returns `{}`;
  `iter_refs()` had the same `np.nditer` problem and now yields nothing.
  By [Davis Bennett](https://github.com/d-v-b).
- Fix `HDF4Parser` raising `ValueError: Chunk size must be positive, got 0` with zarr >= 3.3.0 on files
  containing a zero-length variable — e.g. a MODIS fire-mask granule that detected no fires, whose `FP_*`
  fire-pixel variables all have shape `(0,)`. `HDF4Parser` no longer asks `kerchunk.hdf4` to round-trip its
  findings through a Zarr v2 group, building [ManifestArrays][virtualizarr.manifests.ManifestArray]
  directly from kerchunk's decoded HDF4 tags instead. All of the HDF4 decoding still comes from kerchunk.
  By [Tom Nicholas](https://github.com/TomNicholas).
- `HDF4Parser` no longer leaks a variable's chunk shape into its attributes as a spurious `chunks`
  attribute.
  By [Tom Nicholas](https://github.com/TomNicholas).
- Fix the bytes codec recording the wrong `endian` for a **big-endian structured dtype**, which made virtual
  references to big-endian record data (e.g. a FITS `BinTableHDU`) decode to silently wrong values. The byte order
  was read from `dtype.byteorder`, which numpy reports as `"|"` for any structured dtype whatever its fields hold,
  so such arrays fell through to the little-endian default; it is now read from the fields, looking through
  subarray and nested-struct fields and ignoring fields that carry no byte order (single-byte numbers, strings). A
  structured dtype whose fields mix byte orders now raises, since a Zarr V3 array has a single bytes codec and
  cannot express it.
  By [David Stuebe](https://github.com/emfdavid).
- Read the bytes codec's `endian` robustly across zarr versions when converting v3 metadata to v2. zarr's
  `BytesCodec.endian` was an `Endian` enum through 3.2.x and is a plain `str` on newer zarr (following zarr's
  enum-to-string-literal deprecation, zarr-developers/zarr-python#3968); `convert_v3_to_v2_metadata` read
  `endian.value`, which raises `AttributeError` on the plain string, so writing kerchunk references for
  big-endian data would break against newer zarr. The endianness is now normalized to a string either way.
  By [David Stuebe](https://github.com/emfdavid).
- `HDFParser` now handles a **string-dtype fill value** — an HDF5 dataset whose `fillvalue` is `bytes` or `str`
  previously raised rather than being virtualized. Variable-length string fill values are decoded to `str` to
  match the `VariableLengthUTF8` dtype the array is virtualized as, while fixed-length (`S`-kind) fill values are
  kept as raw bytes, since zarr handles that dtype natively. Closes
  [#878](https://github.com/zarr-developers/VirtualiZarr/issues/878).
  By [Sean Harkins](https://github.com/sharkinsspatial), [Aimee Barciauskas](https://github.com/abarciauskas-bgse)
  and [Max Jones](https://github.com/maxrjones).
- `HDFParser` now warns at parse time that a **variable-length string** variable cannot be read back through the
  resulting virtual store: such a dataset's chunks store references into the HDF5 global heap rather than the
  string data itself. Pass the variable to `drop_variables` to silence the warning. Both cset flavours of vlen
  string are treated alike; previously an ascii-cset one failed the whole file as an unsupported object dtype.
  By [Max Jones](https://github.com/maxrjones) and [Tom Nicholas](https://github.com/TomNicholas).

### Documentation

- Added a *"Can my file format be virtualized?"* FAQ entry, illustrated by a generated diagram of how file
  formats relate to cloud object storage — format-level suitability first, then the existing data-model
  constraints in *"Can my specific data be virtualized?"*.
  By [Tom Nicholas](https://github.com/TomNicholas).


## v2.7.1 (15th July 2026)

Adds a `nrefs` accessor for counting virtual chunk references, a `mode` parameter on `vz.to_icechunk` for controlling how a pre-existing group is handled, and an `HDF4Parser` for reading HDF4 files. Also fixes several scalar-array and Kerchunk-reference edge cases in the `ZarrParser`, `IcechunkParser`, and Kerchunk translator (including FITS structured dtypes), and fixes writing a virtual `DataTree` with `region`/`append_dim` into existing groups.

### New Features
- Added [VirtualiZarrDatasetAccessor.nrefs][virtualizarr.accessor.VirtualiZarrDatasetAccessor.nrefs] — a method that returns the total number of virtual chunk references in the dataset, ignoring non-virtual variables. Closes #573.
- `vds.vz.to_icechunk` and `vdt.vz.to_icechunk` now accept a `mode` parameter controlling how a pre-existing group at the target path is handled: `"w-"` (create, error if the group exists — the previous and still-default behaviour), `"w"` (overwrite existing contents), or `"a"` (open the existing group and add/update variables in it). `mode="a"` enables e.g. splitting a large virtual dataset across commits by variable. Closes #1001.
  By [Aaron Spring](https://github.com/aaronspring).
- HDF4 files can now be read as virtual datasets via the new `HDF4Parser`, which wraps `kerchunk.hdf4.HDF4ToZarr` (the same pattern as the `FITSParser`), installable with `pip install "virtualizarr[hdf4]"`. Closes [#216](https://github.com/zarr-developers/VirtualiZarr/issues/216).
  By [Tom Nicholas](https://github.com/TomNicholas).

### Breaking changes

### Bug fixes
- Fix parsing kerchunk references that use a **structured (record) dtype**, as produced for a FITS `BinTableHDU` (e.g. an SDSS spectrum). Such references round-trip the dtype through JSON as a list of `[name, format]` lists and encode the `fill_value` as base64 raw bytes; `from_kerchunk_refs` now coerces the field specs back to tuples before `np.dtype` and decodes the base64 `fill_value` into a structured scalar, instead of raising `TypeError`.
  By [David Stuebe](https://github.com/emfdavid).

- Writing a virtual `DataTree` with `region` or `append_dim` (forwarded to each node) previously always failed with `ContainsGroupError`, because every group was unconditionally created; the existing groups are now opened instead.
  By [Aaron Spring](https://github.com/aaronspring).
- Fix `ZarrParser` raising `ValueError: need a chunk grid shape if no chunks given` when a scalar array's chunk is uninitialized. Scalar variables that carry only attributes and hold no data — such as CF grid-mapping / CRS variables — have no chunk written to storage, so the `HEAD` request 404s. The empty manifest built for this case now passes its (empty) chunk grid shape, matching the non-scalar path.
  By [Tom Nicholas](https://github.com/TomNicholas).
- Fix `IcechunkParser` building a 1-d `(1,)` chunk manifest (keyed `"0"`) for scalar arrays instead of a 0-d manifest (keyed `""`) matching the array's `()` shape. The `grid_shape or (1,)` fallback coerced the empty (falsy) scalar grid shape to `(1,)`; reshaping to `grid_shape` directly produces the correct 0-d manifest, so scalar values (e.g. a data-bearing scalar, or a CF grid-mapping / CRS variable) round-trip correctly.
  By [Tom Nicholas](https://github.com/TomNicholas).
- Fix the Kerchunk reference translator mishandling a `compressor` given as a single codec-config dict (the standard Zarr v2 form, as emitted by `kerchunk.hdf4`), which previously raised `TypeError: Expected codec config to be a dict`. Also coerce a zero-length chunk edge to 1 so zero-length arrays translate to valid Zarr v3 metadata.
  By [Tom Nicholas](https://github.com/TomNicholas).

### Documentation

- Correct the GRIB bitmap section of the custom parsers explanation, which claimed VirtualiZarr had no GRIB parser. It now ships `GribberishParser`, whose registered zarr codec applies the bitmap while unpacking each message (masked points decode to `NaN`, and the array's `fill_value` is `NaN`), so no `_FillValue` attribute is needed.
  ([#1040](https://github.com/zarr-developers/VirtualiZarr/pull/1040)).
  By [Tom Nicholas](https://github.com/TomNicholas).

### Internal changes

- Bump the minimum supported `gribberish` to `>=1.3.0`. From that release the `GribberishParser` groups GRIB messages by level-type and step-type (like cfgrib), nesting variables under subgroups such as `/depth_bls/instant` rather than at the store root. The grib tests now open the source as a `DataTree` via `open_virtual_datatree` and assert against that grouped layout.
  By [Tom Nicholas](https://github.com/TomNicholas).

## v2.7.0 (25th June 2026)

Adds a `GribberishParser` for reading GRIB1/GRIB2 files as virtual datasets, a `ManifestArray.with_fill_value_only` constructor, and populates `ds.encoding["source"]` to mirror `xarray.open_dataset`. `ManifestArray` no longer advertises a `.chunks` attribute (a breaking change), which fixes a whole class of cryptic errors when xarray tried to load, compute, or compare virtual arrays. Also fixes the `ZarrParser` and `IcechunkParser` silently dropping arrays nested in subgroups, and bumps the minimum supported `zarr` to `>=3.1.6`. Documentation gains a new ["Validation and Cleaning"](../how_to/validation.md) guide on handling the messy inconsistencies typical of real-world datasets during virtual ingestion, plus a new GOES-16 ingestion example.

### New Features

- GRIB1/GRIB2 files can now be read as virtual datasets via the `GribberishParser` from the [gribberish](https://github.com/mpiannucci/gribberish) library (`>=1.0.0`), installable with `pip install "virtualizarr[grib]"`. Each GRIB message becomes one chunk, decoded on read through gribberish's registered zarr codec. Like the TIFF parser, the parser itself lives in the third-party package; VirtualiZarr just adds the optional dependency, docs, and tests.
  By [Tom Nicholas](https://github.com/TomNicholas).
- `ManifestArray.with_fill_value_only(fill_value)` — return a new `ManifestArray` with the same schema (shape, chunks, codecs, dimension names, attributes) as the original but with an empty chunk manifest and the given `fill_value`. Useful as a typed placeholder for a variable that is absent from one source but present in others.
  By [Tom Nicholas](https://github.com/TomNicholas).
- `open_virtual_dataset` and `open_virtual_datatree` now populate `ds.encoding["source"]` with the normalized source URI, mirroring [`xarray.open_dataset`][]'s behaviour. Parsers that have already set `encoding["source"]` are left untouched.
  By [Tom Nicholas](https://github.com/TomNicholas).

### Breaking changes

- `ManifestArray` no longer exposes a `.chunks` attribute; read the Zarr chunk shape from `ManifestArray.metadata.chunks` instead. Exposing `.chunks` made xarray's `is_chunked_array` duck-typing classify virtual arrays as dask-like *computable* chunked arrays, which routed every load/compute/coerce path through a chunk manager that does not exist for `ManifestArray` (raising the opaque `TypeError: Could not find a Chunk Manager which recognizes type ManifestArray`) and made `Dataset.chunks`/`Variable.chunksizes` report a malformed chunk structure for virtual datasets. `ManifestArray` is a virtual reference array, not a computable chunked array, so it no longer advertises itself as one.
  ([#1016](https://github.com/zarr-developers/VirtualiZarr/pull/1016)).
  By [Max Jones](https://github.com/maxrjones).

### Bug fixes

- Fix `IcechunkParser` only virtualizing the root group of an icechunk repository. `_construct_manifest_group` now recurses into subgroups (iterating `group_keys()`) and populates `ManifestGroup(groups=...)`, so hierarchical repositories are represented in full when parsing. Previously `parse_session` / `to_virtual_datatree` returned a root-only group — empty when no arrays live at the root.
  By [Ignacio Masari](https://github.com/ignaciomasari).
- Fix `ZarrParser` only virtualizing the root group of a Zarr store, silently dropping any arrays nested in subgroups. The parser now recurses into subgroups (matching the `IcechunkParser` and `HDFParser`), so hierarchical Zarr stores are represented in full.
  By [Tom Nicholas](https://github.com/TomNicholas).
- Handle chunk shapes larger than the array shape for variables along an unlimited dimension. HDF5 allocates a chunk sized for the full (unlimited) `maxshape` — e.g. a coordinate holding 5 values reports `chunks=(512,)` — which inhibited concatenation of the resulting virtual dataset. The `HDFParser` now trims the chunk shape down to the array shape (adjusting the manifest byte ranges accordingly) when it is safe to do so, i.e. the chunk is uncompressed and only its leading dimension is oversized. When trimming isn't possible (e.g. a compressed coordinate, as in the ERA5 archive), the variable is left untrimmed — it still reads and writes as virtual references correctly — and `to_virtual_dataset` now emits a warning naming the affected variable(s) and suggesting they be passed to `loadable_variables` so the dataset can be concatenated. Closes [#803](https://github.com/zarr-developers/VirtualiZarr/issues/803).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Eager attempts by xarray to load, compute, or coerce a virtual `ManifestArray` into memory now raise a clear `NotImplementedError` explaining that the array is virtual and pointing at `loadable_variables`, instead of the opaque `TypeError: Could not find a Chunk Manager which recognizes type ManifestArray`. As a consequence of `ManifestArray` no longer being misclassified as a computable chunked array, several operations that previously failed with that cryptic error now behave correctly: value comparisons during `xr.concat(..., compat="equals")` and `xr.merge(...)` use `ManifestArray`'s structural equality instead of trying to load (so a genuine mismatch raises a normal `MergeError` rather than crashing), and a failing `xr.testing.assert_identical(...)` reports a normal `AssertionError`. `Dataset.chunks`/`Variable.chunksizes` now correctly report no dask-style chunking for virtual variables rather than a malformed value. Closes [#114](https://github.com/zarr-developers/VirtualiZarr/issues/114), [#354](https://github.com/zarr-developers/VirtualiZarr/issues/354), [#382](https://github.com/zarr-developers/VirtualiZarr/issues/382).
  ([#1016](https://github.com/zarr-developers/VirtualiZarr/pull/1016)).
  By [Max Jones](https://github.com/maxrjones).

### Documentation

- New "Validation and Cleaning" how-to guide covering tips and best practices for handling the messy inconsistencies typical of real-world datasets during virtual ingestion.
  ([#1026](https://github.com/zarr-developers/VirtualiZarr/pull/1026)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Link the GOES-16 virtual Zarr blog post and add a GOES-16 ingestion notebook to the examples.
  ([#1012](https://github.com/zarr-developers/VirtualiZarr/pull/1012)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Document that virtual concatenation also requires homogeneous CF encoding (`scale_factor`/`add_offset`) across files — xarray's default attribute-merging silently drops mismatched values and produces incorrectly-decoded data on read. Added a new FAQ bullet and a warning admonition under "Combining virtual datasets" in the usage docs. See [#1004](https://github.com/zarr-developers/VirtualiZarr/issues/1004).
  ([#1006](https://github.com/zarr-developers/VirtualiZarr/pull/1006)).
  By [Tom Nicholas](https://github.com/TomNicholas).

### Internal changes

- Bump the minimum supported `zarr` to `>=3.1.6`. Earlier versions mis-strip keys when listing the contents of a nested group, silently dropping arrays whose names collide with others in the store ([zarr-python#3657](https://github.com/zarr-developers/zarr-python/issues/3657)); this would lose nested data when parsing hierarchical Zarr stores with the `ZarrParser`. The bug is fixed in zarr 3.1.6. The bump also lets the `tiff` and `grib` parsers (which required `zarr>=3.1.2` and `>=3.1.1` respectively) re-join the minimum-versions test environment.
  By [Tom Nicholas](https://github.com/TomNicholas).
- Factor the group-recursion logic shared by the `ZarrParser` and `IcechunkParser` into a single `construct_manifest_group_tree` helper in `virtualizarr.parsers.utils`, parameterized by a per-parser callback that builds a `ManifestArray` from an opened zarr array. Removes the duplicated open-group / filter / recurse / assemble code from both parsers.
  By [Tom Nicholas](https://github.com/TomNicholas).
- Speed up virtual chunk container validation when writing to Icechunk by passing the supported prefixes as a tuple to `str.startswith`, which runs the loop over prefixes in C rather than in a Python generator. The per-reference check is now ~2.6x faster in the common single-container case, which matters when writing manifests with millions of virtual references. The check is still a per-reference Python loop overall (see [icechunk#1167](https://github.com/earth-mover/icechunk/issues/1167) for pushing it down to Icechunk entirely).
  By [Tom Nicholas](https://github.com/TomNicholas).

## v2.6.2 (18th May 2026)

Adds an `IcechunkParser` for reading existing icechunk repositories as virtual datasets without copying data, chunk-aligned indexing on `ManifestArray` (so `xarray.Dataset.isel` works end-to-end on virtual datasets), and limited sub-chunk slicing for uncompressed arrays.

### New Features

- New `IcechunkParser` — opens an existing icechunk repository and converts it into a `ManifestStore` without copying data. Maps icechunk virtual refs straight through, exposes native (managed) chunks as VirtualiZarr virtual refs under `{native_chunks_prefix}/{chunk_id}`, and preserves inline chunks. Provides both the protocol-conformant `IcechunkParser()(url, registry)` entry point and an `IcechunkParser().parse_session(session, registry, ...)` escape hatch for callers that already have an open icechunk `Session`. Requires `icechunk >= 2.0.5`; the `[icechunk]` extra still pins `>=2.0.3` so writer-only users aren't forced to upgrade.
  ([#991](https://github.com/zarr-developers/VirtualiZarr/pull/991)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- `ManifestArray` now supports chunk-aligned integer and slice indexing along each axis, including multi-chunk slices, mixed integer + slice indexers, and selections that include a partial final chunk. Integer indexers drop the indexed axis (numpy / array-API semantics) and are legal only when `chunk_size == 1` along that axis; slice indexers preserve the axis. This makes `xarray.Dataset.isel` work end-to-end on virtual datasets for any chunk-aligned selection. Indexers that would split individual chunks raise a new `SubChunkIndexingError` (a `ValueError` subclass). Closes [#51](https://github.com/zarr-developers/VirtualiZarr/issues/51), supersedes [#499](https://github.com/zarr-developers/VirtualiZarr/pull/499).
  ([#994](https://github.com/zarr-developers/VirtualiZarr/pull/994)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Slicing along the largest-stride storage axis of an uncompressed `ManifestArray` can now sub-divide a chunk — the result is a new reference into the same source file with a bumped byte offset and a smaller length. Eligible codec stacks are `[BytesCodec]` (C-order) and `[TransposeCodec(...), BytesCodec]` (e.g. F-order). Useful for picking a single timestep from a multi-row chunk produced by, e.g., the netCDF3 parser, without rechunking. Limited to slices that fit within one source chunk. Addresses part of [#86](https://github.com/zarr-developers/VirtualiZarr/issues/86).
  ([#996](https://github.com/zarr-developers/VirtualiZarr/pull/996)).
  By [Tom Nicholas](https://github.com/TomNicholas).

### Bug fixes

- HDFParser now correctly parses datasets with either no fill value or a string dtype fill value.
  ([#988](https://github.com/zarr-developers/VirtualiZarr/pull/988)).
  By [Sean Harkins](https://github.com/sharkinsspatial) and [Aimee Barciauskas](https://github.com/abarciauskas-bgse).
- Fix `vds.vz.to_icechunk()` raising `IcechunkError("invalid zarr key format")` when the manifest contains inlined chunks. The icechunk writer now always emits `c/0/0/0`-form chunk keys regardless of the manifest's stored chunk-key separator. Mainly surfaces with `IcechunkParser` (icechunk inlines small chunks aggressively); existing parsers don't produce inlined chunks and aren't affected.
  ([#991](https://github.com/zarr-developers/VirtualiZarr/pull/991)).
  By [Tom Nicholas](https://github.com/TomNicholas).

### Documentation

- Add guidance on fill values and scale/offset to the custom parser docs.
  ([#974](https://github.com/zarr-developers/VirtualiZarr/pull/974)).
  By [Max Jones](https://github.com/maxrjones).
- Align all parser docstrings with `IcechunkParser` — promote per-parser docstrings to the class level so the rendered API reference is consistent across parsers.
  ([#999](https://github.com/zarr-developers/VirtualiZarr/pull/999)).
  By [Tom Nicholas](https://github.com/TomNicholas).

### Internal changes

- Mark `test_read_netcdf3` as also requiring `kerchunk`, since `NetCDF3Parser` lazily imports `kerchunk.netCDF3` and the test would otherwise raise `ModuleNotFoundError` in environments with scipy but not kerchunk.
  ([#998](https://github.com/zarr-developers/VirtualiZarr/pull/998)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Move dev-version git sources out of the pixi workspace (`pyproject.toml`'s `upstream` dependency group) into `ci/upstream-overrides.txt`, applied as a pip overlay in the Upstream CI job. Stops every pixi solve (docs, minimum-versions, etc.) from having to build wheels for those packages, which was causing intermittent SIGSEGV / `ETXTBSY` failures on memory-constrained CI runners. Closes [#995](https://github.com/zarr-developers/VirtualiZarr/issues/995).
  ([#997](https://github.com/zarr-developers/VirtualiZarr/pull/997)).
  By [Tom Nicholas](https://github.com/TomNicholas).

## v2.6.1 (3rd May 2026)

Adds end-to-end support for inlined chunk references in `ChunkManifest` (read via Kerchunk parsers, write via Kerchunk and Icechunk writers), plus Zarr-Python 3.2.0 compatibility and several bug fixes.

### New Features

- `ChunkManifest` can now hold inlined chunks — raw chunk bytes carried directly in memory rather than as references to external files. Intended for parser authors (e.g., loading Kerchunk references with inlined data); not exposed via `loadable_variables`.
  ([#938](https://github.com/zarr-developers/VirtualiZarr/pull/938)).
  By [Max Jones](https://github.com/maxrjones) and [Tom Nicholas](https://github.com/TomNicholas).
- `KerchunkJSONParser` and `KerchunkParquetParser` now parse inline chunk data (both raw-string and `base64:`-prefixed forms) into inlined `ChunkManifest` entries, instead of raising `NotImplementedError`. Fixes the read side of [#489](https://github.com/zarr-developers/VirtualiZarr/issues/489).
  ([#979](https://github.com/zarr-developers/VirtualiZarr/pull/979)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- The kerchunk writer now serializes inlined `ChunkManifest` entries as kerchunk's `base64:`-prefixed inline form, rather than emitting broken `["__inlined__", 0, length]` triples. Together with the read-side support added in #979, this means a virtual dataset with inlined chunks can be round-tripped through both `to_kerchunk(format="json"/"parquet")` and the corresponding `KerchunkJSONParser`/`KerchunkParquetParser`.
  ([#980](https://github.com/zarr-developers/VirtualiZarr/pull/980)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- The icechunk writer now handles `ChunkManifest` entries containing inlined chunk data. For arrays with no inlined chunks the existing fast bulk `set_virtual_refs_arr` path is unchanged; otherwise inlined positions are sent to icechunk as empty (missing) virtual refs and the inlined bytes are written separately as managed chunks. A virtual dataset with inlined chunks can now be `to_icechunk`'d and re-opened via `xr.open_zarr` without data loss.
  ([#981](https://github.com/zarr-developers/VirtualiZarr/pull/981)).
  By [Tom Nicholas](https://github.com/TomNicholas).

### Bug fixes

- Fix `KerchunkParser` rejecting cloud URI roots (e.g. `s3://bucket`) in `fs_root`.
  ([#976](https://github.com/zarr-developers/VirtualiZarr/pull/976)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Fix `HDFParser` failing on HDF5 datasets with a zero-length dimension under `zarr-python >= 3.2.0`, which forbids zero-length chunk dimensions. Chunk dimensions are now clamped to a minimum of 1 when falling back from dataset shape.
  ([#977](https://github.com/zarr-developers/VirtualiZarr/pull/977)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Fix `KerchunkParser` mangling scheme-only `fs_root` values like `s3://` into `s3:/key` when joining paths.
  ([#984](https://github.com/zarr-developers/VirtualiZarr/pull/984)).
  By [Tom Nicholas](https://github.com/TomNicholas).

### Documentation

- Expand `ChunkManifest` documentation with detail on construction and the `shape` argument.
  ([#961](https://github.com/zarr-developers/VirtualiZarr/pull/961)).
  By [Tyler Anderson](https://github.com/tylanderson).

### Internal changes

- Add compatibility with Zarr-Python 3.2.0.
  ([#957](https://github.com/zarr-developers/VirtualiZarr/pull/957)).
  By [Max Jones](https://github.com/maxrjones).
- Update typing for internal changes in Zarr-Python 3.2.0.
  ([#985](https://github.com/zarr-developers/VirtualiZarr/pull/985)).
  By [Max Jones](https://github.com/maxrjones).

## v2.6.0 (16th April 2026)

Now requires icechunk 2.x, enabling a ~3x performance improvement for writing virtual references. Also drops support for Python 3.11.

### New Features

### Breaking changes

- Now requires icechunk >= 2.0.3.
  ([#967](https://github.com/zarr-developers/VirtualiZarr/pull/967)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Dropped support for Python 3.11. Python 3.12+ is now required, matching icechunk 2.x.
  ([#969](https://github.com/zarr-developers/VirtualiZarr/pull/969)).
  By [Tom Nicholas](https://github.com/TomNicholas).

### Bug fixes

- Fix scalar variable manifests getting shape `(1,)` instead of `()` from kerchunk references.
  ([#965](https://github.com/zarr-developers/VirtualiZarr/pull/965)).
  By [Tom Nicholas](https://github.com/TomNicholas).

### Documentation

### Internal changes

- Use `set_virtual_refs_arr` for ~3x faster virtual ref writing to icechunk.
  ([#967](https://github.com/zarr-developers/VirtualiZarr/pull/967)).
  By [Tom Nicholas](https://github.com/TomNicholas).

## v2.5.1 (9th April 2026)

Adds support for sharded Zarr V3 arrays, and includes several other bug fixes.

### New Features

- Support for sharded Zarr V3 arrays in `ZarrParser` and icechunk writer.
  ([#946](https://github.com/zarr-developers/VirtualiZarr/pull/946),
  [#952](https://github.com/zarr-developers/VirtualiZarr/pull/952)).
  By [Tom Nicholas](https://github.com/TomNicholas).

### Breaking changes

### Bug fixes
- Fix handling of scalar Zarr V3 arrays with `None` `dimension_names`.
  ([#897](https://github.com/zarr-developers/VirtualiZarr/pull/897)).
  By [Lars Buntemeyer](https://github.com/larsbuntemeyer).
- Fix allowing Azure URLs.
  ([#943](https://github.com/zarr-developers/VirtualiZarr/pull/943)).
  By [Max Jones](https://github.com/maxrjones).
- Add h5py import for dimension variable handling.
  ([#955](https://github.com/zarr-developers/VirtualiZarr/pull/955)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Fix mypy error in `FITSParser` for optional `reader_options`.
  ([#959](https://github.com/zarr-developers/VirtualiZarr/pull/959)).
  By [Tom Nicholas](https://github.com/TomNicholas).

### Documentation

- Fix note markdown in developer docs.
  ([#948](https://github.com/zarr-developers/VirtualiZarr/pull/948)).
  By [Aimee Barciauskas](https://github.com/abarciauskas-bgse).

### Internal changes

- Add iteration helpers to `ChunkManifest`.
  ([#939](https://github.com/zarr-developers/VirtualiZarr/pull/939)).
  By [Max Jones](https://github.com/maxrjones).
- Fix `simple_netcdf4` test fixture to explicitly use netcdf4 engine.
  ([#958](https://github.com/zarr-developers/VirtualiZarr/pull/958)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Fix flaky region test dimension ordering.
  ([#960](https://github.com/zarr-developers/VirtualiZarr/pull/960)).
  By [Tom Nicholas](https://github.com/TomNicholas).

## v2.5.0 (23rd March 2026)

Brings `region`-writing support in `.to_icechunk()`, a `ZarrParser` with orders of magnitude better performance, more FAQ docs, and various bugfixes.

### New Features

- Added `region` parameter to `to_icechunk()`.
  ([#873](https://github.com/zarr-developers/VirtualiZarr/pull/873)).
  By [Vladislav Wohlrath](https://github.com/vladidobro).
- Support configurable chunk separator.
  ([#917](https://github.com/zarr-developers/VirtualiZarr/pull/917)).
  By [Max Jones](https://github.com/maxrjones).
- Improved `ZarrParser` performance enormously by using obstore to list chunks in a directory instead of getting all their sizes individually.
  ([#892](https://github.com/zarr-developers/VirtualiZarr/pull/892)).
  By [Raphael Hagen](https://github.com/norlandrhagen).

### Breaking changes

- Minimum required version of `obspec_utils` is now `0.9.0`.

### Bug fixes

- Fix setting `fill_value` for Zarr V2 arrays if data type is a subtype of integer or float.
  ([#845](https://github.com/zarr-developers/VirtualiZarr/pull/845)).
  By [Hauke Schulz](https://github.com/observingClouds).
- Fix reading kerchunk parquet references with sparse arrays (missing chunks represented as NULL).
  ([#864](https://github.com/zarr-developers/VirtualiZarr/pull/864)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Raise clearer error when kerchunk references have malformed codec specifications.
  ([#864](https://github.com/zarr-developers/VirtualiZarr/pull/864)).
- Fix warnings caused by outdated imports from `obspec_utils` ([#863](https://github.com/zarr-developers/VirtualiZarr/pull/863)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Allow `ZarrParser` to work from inside a running event loop (e.g. inside a Jupyter Notebook) ([#900](https://github.com/zarr-developers/VirtualiZarr/pull/900))
  By [Julius Busecke](https://github.com/jbusecke).
- Fix Lithops executor to allow use of `functools.partial`, and update
  `get_executor` function to ensure `ProcessPoolExecutor` uses `"forkserver"`
  mode on platforms that default to `"fork"`
  ([#899](https://github.com/zarr-developers/VirtualiZarr/pull/899)). By [Chuck
  Daniels](https://github.com/chuckwondo).
- Fix `ZarrParser` not using the store-relative path when the zarr store is nested inside the object store root
  ([#913](https://github.com/zarr-developers/VirtualiZarr/pull/913)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Fix `ZarrParser` not correctly parsing scalar variables from v2 native zarr stores ([#936](https://github.com/zarr-developers/VirtualiZarr/pull/936)).
  By [Julius Busecke](https://github.com/jbusecke)
- Fix dmrpp error handling ([#880](https://github.com/zarr-developers/VirtualiZarr/pull/880)).
  By [Luis López](https://github.com/betolink).
- Fix error when running with Zarr-Python 3.1.0 ([#868](https://github.com/zarr-developers/VirtualiZarr/pull/868)).
  By [Rajat Shinde](https://github.com/omshinde).
- Fix coordinate name issue ([#924](https://github.com/zarr-developers/VirtualiZarr/pull/924)).
  By [UserNobody14](https://github.com/UserNobody14).
- Fix `ZarrParser` to use public attribute instead of private one ([#916](https://github.com/zarr-developers/VirtualiZarr/pull/916)).
  By [Max Jones](https://github.com/maxrjones).

### Documentation

- Added FAQ answer comparing the Kerchunk and Icechunk serialization formats. ([#818](https://github.com/zarr-developers/VirtualiZarr/pull/818)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- FAQ answer on "why still write native zarr?" ([#918](https://github.com/zarr-developers/VirtualiZarr/pull/918)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Updated FAQ regarding virtualizing existing Zarr V2 data ([#893](https://github.com/zarr-developers/VirtualiZarr/pull/893)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- R2 docs ([#937](https://github.com/zarr-developers/VirtualiZarr/pull/937)).
  By [Tom Nicholas](https://github.com/TomNicholas).

### Internal changes

- Inlined `virtualizarr.writers.icechunk.generate_chunk_key` in `virtualizarr.writers.icechunk.write_manifest_virtual_refs`, and deleted the original function.
  ([#873](https://github.com/zarr-developers/VirtualiZarr/pull/873)).
  By [Vladislav Wohlrath](https://github.com/vladidobro).
- Skip unnecessary re-validation of already-validated paths during manifest concatenation([#910](https://github.com/zarr-developers/VirtualiZarr/pull/910)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Completely rewrote the `ZarrParser` to use numpy string arrays for efficiency ([#927](https://github.com/zarr-developers/VirtualiZarr/pull/927)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Testing across all supported python versions ([#932](https://github.com/zarr-developers/VirtualiZarr/pull/932)).
  By [Julius Busecke](https://github.com/jbusecke)
- Compile regular expressions for improved performance ([#909](https://github.com/zarr-developers/VirtualiZarr/pull/909)).
  By [Chuck Daniels](https://github.com/chuckwondo).

## v2.4.0 (24th January 2026)

This release moves the `ObjectStoreRegistry` to a separate package `obspec_utils`, and provides a way to customize how files are read, which can easily allow `open_virtual_dataset` to run over ~5x faster.

### New Features

- Added `reader_factory` parameter to `HDFParser` to allow customizing how files are read
  ([#844](https://github.com/zarr-developers/VirtualiZarr/pull/844)).
  By [Max Jones](https://github.com/maxrjones).

### Breaking changes

- Move ObjectStoreRegistry and Reader functionality to obspec_utils
  ([#844](https://github.com/zarr-developers/VirtualiZarr/pull/844)).
  By [Max Jones](https://github.com/maxrjones).

  - `ObjectStoreRegistry` has moved from `virtualizarr.registry` to `obspec_utils.registry`. The old import path still works but emits a `DeprecationWarning` and will be removed in a future release.
  - `ObstoreReader` has been removed from `virtualizarr.utils`. This should not break user's code, as it was not part of the public/documented API. See [obspec_utils](https://obspec-utils.readthedocs.io/en/latest/api/obspec/) for public file handlers.
  - Added `obspec_utils>=0.7.0` as a required dependency. This package provides the `ObjectStoreRegistry` that was previously part of VirtualiZarr.
  - Minimum required version of `obstore` is now `0.7.0` (previously `0.5.1`). This was the first release to implement obspec protocols.

### Documentation

- Added example of virtualizing GOES using caching and request splitting ([#855](https://github.com/zarr-developers/VirtualiZarr/pull/855)).
  By [Max Jones](https://github.com/maxrjones).
- Updated kerchunk comparison in FAQ ([#856](https://github.com/zarr-developers/VirtualiZarr/pull/856)).
  By [Tom Nicholas](https://github.com/TomNicholas).

## v2.3.0 (20th January 2026)

### New Features

- Implement `open_virtual_datatree`.
  ([838](https://github.com/zarr-developers/VirtualiZarr/pull/838)).
  By [Max Jones](https://github.com/maxrjones).
- Set `supports_consolidated_metadata` property on `ManifestStore` to `False`.
  ([809](https://github.com/zarr-developers/VirtualiZarr/pull/809)).
  By [Julia Signell](https://github.com/jsignell).

### Internal changes

- Remove the undocumented/unfunctional wrapper of Kerchunk's TIFF parser.
  ([849](https://github.com/zarr-developers/VirtualiZarr/pull/849)).
  By [Max Jones](https://github.com/maxrjones).

## v2.2.1 (17th November 2025)

### Bug fixes

- Allow storing scalar arrays under 'c' key. ([#836](https://github.com/zarr-developers/VirtualiZarr/pull/836)).
  By [Max Jones](https://github.com/maxrjones)
- Improve ManifestStore.list_dir for arrays and nested groups. ([#837](https://github.com/zarr-developers/VirtualiZarr/pull/837))
  By [Max Jones](https://github.com/maxrjones)

## v2.2.0 (12th November 2025)

### New Features

- Allow nested-groups inside `ManifestStore` and `ManifestGroup` objects and update `HDFParser` to be able to create nested `zarr.Group` objects.
  ([#790](https://github.com/zarr-developers/VirtualiZarr/pull/790)).
  By [Ilan Gold](https://github.com/ilan-gold)
- `ZarrParser` now handles Zarr V2 and V3 array parsing.
  ([#822](https://github.com/zarr-developers/VirtualiZarr/pull/822)).
  By [Neil Schroeder](https://github.com/neilSchroeder)
- Add Virtual TIFF as an optional dependency for TIFF parsing.
  ([#810](https://github.com/zarr-developers/VirtualiZarr/pull/810))
  By [Max Jones](https://github.com/maxrjones)

### Breaking changes

### Bug fixes

- `ZarrParser` no longer uses `ZARR_DEFAULT_FILL_VALUE` lookup to infer missing `fill_value`.
  ([#812](https://github.com/zarr-developers/VirtualiZarr/pull/812)).
  By [Raphael Hagen](https://github.com/norlandrhagen).
- Return None for Zarr V2/consolidated metadata requests.
  ([#827](https://github.com/zarr-developers/VirtualiZarr/pull/827)).
  By [Max Jones](https://github.com/maxrjones)
- Raise informative error on Zarr V2 parsing with Zarr-Python<3.1.3
  ([#829](https://github.com/zarr-developers/VirtualiZarr/pull/829)).
  By [Max Jones](https://github.com/maxrjones).
- Revert "Remove unnecessary dtype conversion in icechunk writer"
  ([#805](https://github.com/zarr-developers/VirtualiZarr/pull/805)).
  By [Tom Nicholas](https://github.com/TomNicholas).

### Documentation

### Internal changes

## v2.1.2 (3rd September 2025)

Patch release with minor bug fixes for the DMRPParser and Icechunk writing behavior.

### Bug fixes

- Enable `DMRPParser` to process scalar, dimensionless variables that lack chunks are present.
  ([#666](https://github.com/zarr-developers/VirtualiZarr/pull/757)).
  By [Miguel Jimenez-Urias](https://github.com/Mikejmnez).
- Enable `DMRPParser` to parse flattened dmrpp metadata reference files, which contain container attributes.
  ([#581](https://github.com/zarr-developers/VirtualiZarr/pull/757)).
  By [Miguel Jimenez-Urias](https://github.com/Mikejmnez).
- Support dtypes without an endianness ([#787](https://github.com/zarr-developers/VirtualiZarr/pull/787)). By [Justus Magin](https://github.com/keewis).

### Internal changes

- Change default Icechunk writing behavior to not validate or write "empty" chunks ([#791](https://github.com/zarr-developers/VirtualiZarr/pull/791)). By [Sean Harkins](https://github.com/sharkinsspatial).

## v2.1.1 (14th August 2025)

Extremely minor release to ensure compatibility with the soon-to-be released version of xarray (likely named v2025.07.2).

### Bug fixes

- Adjust for minor upcoming change in private xarray API `xarray.structure.combine._nested_combine`.
  ([#779](https://github.com/zarr-developers/VirtualiZarr/pull/779)).
  By [Tom Nicholas](https://github.com/TomNicholas).

## v2.1.0 (14th August 2025)

This release fixes a number of important bugs that could silently lead to referenced data being read back incorrectly.
In particular, note that writing virtual chunks to Icechunk now requires that all virtual chunk containers are set correctly by default.
It also unpins our dependency on xarray, so that VirtualiZarr is compatible with the latest released version of Xarray.
Please upgrade!

### New Features

- Expose `validate_containers` kwarg in `.to_icechunk`, allowing it to be set to `False` ([#567](https://github.com/zarr-developers/VirtualiZarr/pull/567), [#774](https://github.com/zarr-developers/VirtualiZarr/pull/774)).
  By [Tom Nicholas](https://github.com/TomNicholas).

### Breaking changes

- Writing to Icechunk now requires that virtual chunk containers are set correctly for all virtual references by default.
  ([#774](https://github.com/zarr-developers/VirtualiZarr/pull/774)).
  This change is needed because otherwise it can lead to situations in which attempting to read data back returns fill values instead of real data, silently! (See [#763](https://github.com/zarr-developers/VirtualiZarr/pull/763))
  By [Tom Nicholas](https://github.com/TomNicholas).
- Update minimum required version of Icechunk to `v1.1.2` [#774](https://github.com/zarr-developers/VirtualiZarr/pull/774). By [Tom Nicholas](https://github.com/TomNicholas).
- Unpin dependency on xarray, by adjusting our tests to pass despite minor changes to the bytes of netCDF files written between versions of xarray [#774](https://github.com/zarr-developers/VirtualiZarr/pull/774)).
  By [Max Jones](https://github.com/maxrjones) and [Tom Nicholas](https://github.com/TomNicholas).

### Bug fixes

- Fixed bug where VirtualiZarr was incorrectly failing to raise if virtual chunk containers with correct prefixes were not set for every virtual reference ([#774](https://github.com/zarr-developers/VirtualiZarr/pull/774)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Fix handling of big-endian data in Icechunk by making sure that non-default zarr serializers are included in the zarr array metadata [#766](https://github.com/zarr-developers/VirtualiZarr/issues/766).
  By [Max Jones](https://github.com/maxrjones)
- Fix handling of big-endian data in Kerchunk references [#769](https://github.com/zarr-developers/VirtualiZarr/issues/769).
  By [Max Jones](https://github.com/maxrjones)

### Documentation

- Updated Icechunk examples now that virtual chunk containers are required by default ([#774](https://github.com/zarr-developers/VirtualiZarr/pull/774)).
  By [Tom Nicholas](https://github.com/TomNicholas).

### Internal changes

- `extract_codecs` function inside `convert_to_codec_pipeline` now raises if it encounters a codec which does not inherit from the correct `zarr.abc.codec` base classes. ([#775](https://github.com/zarr-developers/VirtualiZarr/pull/775)).
  By [Tom Nicholas](https://github.com/TomNicholas).

## v2.0.1 (30th July 2025)

Minor release to ensure compatibility with incoming changes to Icechunk.

### Bug fixes

- Fixed bug caused by writing empty virtual chunks to Icechunk ([#745](https://github.com/zarr-developers/VirtualiZarr/pull/745)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Rewrote the internals of `ManifestArray.__getitem__` to ensure it actually obeys the array API standard under myriad edge cases ([#734](https://github.com/zarr-developers/VirtualiZarr/pull/734)).
  By [Tom Nicholas](https://github.com/TomNicholas).

### Documentation

- Added recommendation to use `icechunk.Repository.save_config()` to persist `icechunk.VirtualChunkContainer`s ([#746](https://github.com/zarr-developers/VirtualiZarr/pull/746)).
  By [Tom Nicholas](https://github.com/TomNicholas).

## v2.0.0 (21st July 2025)

### New Features

- Added a pluggable system of "parsers" for generating virtual references from different filetypes. These follow the [`virtualizarr.parsers.typing.Parser`][] typing protocol, and return [`ManifestStore`][virtualizarr.manifests.ManifestStore] objects wrapping obstore stores.
  ([#498](https://github.com/zarr-developers/VirtualiZarr/issues/498), [#601](https://github.com/zarr-developers/VirtualiZarr/pull/601))
- Added a [Zarr parser][virtualizarr.parsers.ZarrParser] that allows opening Zarr V3 stores as virtual datasets.
  ([#271](https://github.com/zarr-developers/VirtualiZarr/pull/271)) By [Raphael Hagen](https://github.com/norlandrhagen).
- Added [`ManifestStore`][virtualizarr.manifests.ManifestStore] for loading data from ManifestArrays by ([#490](https://github.com/zarr-developers/VirtualiZarr/pull/490))
  By [Max Jones](https://github.com/maxrjones).
- Added [`ManifestStore.to_virtual_dataset()`][virtualizarr.manifests.ManifestStore.to_virtual_dataset] method ([#522](https://github.com/zarr-developers/VirtualiZarr/pull/522)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Added [`open_virtual_mfdataset`][virtualizarr.open_virtual_mfdataset] function ([#345](https://github.com/zarr-developers/VirtualiZarr/issues/345), [#349](https://github.com/zarr-developers/VirtualiZarr/pull/349)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Added `datatree_to_icechunk` function for writing an `xarray.DataTree` to
  an Icechunk store ([#244](https://github.com/zarr-developers/VirtualiZarr/issues/244)). By [Chuck Daniels](https://github.com/chuckwondo).
- Added a `.vz` custom accessor to `xarray.DataTree`, exposing the method
  `xarray.DataTree.vz.to_icechunk()` for writing an `xarray.DataTree`
  to an Icechunk store ([#244](https://github.com/zarr-developers/VirtualiZarr/issues/244)). By
  [Chuck Daniels](https://github.com/chuckwondo).
- Added a warning if you attempt to write an entirely non-virtual dataset to a virtual references format ([#657](https://github.com/zarr-developers/VirtualiZarr/pull/657)).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Support big-endian data via zarr-python 3.0.9 and zarr v3's new data types system ([#618](https://github.com/zarr-developers/VirtualiZarr/issues/618), [#677](https://github.com/zarr-developers/VirtualiZarr/issues/677)). By [Max Jones](https://github.com/maxrjones) and [Tom Nicholas](https://github.com/TomNicholas).
- Added a V1 -> V2 usage migration guide [#637](https://github.com/zarr-developers/VirtualiZarr/issues/637). By [Raphael Hagen](https://github.com/norlandrhagen).

### Breaking changes

- As [`virtualizarr.open_virtual_dataset`][] now uses parsers, it's API has changed. [#601](https://github.com/zarr-developers/VirtualiZarr/pull/601)) See the [migration-guide](../migration_guide.md) for more details.
- The recommended virtualizarr Xarray accessor name is `vz` rather than `virtualize`.
- Which variables are loadable by default has changed. The behaviour is now to make loadable by default the
  same variables which `xarray.open_dataset` would create indexes for: i.e. one-dimensional coordinate variables whose
  name matches the name of their only dimension (also known as "dimension coordinates").
  Pandas indexes will also now be created by default for these loadable variables.
  This is intended to provide a more friendly default, as often you will want these small variables to be loaded
  (or "inlined", for efficiency of storage in icechunk/kerchunk), and you will also want to have in-memory indexes for these variables
  (to allow `xarray.combine_by_coords` to sort using them).
  The old behaviour is equivalent to passing `loadable_variables=[]` and `indexes={}`.
  ([#335](https://github.com/zarr-developers/VirtualiZarr/issues/335), [#477](https://github.com/zarr-developers/VirtualiZarr/pull/477)) by [Tom Nicholas](https://github.com/TomNicholas).
- Moved `ChunkManifest`, `ManifestArray` etc. to be behind a dedicated `.manifests` namespace. ([#620](https://github.com/zarr-developers/VirtualiZarr/issues/620), [#624](https://github.com/zarr-developers/VirtualiZarr/pull/624))
  By [Tom Nicholas](https://github.com/TomNicholas).
- Now by default when writing virtual chunks to Icechunk, the `last_updated_time` for the chunk will be set to the current time. This helps protect users against reading from stale or overwritten chunks stored in Icechunk, by default.
  ([#436](https://github.com/zarr-developers/VirtualiZarr/issues/436), [#480](https://github.com/zarr-developers/VirtualiZarr/pull/480)) by [Tom Nicholas](https://github.com/TomNicholas).
- Minimum supported version of Icechunk is now `v1.0`
- Minimum supported version of Zarr is now `v3.1.0`
- Xarray is pinned to `v2025.6.0`. We expect to loosen the upper bound shortly.

### Bug fixes

- Fixed bug causing ManifestArrays to compare as not equal when they were actually identical ([#501](https://github.com/zarr-developers/VirtualiZarr/issues/501), [#502](https://github.com/zarr-developers/VirtualiZarr/pull/502))
  By [Tom Nicholas](https://github.com/TomNicholas).
- Fixed bug causing coordinates to be demoted to data variables when writing to Icechunk ([#574](https://github.com/zarr-developers/VirtualiZarr/issues/574), [#588](https://github.com/zarr-developers/VirtualiZarr/pull/588))
  By [Tom Nicholas](https://github.com/TomNicholas).
- Removed checks forbidding paths in virtual references without file suffixes ([#659](https://github.com/zarr-developers/VirtualiZarr/pull/659))
  By [Tom Nicholas](https://github.com/TomNicholas).
- Fixed bug when indexing a scalar ManifestArray with an ellipsis([#596](https://github.com/zarr-developers/VirtualiZarr/issues/596), [#641](https://github.com/zarr-developers/VirtualiZarr/pull/641))
  By [Max Jones](https://github.com/maxrjones) and [Tom Nicholas](https://github.com/TomNicholas).

### Documentation

- Added more detail to error messages when an indexer of ManifestArray is invalid ([#630](https://github.com/zarr-developers/VirtualiZarr/issues/630), [#635](https://github.com/zarr-developers/VirtualiZarr/pull/635)). By [Danny Kaufman](https://github.com/danielfromearth/).
- Added new docs page on how to write a custom parser for bespoke file formats ([#452](https://github.com/zarr-developers/VirtualiZarr/issues/452), [#580](https://github.com/zarr-developers/VirtualiZarr/pull/580))
  By [Tom Nicholas](https://github.com/TomNicholas).
- Added new docs page on how to scale VirtualiZarr effectively[#590](https://github.com/zarr-developers/VirtualiZarr/issues/590).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Documented the new [`virtualizarr.open_virtual_mfdataset`] function [#590](https://github.com/zarr-developers/VirtualiZarr/issues/590).
  By [Tom Nicholas](https://github.com/TomNicholas).
- Added MUR SST virtual and zarr icechunk store generation using lithops example.
  ([#475](https://github.com/zarr-developers/VirtualiZarr/pull/475)) by [Aimee Barciauskas](https://github.com/abarciauskas-bgse).
- Added FAQ answer about what data can be virtualized ([#430](https://github.com/zarr-developers/VirtualiZarr/issues/430), [#532](https://github.com/zarr-developers/VirtualiZarr/pull/532))
  By [Tom Nicholas](https://github.com/TomNicholas).
- Switched docs build to use mkdocs-material instead of sphinx ([#615](https://github.com/zarr-developers/VirtualiZarr/pull/615))
  By [Max Jones](https://github.com/maxrjones).
- Moved examples into a `V1/` directory and adds notes that examples use the VirtualiZarr V1 syntax [#644](https://github.com/zarr-developers/VirtualiZarr/issues/644). By [Raphael Hagen](https://github.com/norlandrhagen).

### Internal Changes

- `ManifestArrays` now internally use [zarr.core.metadata.v3.ArrayV3Metadata](https://github.com/zarr-developers/zarr-python/blob/v3.0.2/src/zarr/core/metadata/v3.py). This replaces the `ZArray` class that was previously used to store metadata about manifest arrays. ([#429](https://github.com/zarr-developers/VirtualiZarr/pull/429)) By [Aimee Barciauskas](https://github.com/abarciauskas-bgse). Notable internal changes:
  - Make zarr-python a required dependency with a minimum version `>=3.0.2`.
  - Specify a minimum numcodecs version of `>=0.15.1`.
  - When creating a `ManifestArray`, the `metadata` property should be an `zarr.core.metadata.v3.ArrayV3Metadata` object. There is a helper function `create_v3_array_metadata` which should be used, as it has some useful defaults and includes `convert_to_codec_pipeline` (see next bullet).
  - The function `convert_to_codec_pipeline` ensures the codec pipeline passed to `ArrayV3Metadata` has valid codecs in the expected order (`ArrayArrayCodec`s, `ArrayBytesCodec`, `BytesBytesCodec`s) and includes the required `ArrayBytesCodec` using the default for the data type.
    - Note: `convert_to_codec_pipeline` uses the zarr-python function `get_codec_class` to convert codec configurations (i.e. `dict`s with a name and configuration key, see [parse_named_configuration](https://github.com/zarr-developers/zarr-python/blob/v3.0.2/src/zarr/core/common.py#L116-L130)) to valid Zarr V3 codec classes.
  - Parser changes are minimal.
  - Writer changes:
    - Kerchunk uses Zarr version format 2 so we convert `ArrayV3Metadata` to `ArrayV2Metadata` using the `convert_v3_to_v2_metadata` function. This means the `to_kerchunk_json` function is now a bit more complex because we're converting `ArrayV2Metadata` filters and compressor to serializable objects.
  - zarr-python 3.0 does not yet support the big endian data type. This means that FITS and NetCDF-3 are not currently supported ([zarr-python issue #2324](https://github.com/zarr-developers/zarr-python/issues/2324)).
  - zarr-python 3.0 does not yet support datetime and timedelta data types ([zarr-python issue #2616](https://github.com/zarr-developers/zarr-python/issues/2616)).
- The continuous integration workflows and developer environment now use [pixi](https://pixi.sh/latest/) ([#407](https://github.com/zarr-developers/VirtualiZarr/pull/407)).
- Added `loadable_variables` kwarg to `ManifestStore.to_virtual_dataset`.
  ([#543](https://github.com/zarr-developers/VirtualiZarr/pull/543)) By [Tom Nicholas](https://github.com/TomNicholas).
- Ensure that the `KerchunkJSONParser` can be used to parse in-memory kerchunk dictionaries using `obstore.store.MemoryStore`.
  ([#631](https://github.com/zarr-developers/VirtualiZarr/pull/631)) By [Tom Nicholas](https://github.com/TomNicholas).
- Move the `virtualizarr.translators.kerchunk` module to `virtualizarr.parsers.kerchunk.translator`, to better indicate that it is private. Also refactor the two kerchunk readers into one module.
  ([#633](https://github.com/zarr-developers/VirtualiZarr/pull/633)) By [Tom Nicholas](https://github.com/TomNicholas).

## v1.3.2 (3rd Mar 2025)

Small release which fixes a problem causing the docs to be out of date, fixes some issues in the tests with unclosed file handles, but also increases the performance of writing large numbers of virtual references to Icechunk!

### New Features

### Breaking changes

- Minimum supported version of Icechunk is now `v0.2.4` ([#462](https://github.com/zarr-developers/VirtualiZarr/pull/462))
  By [Tom Nicholas](https://github.com/TomNicholas).

### Deprecations

### Bug fixes

### Documentation

### Internal Changes

- Updates `store.set_virtual_ref` to `store.set_virtual_refs` in `write_manifest_virtual_refs` ([#443](https://github.com/zarr-developers/VirtualiZarr/pull/443)) By [Raphael Hagen](https://github.com/norlandrhagen).

## v1.3.1 (18th Feb 2025)

### New Features

- Examples use new Icechunk syntax

### Breaking changes

- Reading and writing Zarr chunk manifest formats are no longer supported.
  ([#359](https://github.com/zarr-developers/VirtualiZarr/issues/359)), ([#426](https://github.com/zarr-developers/VirtualiZarr/pull/426)). By [Raphael Hagen](https://github.com/norlandrhagen).

### Deprecations

### Bug fixes

### Documentation

### Internal Changes

## v1.3.0 (3rd Feb 2025)

This release stabilises our dependencies - you can now use released versions of VirtualiZarr, Kerchunk, and Icechunk all in the same environment!

It also fixes a number of bugs, adds minor features, changes the default reader for HDF/netCDF4 files, and includes refactors to reduce code redundancy with zarr-python v3. You can also choose which sets of dependencies you want at installation time.

### New Features

- Optional dependencies can now be installed in groups via pip. See the installation docs.
  ([#309](https://github.com/zarr-developers/VirtualiZarr/pull/309)) By [Tom Nicholas](https://github.com/TomNicholas).
- Added a `.nbytes` accessor method which displays the bytes needed to hold the virtual references in memory.
  ([#167](https://github.com/zarr-developers/VirtualiZarr/issues/167), [#227](https://github.com/zarr-developers/VirtualiZarr/pull/227)) By [Tom Nicholas](https://github.com/TomNicholas).
- Upgrade icechunk dependency to `>=0.1.0a12`. ([#406](https://github.com/zarr-developers/VirtualiZarr/pull/406)) By [Julia Signell](https://github.com/jsignell).
- Sync with Icechunk v0.1.0a8 ([#368](https://github.com/zarr-developers/VirtualiZarr/pull/368)) By [Matthew Iannucci](https://github.com/mpiannucci). This also adds support
  for the `to_icechunk` method to add timestamps as checksums when writing virtual references to an icechunk store. This
  is useful for ensuring that virtual references are not stale when reading from an icechunk store, which can happen if the
  underlying data has changed since the virtual references were written.
- Add `group=None` keyword-only parameter to the
  `VirtualiZarrDatasetAccessor.to_icechunk` method to allow writing to a nested group
  at a specified group path (rather than defaulting to the root group, when no group is
  specified). ([#341](https://github.com/zarr-developers/VirtualiZarr/issues/341)) By [Chuck Daniels](https://github.com/chuckwondo).

### Breaking changes

- Passing `group=None` (the default) to `open_virtual_dataset` for a file with multiple groups no longer raises an error, instead it gives you the root group.
  This new behaviour is more consistent with `xarray.open_dataset`.
  ([#336](https://github.com/zarr-developers/VirtualiZarr/issues/336), [#338](https://github.com/zarr-developers/VirtualiZarr/pull/338)) By [Tom Nicholas](https://github.com/TomNicholas).
- Indexes are now created by default for any loadable one-dimensional coordinate variables.
  Also a warning is no longer thrown when `indexes=None` is passed to `open_virtual_dataset`, and the recommendations in the docs updated to match.
  This also means that `xarray.combine_by_coords` will now work when the necessary dimension coordinates are specified in `loadable_variables`.
  ([#18](https://github.com/zarr-developers/VirtualiZarr/issues/18), [#357](https://github.com/zarr-developers/VirtualiZarr/pull/357), [#358](https://github.com/zarr-developers/VirtualiZarr/pull/358)) By [Tom Nicholas](https://github.com/TomNicholas).
- The `append_dim` and `last_updated_at` parameters of the
  `VirtualiZarrDatasetAccessor.to_icechunk` method are now keyword-only parameters,
  rather than positional or keyword. This change is breaking _only_ where arguments for
  these parameters are currently given positionally. ([#341](https://github.com/zarr-developers/VirtualiZarr/issues/341)) By
  [Chuck Daniels](https://github.com/chuckwondo).
- The default backend for netCDF4 and HDF5 is now the custom `HDFVirtualBackend` replacing
  the previous default which was a wrapper around the kerchunk backend.
  ([#374](https://github.com/zarr-developers/VirtualiZarr/issues/374), [#395](https://github.com/zarr-developers/VirtualiZarr/pull/395)) By [Julia Signell](https://github.com/jsignell).
- Optional dependency on kerchunk is now the newly-released v0.2.8. This release of kerchunk is compatible with zarr-python v3.0.0,
  which means a released version of kerchunk can now be used with both VirtualiZarr and Icechunk.
  ([#392](https://github.com/zarr-developers/VirtualiZarr/issues/392), [#406](https://github.com/zarr-developers/VirtualiZarr/pull/406), [#412](https://github.com/zarr-developers/VirtualiZarr/pull/412)) By [Julia Signell](https://github.com/jsignell) and [Tom Nicholas](https://github.com/TomNicholas).

### Deprecations

### Bug fixes

- Fix bug preventing generating references for the root group of a file when a subgroup exists.
  ([#336](https://github.com/zarr-developers/VirtualiZarr/issues/336), [#338](https://github.com/zarr-developers/VirtualiZarr/pull/338)) By [Tom Nicholas](https://github.com/TomNicholas).
- Fix bug in HDF reader where dimension names of dimensions in a subgroup would be incorrect.
  ([#364](https://github.com/zarr-developers/VirtualiZarr/issues/364), [#366](https://github.com/zarr-developers/VirtualiZarr/pull/366)) By [Tom Nicholas](https://github.com/TomNicholas).
- Fix bug in dmrpp reader so \_FillValue is included in variables' encodings.
  ([#369](https://github.com/zarr-developers/VirtualiZarr/pull/369)) By [Aimee Barciauskas](https://github.com/abarciauskas-bgse).
- Fix bug passing arguments to FITS reader, and test it on Hubble Space Telescope data.
  ([#363](https://github.com/zarr-developers/VirtualiZarr/pull/363)) By [Tom Nicholas](https://github.com/TomNicholas).

### Documentation

- Change intro text in readme and docs landing page to be clearer, less about the relationship to Kerchunk, and more about why you would want virtual datasets in the first place.
  ([#337](https://github.com/zarr-developers/VirtualiZarr/pull/337)) By [Tom Nicholas](https://github.com/TomNicholas).

### Internal Changes

- Add netCDF3 test. ([#397](https://github.com/zarr-developers/VirtualiZarr/pull/397)) By [Tom Nicholas](https://github.com/TomNicholas).

## v1.2.0 (5th Dec 2024)

This release brings a stricter internal model for manifest paths,
support for appending to existing icechunk stores,
an experimental non-kerchunk-based HDF5 reader,
handling of nested groups in DMR++ files,
as well as many other bugfixes and documentation improvements.

### New Features

- Add a `virtual_backend_kwargs` keyword argument to file readers and to `open_virtual_dataset`, to allow reader-specific options to be passed down.
  ([#315](https://github.com/zarr-developers/VirtualiZarr/pull/315)) By [Tom Nicholas](https://github.com/TomNicholas).
- Added append functionality to `to_icechunk` ([#272](https://github.com/zarr-developers/VirtualiZarr/pull/272)) By [Aimee Barciauskas](https://github.com/abarciauskas-bgse).

### Breaking changes

- Minimum required version of Xarray is now v2024.10.0.
  ([#284](https://github.com/zarr-developers/VirtualiZarr/pull/284)) By [Tom Nicholas](https://github.com/TomNicholas).
- Minimum required version of Icechunk is now v0.1.1.
  ([#419](https://github.com/zarr-developers/VirtualiZarr/pull/419)) By [Tom Nicholas](https://github.com/TomNicholas).
- Minimum required version of Kerchunk is now v0.2.8.
  ([#406](https://github.com/zarr-developers/VirtualiZarr/pull/406)) By [Julia Signell](https://github.com/jsignell).
- Opening kerchunk-formatted references from disk which contain relative paths now requires passing the `fs_root` keyword argument via `virtual_backend_kwargs`.
  ([#243](https://github.com/zarr-developers/VirtualiZarr/pull/243)) By [Tom Nicholas](https://github.com/TomNicholas).

### Deprecations

### Bug fixes

- Handle root and nested groups with `dmrpp` backend ([#265](https://github.com/zarr-developers/VirtualiZarr/pull/265))
  By [Ayush Nag](https://github.com/ayushnag).
- Fixed bug with writing of `dimension_names` into zarr metadata.
  ([#286](https://github.com/zarr-developers/VirtualiZarr/pull/286)) By [Tom Nicholas](https://github.com/TomNicholas).
- Fixed bug causing CF-compliant variables not to be identified as coordinates ([#191](https://github.com/zarr-developers/VirtualiZarr/pull/191))
  By [Ayush Nag](https://github.com/ayushnag).

### Documentation

- FAQ answers on Icechunk compatibility, converting from existing Kerchunk references to Icechunk, and how to add a new reader for a custom file format.
  ([#266](https://github.com/zarr-developers/VirtualiZarr/pull/266)) By [Tom Nicholas](https://github.com/TomNicholas).
- Clarify which readers actually currently work in FAQ, and temporarily remove tiff from the auto-detection.
  ([#291](https://github.com/zarr-developers/VirtualiZarr/issues/291), [#296](https://github.com/zarr-developers/VirtualiZarr/pull/296)) By [Tom Nicholas](https://github.com/TomNicholas).
- Minor improvements to the Contributing Guide.
  ([#298](https://github.com/zarr-developers/VirtualiZarr/pull/298)) By [Tom Nicholas](https://github.com/TomNicholas).
- More minor improvements to the Contributing Guide.
  ([#304](https://github.com/zarr-developers/VirtualiZarr/pull/304)) By [Doug Latornell](https://github.com/DougLatornell).
- Correct some links to the API.
  ([#325](https://github.com/zarr-developers/VirtualiZarr/pull/325)) By [Tom Nicholas](https://github.com/TomNicholas).
- Added links to recorded presentations on VirtualiZarr.
  ([#313](https://github.com/zarr-developers/VirtualiZarr/pull/313)) By [Tom Nicholas](https://github.com/TomNicholas).
- Added links to existing example notebooks.
  ([#329](https://github.com/zarr-developers/VirtualiZarr/issues/329), [#331](https://github.com/zarr-developers/VirtualiZarr/pull/331)) By [Tom Nicholas](https://github.com/TomNicholas).

### Internal Changes

- Added experimental new HDF file reader which doesn't use kerchunk, accessible by importing `virtualizarr.readers.hdf.HDFVirtualBackend`.
  ([#87](https://github.com/zarr-developers/VirtualiZarr/pull/87)) By [Sean Harkins](https://github.com/sharkinsspatial).
- Support downstream type checking by adding py.typed marker file.
  ([#306](https://github.com/zarr-developers/VirtualiZarr/pull/306)) By [Max Jones](https://github.com/maxrjones).
- File paths in chunk manifests are now always stored as absolute URIs.
  ([#243](https://github.com/zarr-developers/VirtualiZarr/pull/243)) By [Tom Nicholas](https://github.com/TomNicholas).

## v1.1.0 (22nd Oct 2024)

### New Features

- Can open `kerchunk` reference files with `open_virtual_dataset`.
  ([#251](https://github.com/zarr-developers/VirtualiZarr/pull/251), [#186](https://github.com/zarr-developers/VirtualiZarr/pull/186)) By [Raphael Hagen](https://github.com/norlandrhagen) & [Kristen Thyng](https://github.com/kthyng).
- Adds defaults for `open_virtual_dataset_from_v3_store` in ([#234](https://github.com/zarr-developers/VirtualiZarr/pull/234))
  By [Raphael Hagen](https://github.com/norlandrhagen).
- New `group` option on `open_virtual_dataset` enables extracting specific HDF Groups.
  ([#165](https://github.com/zarr-developers/VirtualiZarr/pull/165)) By [Scott Henderson](https://github.com/scottyhq).
- Adds `decode_times` to open_virtual_dataset ([#232](https://github.com/zarr-developers/VirtualiZarr/pull/232))
  By [Raphael Hagen](https://github.com/norlandrhagen).
- Add parser for the OPeNDAP DMR++ XML format and integration with open_virtual_dataset ([#113](https://github.com/zarr-developers/VirtualiZarr/pull/113))
  By [Ayush Nag](https://github.com/ayushnag).
- Load scalar variables by default. ([#205](https://github.com/zarr-developers/VirtualiZarr/pull/205))
  By [Gustavo Hidalgo](https://github.com/ghidalgo3).
- Support empty files ([#260](https://github.com/zarr-developers/VirtualiZarr/pull/260))
  By [Justus Magin](https://github.com/keewis).
- Can write virtual datasets to Icechunk stores using `virtualize.to_icechunk` ([#256](https://github.com/zarr-developers/VirtualiZarr/pull/256))
  By [Matt Iannucci](https://github.com/mpiannucci).

### Breaking changes

- Serialize valid ZarrV3 metadata and require full compressor numcodec config (for [#193](https://github.com/zarr-developers/VirtualiZarr/pull/193))
  By [Gustavo Hidalgo](https://github.com/ghidalgo3).
- VirtualiZarr's `ZArray`, `ChunkEntry`, and `Codec` no longer subclass
  `pydantic.BaseModel` ([#210](https://github.com/zarr-developers/VirtualiZarr/pull/210))
- `ZArray`'s `__init__` signature has changed to match `zarr.Array`'s ([#210](https://github.com/zarr-developers/VirtualiZarr/pull/210))

### Deprecations

- Depreciates cftime_variables in open_virtual_dataset in favor of decode_times. ([#232](https://github.com/zarr-developers/VirtualiZarr/pull/232))
  By [Raphael Hagen](https://github.com/norlandrhagen).

### Bug fixes

- Exclude empty chunks during `ChunkDict` construction. ([#198](https://github.com/zarr-developers/VirtualiZarr/pull/198))
  By [Gustavo Hidalgo](https://github.com/ghidalgo3).
- Fixed regression in `fill_value` handling for datetime dtypes making virtual
  Zarr stores unreadable ([#206](https://github.com/zarr-developers/VirtualiZarr/pull/206))
  By [Timothy Hodson](https://github.com/thodson-usgs)

### Documentation

- Adds virtualizarr + coiled serverless example notebook ([#223](https://github.com/zarr-developers/VirtualiZarr/pull/223))
  By [Raphael Hagen](https://github.com/norlandrhagen).

### Internal Changes

- Refactored internal structure significantly to split up everything to do with reading references from that to do with writing references.
  ([#229](https://github.com/zarr-developers/VirtualiZarr/issues/229)) ([#231](https://github.com/zarr-developers/VirtualiZarr/pull/231)) By [Tom Nicholas](https://github.com/TomNicholas).
- Refactored readers to consider every filetype as a separate reader, all standardized to present the same `open_virtual_dataset` interface internally.
  ([#261](https://github.com/zarr-developers/VirtualiZarr/pull/261)) By [Tom Nicholas](https://github.com/TomNicholas).

## v1.0.0 (9th July 2024)

This release marks VirtualiZarr as mostly feature-complete, in the sense of achieving feature parity with kerchunk's logic for combining datasets, providing an easier way to manipulate kerchunk references in memory and generate kerchunk reference files on disk.

Future VirtualiZarr development will focus on generalizing and upstreaming useful concepts into the Zarr specification, the Zarr-Python library, Xarray, and possibly some new packages. See the roadmap in the documentation for details.

### New Features

- Now successfully opens both tiff and FITS files. ([#160](https://github.com/zarr-developers/VirtualiZarr/issues/160), [#162](https://github.com/zarr-developers/VirtualiZarr/pull/162))
  By [Tom Nicholas](https://github.com/TomNicholas).
- Added a `.rename_paths` convenience method to rename paths in a manifest according to a function.
  ([#152](https://github.com/zarr-developers/VirtualiZarr/pull/152)) By [Tom Nicholas](https://github.com/TomNicholas).
- New `cftime_variables` option on `open_virtual_dataset` enables encoding/decoding time.
  ([#122](https://github.com/zarr-developers/VirtualiZarr/pull/122)) By [Julia Signell](https://github.com/jsignell).

### Breaking changes

- Requires numpy 2.0 (for [#107](https://github.com/zarr-developers/VirtualiZarr/pull/107)).
  By [Tom Nicholas](https://github.com/TomNicholas).

### Deprecations

### Bug fixes

- Ensure that `_ARRAY_DIMENSIONS` are dropped from variable `.attrs`. ([#150](https://github.com/zarr-developers/VirtualiZarr/issues/150), [#152](https://github.com/zarr-developers/VirtualiZarr/pull/152))
  By [Tom Nicholas](https://github.com/TomNicholas).
- Ensure that `.attrs` on coordinate variables are preserved during round-tripping. ([#155](https://github.com/zarr-developers/VirtualiZarr/issues/155), [#154](https://github.com/zarr-developers/VirtualiZarr/pull/154))
  By [Tom Nicholas](https://github.com/TomNicholas).
- Ensure that non-dimension coordinate variables described via the CF conventions are preserved during round-tripping. ([#105](https://github.com/zarr-developers/VirtualiZarr/issues/105), [#156](https://github.com/zarr-developers/VirtualiZarr/pull/156))
  By [Tom Nicholas](https://github.com/TomNicholas).

### Documentation

- Added example of using cftime_variables to usage docs. ([#169](https://github.com/zarr-developers/VirtualiZarr/issues/169), [#174](https://github.com/zarr-developers/VirtualiZarr/pull/174))
  By [Tom Nicholas](https://github.com/TomNicholas).
- Updated the development roadmap in preparation for v1.0. ([#164](https://github.com/zarr-developers/VirtualiZarr/pull/164))
  By [Tom Nicholas](https://github.com/TomNicholas).
- Warn if user passes `indexes=None` to `open_virtual_dataset` to indicate that this is not yet fully supported.
  ([#170](https://github.com/zarr-developers/VirtualiZarr/pull/170)) By [Tom Nicholas](https://github.com/TomNicholas).
- Clarify that virtual datasets cannot be treated like normal xarray datasets. ([#173](https://github.com/zarr-developers/VirtualiZarr/issues/173))
  By [Tom Nicholas](https://github.com/TomNicholas).

### Internal Changes

- Refactor `ChunkManifest` class to store chunk references internally using numpy arrays.
  ([#107](https://github.com/zarr-developers/VirtualiZarr/pull/107)) By [Tom Nicholas](https://github.com/TomNicholas).
- Mark tests which require network access so that they are only run when `--run-network-tests` is passed a command-line argument to pytest.
  ([#144](https://github.com/zarr-developers/VirtualiZarr/pull/144)) By [Tom Nicholas](https://github.com/TomNicholas).
- Determine file format from magic bytes rather than name suffix
  ([#143](https://github.com/zarr-developers/VirtualiZarr/pull/143)) By [Scott Henderson](https://github.com/scottyhq).

## v0.1 (17th June 2024)

v0.1 is the first release of VirtualiZarr!! It contains functionality for using kerchunk to find byte ranges in netCDF files,
constructing an xarray.Dataset containing ManifestArray objects, then writing out such a dataset to kerchunk references as either json or parquet.

### New Features

### Breaking changes

### Deprecations

### Bug fixes

### Documentation

### Internal Changes
