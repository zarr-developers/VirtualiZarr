import base64
from collections.abc import Mapping
from os.path import relpath
from pathlib import Path
from typing import Any, Callable, Concatenate, Literal, TypeAlias

import numpy as np
import pytest
import xarray as xr
import xarray.testing as xrt
import zarr
from obspec_utils.registry import ObjectStoreRegistry
from obstore.store import LocalStore, from_url

from conftest import ARRAYBYTES_CODEC, ZLIB_CODEC
from virtualizarr import open_virtual_dataset
from virtualizarr.manifests import (
    ChunkManifest,
    ManifestArray,
    ManifestStore,
)
from virtualizarr.manifests.utils import create_v3_array_metadata
from virtualizarr.parsers import (
    HDFParser,
    KerchunkJSONParser,
    KerchunkParquetParser,
    NetCDF3Parser,
    ZarrParser,
)
from virtualizarr.parsers.kerchunk.translator import manifestgroup_from_kerchunk_refs
from virtualizarr.tests import (
    has_arro3_io,
    has_fastparquet,
    has_icechunk,
    has_kerchunk,
    requires_icechunk,
    requires_network,
    slow_test,
)
from virtualizarr.tests.utils import (
    PYTEST_TMP_DIRECTORY_URL_PREFIX,
    open_manifest_store,
)

icechunk = pytest.importorskip("icechunk")

RoundtripFunction: TypeAlias = Callable[
    Concatenate[xr.Dataset | xr.DataTree, Path, ...], xr.Dataset | xr.DataTree
]


def test_kerchunk_roundtrip_in_memory_no_concat(array_v3_metadata):
    # Set up example xarray dataset
    chunks_dict = {
        "0.0": {"path": "/foo.nc", "offset": 100, "length": 100},
        "0.1": {"path": "/foo.nc", "offset": 200, "length": 100},
    }
    manifest = ChunkManifest(entries=chunks_dict)
    metadata = create_v3_array_metadata(
        shape=(2, 4),
        chunk_shape=(2, 2),
        data_type=np.dtype("float32"),
    )
    marr = ManifestArray(
        metadata=metadata,
        chunkmanifest=manifest,
    )
    vds = xr.Dataset({"a": (["x", "y"], marr)})

    # Use accessor to write it out to kerchunk reference dict
    ds_refs = vds.vz.to_kerchunk(format="dict")

    # reconstruct the dataset
    manifestgroup = manifestgroup_from_kerchunk_refs(ds_refs)
    manifeststore = ManifestStore(group=manifestgroup)
    roundtrip = manifeststore.to_virtual_dataset(loadable_variables=[])

    # Assert equal to original dataset
    xrt.assert_equal(roundtrip, vds)


@pytest.mark.parametrize("vars_to_inline", [["lat", "lon"], ["lat", "lon", "time"]])
def test_numpy_arrays_to_inlined_kerchunk_refs(
    netcdf4_file, vars_to_inline, local_registry
):
    parser = HDFParser()
    with open_virtual_dataset(
        url=netcdf4_file,
        registry=local_registry,
        parser=parser,
        loadable_variables=vars_to_inline,
    ) as vds:
        refs = vds.vz.to_kerchunk(format="dict")["refs"]

    manifest_store = parser(url=f"file://{netcdf4_file}", registry=local_registry)
    chunk_keys = {"air": "0.0.0", "lat": "0", "lon": "0", "time": "0"}
    for name, chunk_key in chunk_keys.items():
        if name in vars_to_inline:
            # loading and re-encoding a variable should give back the values in the file
            values = zarr.open_array(manifest_store, path=name, mode="r")[:]
            expected = "base64:" + base64.b64encode(values.tobytes()).decode()
        else:
            entry = manifest_store._group.arrays[name].manifest.dict()[chunk_key]
            expected = [netcdf4_file, entry["offset"], entry["length"]]
        assert refs[f"{name}/{chunk_key}"] == expected


def roundtrip_as_kerchunk_dict(
    vds: xr.Dataset, tmp_path: Path, zarr_format: Literal[2, 3] = 2, **kwargs
):
    # write those references to an in-memory kerchunk-formatted references dictionary
    ds_refs = vds.vz.to_kerchunk(format="dict", zarr_format=zarr_format)

    # read the dataset from the kerchunk references dict
    manifest_store = ManifestStore(
        group=manifestgroup_from_kerchunk_refs(ds_refs),
        registry=ObjectStoreRegistry({"file://": LocalStore()}),
    )
    return open_manifest_store(manifest_store, **kwargs)


def roundtrip_as_kerchunk_json(
    vds: xr.Dataset, tmp_path: Path, zarr_format: Literal[2, 3] = 2, **kwargs
):
    # write those references to disk as kerchunk references format
    refs_path = tmp_path / "refs.json"
    vds.vz.to_kerchunk(refs_path, format="json", zarr_format=zarr_format)

    # read the dataset from disk via the kerchunk references
    registry = ObjectStoreRegistry({"file://": LocalStore()})
    manifest_store = KerchunkJSONParser()(refs_path.as_uri(), registry=registry)
    return open_manifest_store(manifest_store, **kwargs)


def roundtrip_as_kerchunk_dict_zarr_v3(vds: xr.Dataset, tmp_path: Path, **kwargs):
    return roundtrip_as_kerchunk_dict(vds, tmp_path, zarr_format=3, **kwargs)


def roundtrip_as_kerchunk_json_zarr_v3(vds: xr.Dataset, tmp_path: Path, **kwargs):
    return roundtrip_as_kerchunk_json(vds, tmp_path, zarr_format=3, **kwargs)


def roundtrip_as_kerchunk_parquet(vds: xr.Dataset, tmp_path: Path, **kwargs):
    # write those references to disk as kerchunk references format
    refs_path = tmp_path / "refs.parquet"
    vds.vz.to_kerchunk(refs_path, format="parquet")

    # read the dataset from disk via the kerchunk references
    registry = ObjectStoreRegistry({"file://": LocalStore()})
    manifest_store = KerchunkParquetParser()(str(refs_path), registry=registry)
    return open_manifest_store(manifest_store, **kwargs)


def roundtrip_as_in_memory_icechunk(
    vdata: xr.Dataset | xr.DataTree,
    tmp_path: Path,
    virtualize_kwargs: Mapping[str, Any] | None = None,
    **kwargs,
) -> xr.Dataset | xr.DataTree:
    # create an in-memory icechunk store
    storage = icechunk.Storage.new_in_memory()

    config = icechunk.RepositoryConfig.default()

    container = icechunk.VirtualChunkContainer(
        url_prefix=PYTEST_TMP_DIRECTORY_URL_PREFIX,
        store=icechunk.local_filesystem_store(PYTEST_TMP_DIRECTORY_URL_PREFIX),
    )
    config.set_virtual_chunk_container(container)

    repo = icechunk.Repository.create(
        storage=storage,
        config=config,
        authorize_virtual_chunk_access={PYTEST_TMP_DIRECTORY_URL_PREFIX: None},
    )
    session = repo.writable_session("main")

    # write those references to an icechunk store
    vdata.vz.to_icechunk(session.store, **(virtualize_kwargs or {}))
    session.commit("Test")

    read_only_session = repo.readonly_session("main")

    if isinstance(vdata, xr.DataTree):
        # read the dataset from icechunk
        return xr.open_datatree(
            read_only_session.store,  # type: ignore
            engine="zarr",
            zarr_format=3,
            consolidated=False,
            **kwargs,
        )

    # read the dataset from icechunk
    return xr.open_zarr(
        read_only_session.store, zarr_format=3, consolidated=False, **kwargs
    )


@pytest.mark.parametrize(
    "roundtrip_func",
    [
        roundtrip_as_kerchunk_dict,
        roundtrip_as_kerchunk_json,
        roundtrip_as_kerchunk_dict_zarr_v3,
        roundtrip_as_kerchunk_json_zarr_v3,
        *(
            [roundtrip_as_kerchunk_parquet]
            if has_kerchunk and has_fastparquet and has_arro3_io
            else []
        ),
        *([roundtrip_as_in_memory_icechunk] if has_icechunk else []),
    ],
)
class TestRoundtrip:
    def test_zarr_roundtrip(
        self,
        tmp_path,
        roundtrip_func: RoundtripFunction,
    ):
        air_zarr_path = str(tmp_path / "air_temperature.zarr")
        air_zarr_url = f"file://{air_zarr_path}"
        with xr.tutorial.open_dataset("air_temperature", decode_times=False) as ds:
            # TODO: for now we will save as Zarr V3. Later we can parameterize it for V2.
            ds.to_zarr(air_zarr_path, zarr_format=3, consolidated=False)
            store = LocalStore(prefix=air_zarr_path)
            registry = ObjectStoreRegistry({air_zarr_url: store})
            parser = ZarrParser()
            with open_virtual_dataset(
                url=air_zarr_url,
                registry=registry,
                parser=parser,
            ) as vds:
                roundtrip = roundtrip_func(vds, tmp_path, decode_times=False)

                # assert all_close to original dataset
                xrt.assert_allclose(roundtrip, ds)

                # assert coordinate attributes are maintained
                for coord in ds.coords:
                    assert ds.coords[coord].attrs == roundtrip.coords[coord].attrs

    def test_roundtrip_no_concat(
        self, tmp_path, roundtrip_func: RoundtripFunction, local_registry
    ):
        air_nc_path = str(tmp_path / "air.nc")

        # set up example xarray dataset
        with xr.tutorial.open_dataset("air_temperature", decode_times=False) as ds:
            # save it to disk as netCDF (in temporary directory)
            ds.to_netcdf(air_nc_path)
            parser = HDFParser()
            # open it as references
            with open_virtual_dataset(
                url=air_nc_path, registry=local_registry, parser=parser
            ) as vds:
                roundtrip = roundtrip_func(vds, tmp_path, decode_times=False)
                # assert all_close to original dataset
                xrt.assert_allclose(roundtrip, ds)

                # TODO fails with ValueError: The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()
                # assert ds["air"].attrs == roundtrip["air"].attrs

                # assert coordinate attributes are maintained
                for coord in ds.coords:
                    assert ds.coords[coord].attrs == roundtrip.coords[coord].attrs

    @pytest.mark.parametrize("decode_times,time_vars", [(False, []), (True, ["time"])])
    def test_kerchunk_roundtrip_concat(
        self,
        tmp_path: Path,
        roundtrip_func: RoundtripFunction,
        decode_times: bool,
        time_vars: list[str],
        local_registry,
    ):
        # set up example xarray dataset
        with xr.tutorial.open_dataset(
            "air_temperature", decode_times=decode_times
        ) as ds:
            # split into two datasets
            ds1 = ds.isel(time=slice(None, 1460))
            ds2 = ds.isel(time=slice(1460, None))

            # save it to disk as netCDF (in temporary directory)
            air1_nc_path = str(tmp_path / "air1.nc")
            air2_nc_path = str(tmp_path / "air2.nc")
            ds1.to_netcdf(air1_nc_path)
            ds2.to_netcdf(air2_nc_path)

            # open it as references
            parser = HDFParser()
            with (
                open_virtual_dataset(
                    url=air1_nc_path,
                    registry=local_registry,
                    parser=parser,
                    loadable_variables=time_vars,
                ) as vds1,
                open_virtual_dataset(
                    url=air2_nc_path,
                    registry=local_registry,
                    parser=parser,
                    loadable_variables=time_vars,
                ) as vds2,
            ):
                if not decode_times:
                    assert vds1.time.dtype == np.dtype("float32")
                else:
                    assert vds1.time.dtype == np.dtype("<M8[ns]")
                    assert "units" in vds1.time.encoding
                    assert "calendar" in vds1.time.encoding

                # concatenate virtually along time
                vds = xr.concat(
                    [vds1, vds2], dim="time", coords="minimal", compat="override"
                )

                roundtrip = roundtrip_func(vds, tmp_path, decode_times=decode_times)

                # assert all_close to original dataset
                xrt.assert_allclose(roundtrip, ds)

                # assert coordinate attributes are maintained
                for coord in ds.coords:
                    assert ds.coords[coord].attrs == roundtrip.coords[coord].attrs

                if decode_times:
                    assert roundtrip.time.dtype == ds.time.dtype
                    assert roundtrip.time.encoding["units"] == ds.time.encoding["units"]
                    assert (
                        roundtrip.time.encoding["calendar"]
                        == ds.time.encoding["calendar"]
                    )

    def test_non_dimension_coordinates(
        self, tmp_path: Path, roundtrip_func: RoundtripFunction, local_registry
    ):
        # regression test for GH issue #105

        # set up example xarray dataset containing non-dimension coordinate variables
        ds = xr.Dataset(coords={"lat": (["x", "y"], np.arange(6.0).reshape(2, 3))})

        # save it to disk as netCDF (in temporary directory)
        nc_path = str(tmp_path / "non_dim_coords.nc")
        ds.to_netcdf(nc_path)

        parser = HDFParser()
        with open_virtual_dataset(
            url=nc_path, registry=local_registry, parser=parser
        ) as vds:
            assert "lat" in vds.coords
            assert "coordinates" not in vds.attrs

            roundtrip = roundtrip_func(vds, tmp_path)

            # assert equal to original dataset
            xrt.assert_allclose(roundtrip, ds)

            # assert coordinate attributes are maintained
            for coord in ds.coords:
                assert ds.coords[coord].attrs == roundtrip.coords[coord].attrs


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_datetime64_dtype_fill_value(array_v3_metadata, zarr_format):
    fill_value = np.datetime64("1970-01-01T00:00:00.000000000")
    chunks_dict = {
        "0.0.0": {"path": "/foo.nc", "offset": 100, "length": 100},
    }
    manifest = ChunkManifest(entries=chunks_dict)
    chunks = (1, 1, 1)
    shape = (1, 1, 1)
    metadata = array_v3_metadata(
        shape=shape,
        chunks=chunks,
        codecs=[ARRAYBYTES_CODEC, ZLIB_CODEC],
        data_type=np.dtype("M8[ns]"),
    )
    marr1 = ManifestArray(metadata=metadata, chunkmanifest=manifest)
    vds = xr.Dataset({"a": xr.DataArray(marr1, attrs={"_FillValue": fill_value})})

    ds_refs = vds.vz.to_kerchunk(format="dict", zarr_format=zarr_format)
    manifest_store = ManifestStore(group=manifestgroup_from_kerchunk_refs(ds_refs))

    # xarray can't decode a datetime64 _FillValue attribute from Zarr format 3, so use zarr
    roundtrip = zarr.open_array(manifest_store, path="a", mode="r")
    assert roundtrip.dtype == np.dtype("M8[ns]")
    assert roundtrip.fill_value == fill_value


@pytest.mark.parametrize(
    "roundtrip_func", [roundtrip_as_in_memory_icechunk] if has_icechunk else []
)
@pytest.mark.parametrize("decode_times", (False, True))
@pytest.mark.parametrize("time_vars", ([], ["time"]))
@pytest.mark.parametrize("inherit", (False, True))
def test_datatree_roundtrip(
    tmp_path: Path,
    roundtrip_func: RoundtripFunction,
    decode_times: bool,
    time_vars: list[str],
    inherit: bool,
    local_registry,
):
    # set up example xarray dataset
    with xr.tutorial.open_dataset("air_temperature", decode_times=decode_times) as ds:
        # split into two datasets
        ds1 = ds.isel(time=slice(None, 1460))
        ds2 = ds.isel(time=slice(1460, None))

        # save it to disk as netCDF (in temporary directory)
        air1_nc_path = str(tmp_path / "air1.nc")
        air2_nc_path = str(tmp_path / "air2.nc")
        ds1.to_netcdf(air1_nc_path)
        ds2.to_netcdf(air2_nc_path)
        parser = HDFParser()
        # open them as references
        with (
            open_virtual_dataset(
                url=air1_nc_path,
                registry=local_registry,
                parser=parser,
                loadable_variables=time_vars,
                decode_times=decode_times,
            ) as vds1,
            open_virtual_dataset(
                url=air2_nc_path,
                registry=local_registry,
                parser=parser,
                loadable_variables=time_vars,
                decode_times=decode_times,
            ) as vds2,
        ):
            if not decode_times or not time_vars:
                assert vds1.time.dtype == np.dtype("float32")
                assert vds2.time.dtype == np.dtype("float32")
            else:
                assert vds1.time.dtype == np.dtype("<M8[ns]")
                assert vds2.time.dtype == np.dtype("<M8[ns]")
                assert "units" in vds1.time.encoding
                assert "units" in vds2.time.encoding
                assert "calendar" in vds1.time.encoding
                assert "calendar" in vds2.time.encoding

            vdt = xr.DataTree.from_dict({"/vds1": vds1, "/nested/vds2": vds2})

            with roundtrip_func(
                vdt,
                tmp_path,
                virtualize_kwargs=dict(write_inherited_coords=inherit),
                decode_times=decode_times,
            ) as roundtrip:
                assert isinstance(roundtrip, xr.DataTree)

                # assert all_close to original dataset
                roundtrip_vds1 = roundtrip["/vds1"].to_dataset()
                roundtrip_vds2 = roundtrip["/nested/vds2"].to_dataset()
                xrt.assert_allclose(roundtrip_vds1, ds1)
                xrt.assert_allclose(roundtrip_vds2, ds2)

                # assert coordinate attributes are maintained
                for coord in ds1.coords:
                    assert ds1.coords[coord].attrs == roundtrip_vds1.coords[coord].attrs
                for coord in ds2.coords:
                    assert ds2.coords[coord].attrs == roundtrip_vds2.coords[coord].attrs

                if decode_times:
                    assert roundtrip_vds1.time.dtype == ds1.time.dtype
                    assert roundtrip_vds2.time.dtype == ds2.time.dtype
                    assert (
                        roundtrip_vds1.time.encoding["units"]
                        == ds1.time.encoding["units"]
                    )
                    assert (
                        roundtrip_vds2.time.encoding["units"]
                        == ds2.time.encoding["units"]
                    )
                    assert (
                        roundtrip_vds1.time.encoding["calendar"]
                        == ds1.time.encoding["calendar"]
                    )
                    assert (
                        roundtrip_vds2.time.encoding["calendar"]
                        == ds2.time.encoding["calendar"]
                    )


def test_open_scalar_variable(tmp_path: Path, local_registry):
    # regression test for GH issue #100

    nc_path = str(tmp_path / "scalar.nc")
    ds = xr.Dataset(data_vars={"a": 0})
    ds.to_netcdf(nc_path)

    parser = HDFParser()
    with open_virtual_dataset(
        url=nc_path,
        registry=local_registry,
        parser=parser,
    ) as vds:
        assert vds["a"].shape == ()
    ms = parser(url=f"file://{nc_path}", registry=local_registry)
    roundtripped = xr.open_zarr(ms, consolidated=False, zarr_format=3)
    xr.testing.assert_allclose(ds, roundtripped.load())


@pytest.mark.parametrize(
    "format, zarr_format",
    [
        ("json", 2),
        ("json", 3),
        pytest.param(
            "parquet",
            2,
            marks=pytest.mark.skipif(
                not (has_kerchunk and has_fastparquet),
                reason="requires kerchunk and fastparquet",
            ),
        ),
    ],
)
def test_read_kerchunk_references_with_fsspec(
    tmp_path, netcdf4_files_factory, local_registry, format, zarr_format
):
    # Our parsers could share a mistake with our writer, so this reads the references
    # with fsspec, as kerchunk's xarray engine does.
    path1, path2 = netcdf4_files_factory()
    refs_path = str(tmp_path / f"refs.{format}")
    parser = HDFParser()
    with (
        open_virtual_dataset(path1, registry=local_registry, parser=parser) as vds1,
        open_virtual_dataset(path2, registry=local_registry, parser=parser) as vds2,
    ):
        vds = xr.concat([vds1, vds2], dim="time", coords="minimal", compat="override")
        vds.vz.to_kerchunk(refs_path, format=format, zarr_format=zarr_format)

    with (
        xr.tutorial.open_dataset("air_temperature") as expected,
        xr.open_dataset(
            "reference://",
            engine="zarr",
            storage_options={"fo": refs_path},
            zarr_format=zarr_format,
            consolidated=False,
        ) as roundtrip,
    ):
        xrt.assert_identical(roundtrip, expected)


class TestPathsToURLs:
    def test_convert_absolute_paths_to_urls(self, netcdf4_file, local_registry):
        parser = HDFParser()
        with open_virtual_dataset(
            url=netcdf4_file,
            registry=local_registry,
            parser=parser,
        ) as vds:
            expected_path = Path(netcdf4_file).as_uri()
            manifest = vds["air"].data.manifest.dict()
            path = manifest["0.0.0"]["path"]

            assert path == expected_path

    def test_convert_relative_paths_to_urls(self, netcdf4_file, local_registry):
        relative_path = relpath(netcdf4_file)
        parser = HDFParser()
        with open_virtual_dataset(
            url=relative_path,
            registry=local_registry,
            parser=parser,
        ) as vds:
            expected_path = Path(netcdf4_file).as_uri()
            manifest = vds["air"].data.manifest.dict()
            path = manifest["0.0.0"]["path"]

            assert path == expected_path


@requires_network
@slow_test
def test_roundtrip_dataset_with_multiple_compressors():
    # Regression test to make sure we can load data with a compression and a shuffle codec
    # TODO: Simplify this test to not require network access
    import s3fs

    bucket = "s3://nex-gddp-cmip6"
    path = "NEX-GDDP-CMIP6/ACCESS-CM2/ssp126/r1i1p1f1/tasmax/tasmax_day_ACCESS-CM2_ssp126_r1i1p1f1_gn_2015_v2.0.nc"
    url = f"{bucket}/{path}"
    store = from_url(bucket, region="us-west-2", skip_signature=True)
    registry = ObjectStoreRegistry({bucket: store})
    manifest_store = HDFParser()(url=url, registry=registry)

    fs = s3fs.S3FileSystem(anon=True)
    with (
        xr.open_dataset(fs.open(url), engine="h5netcdf", decode_times=True) as expected,
        open_manifest_store(manifest_store, decode_times=True) as observed,
    ):
        xr.testing.assert_allclose(expected, observed)


@requires_icechunk
def test_subchunk_slice_netcdf3_through_icechunk_roundtrip(
    netcdf3_file, local_registry
):
    # End-to-end check of the uncompressed sub-chunk slicing path: parse a netCDF3
    # file (whose variables become single multi-row chunks), .isel within a chunk,
    # write to icechunk, read back, and confirm bytes match a direct netCDF3 read +
    # slice on the same file.
    data = np.arange(32, dtype=np.float64).reshape(8, 4)
    nc_path = netcdf3_file(xr.Dataset({"foo": (["time", "x"], data)}))
    nc_url = f"file://{nc_path}"

    with open_virtual_dataset(
        url=nc_url, parser=NetCDF3Parser(), registry=local_registry
    ) as vds:
        # netCDF3 puts all rows in one source chunk; this slice is sub-chunk on axis 0.
        sliced_vds = vds.isel(time=slice(1, 3))

        storage = icechunk.Storage.new_in_memory()
        config = icechunk.RepositoryConfig.default()
        container = icechunk.VirtualChunkContainer(
            url_prefix=PYTEST_TMP_DIRECTORY_URL_PREFIX,
            store=icechunk.local_filesystem_store(PYTEST_TMP_DIRECTORY_URL_PREFIX),
        )
        config.set_virtual_chunk_container(container)
        repo = icechunk.Repository.create(
            storage=storage,
            config=config,
            authorize_virtual_chunk_access={PYTEST_TMP_DIRECTORY_URL_PREFIX: None},
        )
        session = repo.writable_session("main")
        sliced_vds.vz.to_icechunk(session.store)
        session.commit("sub-chunk slice")

    read_session = repo.readonly_session("main")
    with (
        xr.open_zarr(
            read_session.store, zarr_format=3, consolidated=False
        ) as roundtripped,
        xr.open_dataset(nc_path) as direct,
    ):
        expected = direct.isel(time=slice(1, 3))
        xrt.assert_identical(roundtripped.load(), expected.load())
