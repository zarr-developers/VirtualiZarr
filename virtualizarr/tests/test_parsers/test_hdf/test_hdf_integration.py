import pytest
import xarray as xr
import xarray.testing as xrt

from virtualizarr import open_virtual_dataset
from virtualizarr.parsers import HDFParser
from virtualizarr.tests import (
    requires_hdf5plugin,
    requires_icechunk,
    requires_imagecodecs,
)
from virtualizarr.tests.test_integration import roundtrip_as_in_memory_icechunk
from virtualizarr.tests.utils import open_manifest_store


@requires_hdf5plugin
@requires_imagecodecs
class TestIntegration:
    def test_filters_h5netcdf_roundtrip(
        self, filter_encoded_roundtrip_hdf5_file, local_registry
    ):
        filepath = filter_encoded_roundtrip_hdf5_file
        manifest_store = HDFParser()(f"file://{filepath}", registry=local_registry)
        with (
            xr.open_dataset(filepath, decode_times=True) as ds,
            open_manifest_store(manifest_store, decode_times=True) as roundtrip,
        ):
            xrt.assert_allclose(ds, roundtrip)

    def test_filters_netcdf4_roundtrip(
        self, filter_encoded_roundtrip_netcdf4_file, local_registry
    ):
        filepath = filter_encoded_roundtrip_netcdf4_file["filepath"]
        manifest_store = HDFParser()(f"file://{filepath}", registry=local_registry)
        with (
            xr.open_dataset(filepath) as ds,
            open_manifest_store(manifest_store) as roundtrip,
        ):
            xrt.assert_equal(ds, roundtrip)

    def test_filter_and_cf_roundtrip(
        self, filter_and_cf_roundtrip_hdf5_file, local_registry
    ):
        filepath = filter_and_cf_roundtrip_hdf5_file
        manifest_store = HDFParser()(f"file://{filepath}", registry=local_registry)
        with (
            xr.open_dataset(filepath) as ds,
            open_manifest_store(manifest_store) as roundtrip,
        ):
            xrt.assert_allclose(ds, roundtrip)
            assert (
                ds["temperature"].encoding["_FillValue"]
                == roundtrip["temperature"].encoding["_FillValue"]
            )

    def test_non_coord_dim_roundtrip(self, non_coord_dim, local_registry):
        manifest_store = HDFParser()(f"file://{non_coord_dim}", registry=local_registry)
        with (
            xr.open_dataset(non_coord_dim) as ds,
            open_manifest_store(manifest_store) as roundtrip,
        ):
            xrt.assert_equal(ds, roundtrip)

    @requires_icechunk
    def test_cf_fill_value_roundtrip(
        self, tmp_path, cf_fill_value_hdf5_file, local_registry
    ):
        cf_fill_value_hdf5_url = f"file://{cf_fill_value_hdf5_file}"
        parser = HDFParser()
        with xr.open_dataset(cf_fill_value_hdf5_file, engine="h5netcdf") as ds:
            if ds["data"].dtype in [float, object]:
                pytest.xfail(
                    "TODO: fix handling fixed-length and structured type fill value"
                    " encoding in xarray zarr parser."
                )
            with open_virtual_dataset(
                url=cf_fill_value_hdf5_url,
                registry=local_registry,
                parser=parser,
            ) as vds:
                roundtrip = roundtrip_as_in_memory_icechunk(
                    vds, tmp_path, decode_times=False
                )
                xrt.assert_equal(ds, roundtrip)
