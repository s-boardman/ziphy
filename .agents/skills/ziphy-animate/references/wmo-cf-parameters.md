# WMO ID & CF Parameter Reference

`ziphy` resolves `-p / --param` using:
1. Exact or case-insensitive dataset variable name
2. Dataset attributes (`GRIB_paramId`, `paramId`, `wmo_id`, `wmo_code`, `grib_param_id`, GRIB2 `discipline`/`parameterCategory`/`parameterNumber`, `standard_name`, `GRIB_cfName`, `long_name`)
3. `cf_xarray` lookup
4. Built-in WMO ↔ CF crosswalk registry (shown below)

| Parameter | WMO / ecCodes ID | GRIB2 Triplet | CF `standard_name` | Common Short Names |
| :--- | :--- | :--- | :--- | :--- |
| 2m Air Temperature | `167` | `0-0-0` | `air_temperature` | `t2m`, `2t`, `tas`, `temp_2m` |
| Air Temperature | `130` | `0-0-0` | `air_temperature` | `t`, `ta`, `temp` |
| 2m Dew Point Temperature | `168` | `0-0-6` | `dew_point_temperature` | `d2m`, `2d`, `tdps` |
| Mean Sea Level Pressure | `151` | `0-3-1` | `air_pressure_at_mean_sea_level` | `msl`, `mslp`, `prmsl`, `psl` |
| Surface Air Pressure | `134` | `0-3-0` | `surface_air_pressure` | `sp`, `ps` |
| 10m Eastward Wind | `165` | `0-2-2` | `eastward_wind` | `u10`, `10u`, `uas` |
| 10m Northward Wind | `166` | `0-2-3` | `northward_wind` | `v10`, `10v`, `vas` |
| Eastward Wind | `131` | `0-2-2` | `eastward_wind` | `u`, `ua`, `ugrd` |
| Northward Wind | `132` | `0-2-3` | `northward_wind` | `v`, `va`, `vgrd` |
| 10m Wind Speed | `207`, `10` | `0-2-1` | `wind_speed` | `si10`, `ws10`, `sfcWind` |
| Total Precipitation | `228`, `228228` | `0-1-8` | `precipitation_amount`, `lwe_thickness_of_precipitation_amount` | `tp`, `pr`, `apcp`, `precip` |
| Precipitation Rate | `260018` | `0-1-52` | `rainfall_rate`, `lwe_precipitation_rate` | `tprate`, `prate` |
| Geopotential | `129` | `0-3-4` | `geopotential` | `z` |
| Geopotential Height | `156` | `0-3-5` | `geopotential_height` | `gh`, `zg`, `hgt` |
| Specific Humidity | `133` | `0-1-0` | `specific_humidity` | `q`, `hus`, `spfh` |
| Relative Humidity | `157` | `0-1-1` | `relative_humidity` | `r`, `rh`, `hur` |
| Total Cloud Cover | `164` | `0-6-1` | `cloud_area_fraction` | `tcc`, `clt`, `cloud_cover` |
| CAPE | `59` | `0-7-6` | `atmosphere_convective_available_potential_energy` | `cape` |
| Sea Surface Temperature | `34` | `10-3-0` | `sea_surface_temperature` | `sst`, `tos` |
| Sea Ice Fraction | `31` | `10-2-0` | `sea_ice_area_fraction` | `siconc`, `ci`, `sic` |
| Snow Depth | `141` | `0-1-11` | `lwe_thickness_of_surface_snow_amount` | `sd`, `snw` |
| Surface Solar Radiation | `169` | `0-4-7` | `surface_downwelling_shortwave_flux_in_air` | `ssrd`, `rsds` |
| TOA Outgoing Longwave | `179` | `0-5-4` | `toa_outgoing_longwave_flux` | `ttr`, `olr`, `rlut` |
| TOA Brightness Temp (GOES) | - | `3-1-14` | `toa_brightness_temperature` | `CMI`, `CMI_C13`, `Rad` |
| TOA Reflectance (GOES) | - | `3-1-1` | `toa_bidirectional_reflectance` | `CMI_C02`, `reflectance` |
