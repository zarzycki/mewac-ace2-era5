# ACE2-ERA5 - full list of requestable output variables

This is the complete, authoritative `out_names` list pulled directly from
`checkpoint/ace2_era5_ckpt.tar` (`ckpt['stepper']['config']['out_names']`) -
**50 variables**. This is the hard ceiling for `data_writer.names` in any
inference config - nothing outside this list can be requested.
See README.md for the hybrid sigma-pressure level definitions and for
deriving fixed-pressure variables (`PSL`, `U850`, `Z300`, etc.) that aren't
on this list.

## Flat list (checkpoint order)

```
PRESsfc
surface_temperature
air_temperature_0
air_temperature_1
air_temperature_2
air_temperature_3
air_temperature_4
air_temperature_5
air_temperature_6
air_temperature_7
specific_total_water_0
specific_total_water_1
specific_total_water_2
specific_total_water_3
specific_total_water_4
specific_total_water_5
specific_total_water_6
specific_total_water_7
eastward_wind_0
eastward_wind_1
eastward_wind_2
eastward_wind_3
eastward_wind_4
eastward_wind_5
eastward_wind_6
eastward_wind_7
northward_wind_0
northward_wind_1
northward_wind_2
northward_wind_3
northward_wind_4
northward_wind_5
northward_wind_6
northward_wind_7
LHTFLsfc
SHTFLsfc
PRATEsfc
ULWRFsfc
ULWRFtoa
DLWRFsfc
DSWRFsfc
USWRFsfc
USWRFtoa
tendency_of_total_water_path_due_to_advection
TMP850
h500
TMP2m
Q2m
UGRD10m
VGRD10m
```

## Paste-ready for `data_writer.names` (all 50)

```yaml
data_writer:
  names:
    - "PRESsfc"
    - "surface_temperature"
    - "air_temperature_0"
    - "air_temperature_1"
    - "air_temperature_2"
    - "air_temperature_3"
    - "air_temperature_4"
    - "air_temperature_5"
    - "air_temperature_6"
    - "air_temperature_7"
    - "specific_total_water_0"
    - "specific_total_water_1"
    - "specific_total_water_2"
    - "specific_total_water_3"
    - "specific_total_water_4"
    - "specific_total_water_5"
    - "specific_total_water_6"
    - "specific_total_water_7"
    - "eastward_wind_0"
    - "eastward_wind_1"
    - "eastward_wind_2"
    - "eastward_wind_3"
    - "eastward_wind_4"
    - "eastward_wind_5"
    - "eastward_wind_6"
    - "eastward_wind_7"
    - "northward_wind_0"
    - "northward_wind_1"
    - "northward_wind_2"
    - "northward_wind_3"
    - "northward_wind_4"
    - "northward_wind_5"
    - "northward_wind_6"
    - "northward_wind_7"
    - "LHTFLsfc"
    - "SHTFLsfc"
    - "PRATEsfc"
    - "ULWRFsfc"
    - "ULWRFtoa"
    - "DLWRFsfc"
    - "DSWRFsfc"
    - "USWRFsfc"
    - "USWRFtoa"
    - "tendency_of_total_water_path_due_to_advection"
    - "TMP850"
    - "h500"
    - "TMP2m"
    - "Q2m"
    - "UGRD10m"
    - "VGRD10m"
```

Leaving `names` unset entirely (`names: null` / omit the key) also saves all
50 - equivalent to the block above but shorter, and automatically stays
correct if a future checkpoint version adds/removes a variable.

## Grouped by kind

**Near-surface (6):** `TMP2m`, `Q2m`, `UGRD10m`, `VGRD10m`, `PRESsfc`,
`surface_temperature`

**8 hybrid sigma-pressure levels x 4 fields (32)** - index 0 = TOA-most,
index 7 = near-surface (see README.md for the `ak`/`bk` -> pressure
table):
- `air_temperature_0` .. `air_temperature_7`
- `specific_total_water_0` .. `specific_total_water_7`
- `eastward_wind_0` .. `eastward_wind_7`
- `northward_wind_0` .. `northward_wind_7`

**Surface fluxes (3):** `PRATEsfc` (precip rate), `LHTFLsfc` (latent heat),
`SHTFLsfc` (sensible heat)

**Radiation, surface & TOA (6):** `ULWRFsfc`, `ULWRFtoa`, `DLWRFsfc`,
`DSWRFsfc`, `USWRFsfc`, `USWRFtoa`

**Other diagnostics (3):** `tendency_of_total_water_path_due_to_advection`,
`TMP850` (850hPa temperature - the one native fixed-pressure temperature
field), `h500` (500hPa geopotential height)

6 + 32 + 3 + 6 + 3 = **50**.

## Not on this list (inputs only, static/boundary - never predicted)

These 6 are in `in_names` but not `out_names` - they're forcing/boundary
conditions the model consumes every step, not something it produces, so they
can never appear in `data_writer.names`. Pull them from
`forcing_data/forcing_*.nc` directly instead:

```
DSWRFtoa
HGTsfc
global_mean_co2
land_fraction
ocean_fraction
sea_ice_fraction
```

(`HGTsfc` and the hybrid `ak_N`/`bk_N` coefficients from this same file are
exactly what `postprocess_pressure_levels.py` uses to derive
`PSL`/`Z300`/etc.)

## Regenerating this list

If the checkpoint ever changes:

```bash
python3 -c "
import torch, json
ckpt = torch.load('checkpoint/ace2_era5_ckpt.tar', map_location='cpu', weights_only=False)
cfg = ckpt['stepper']['config']
print('out_names:', len(cfg['out_names']))
for n in cfg['out_names']:
    print(n)
"
```
