# Input files of the added cells

| File | Content | Source and licence |
|---|---|---|
| `agc2019_reference_sensors.csv` | 37,920 five-minute rows: `slot`, `timestamp`, `hour`, `minute`, `Tair` (C), `Rhair` (%), `CO2air` (ppm), `Iglob` (W/m2), `Tout` (C), `Windsp` (m/s) | Autonomous Greenhouse Challenge, Second Edition (2019), compartment Reference, files `Reference/GreenhouseClimate.csv` and `Weather/Weather.csv`. Hemming, S.; de Zwart, H.F.; Elings, A.; Petropoulou, A.; Righini, I. (2020), 4TU.ResearchData, doi:10.4121/uuid:88d22c60-21b3-4ea8-90db-20249a5be2a7. Licence CC0. |
| `loed_link_T3_delivery.csv` | 37,580 rows: `slot`, `delivered` (1 = the frame of that counter slot was received) | LoED: The LoRaWAN at the Edge Dataset. L. Bhatia, M. Breza, R. Marfievici, J. A. McCann, Proc. DATA '20; Zenodo, doi:10.5281/zenodo.4121430. Licence CC BY 4.0. Link: gateway `0000024b0b031c97`, device address `14000006`, SF12, first frame 2020-04-25 01:02:07 UTC, 15,404 frames received over 37,580 counter slots (loss 59.01%). |

Rows of the AGC file: the first 37,920 rows (16 Dec 2019 00:00 to 25 Apr 2020 21:45) in which the six sensor columns and the
three actuator columns `VentLee`, `PipeLow`, `AssimLight` are all present; values unchanged (seven physically impossible
values are kept as recorded). The recorded actuator states are not used: the actuator states of D2-P are given by the
declared rule (`estimator_d2.rule`).

Selection of the link: among the LoED uplinks with a 300 s reporting period whose continuous frame-counter segment covers
37,500 to 37,919 slots (20 links), the one whose loss rate is closest to that of the simulated chronic regime (57.32%).
Frames are CRC-valid uplink data frames; repeated counters are dropped; a counter step of s means s - 1 frames were not
received by this gateway. The link is used as it is (no circular extension). It is one selected link and is not
representative of LoRaWAN links in general.

Both files are rebuilt from the published archives with `python make_plugin_data.py agc <folder>` and
`python make_plugin_data.py loed <folder>`; `python make_plugin_data.py check` compares their SHA-256 with the values in
that script. The selection over all links is described above; the script re-derives the selected link only.
