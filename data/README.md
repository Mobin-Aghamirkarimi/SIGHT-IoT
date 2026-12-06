# Third-party data

## D1: greenhouse series (not distributed)

Source: W. D. Abdullah, M. I. Lafta, "IoT Agriculture 2024", Kaggle,
https://www.kaggle.com/datasets/wisam1985/iot-agriculture-2024 (file `IoTProcessed_Data.csv`, 37,922 rows); described
in M. I. Lafta, W. D. Abdullah, "Revolutionizing Agriculture: IoT Empowered Smart Greenhouses for Enhanced
Productivity", Samarra J. Pure Appl. Sci. 6(2):232-241, 2024, doi:10.54153/sjpas.2024.v6i2.837.
Licence: CC BY-ND 4.0. The licence does not allow sharing adapted material, so neither the source file nor any file
derived from its rows is part of this artifact. They are rebuilt locally:

```
bash data/fetch_d1.sh                 # Kaggle client with an API token, or put the file into data/raw/ by hand
.venv/bin/python data/derive_d1.py    # data/d1_series/{burst,chronic}/IoT_Cleaned_ForLLM.csv
.venv/bin/python data/prepare_inputs.py   # frozen work orders and reference files of runner/ and followup/
```

(`bash reproduce.sh data` runs the three steps.) `data/SHA256SUMS` holds the SHA-256 of the source file and of the two
derived series; `prepare_inputs.py` checks the 143 frozen input files against `channel_study/frozen.sha256`.
A different version of the source file is refused.

`derive_d1.py` drops rows without a timestamp, sorts by time, drops exact duplicates, keeps the hour, merges the
one-hot actuator columns into ON/OFF labels and simulates the two loss regimes with the locked parameters in
`data/d1_series/<regime>/network_sim_params.json` (two-state channel, seed 42). The parameters were chosen by the
rule recorded in each file (`selection_rule`, Appendix C of the paper), so that 5 to 12 % of the readings of the
evaluation period are stale.

Derived D1 row files are not redistributed. The row tables of an independent second implementation
(`rows_burst.csv` and `rows_chronic.csv`) are omitted; their SHA-256 digests are recorded in
`runner/tests/reference/REFERENCE_SHA256.json` and checked by `runner/tests/test_reference_rows.py` once D1 is
rebuilt locally. Only short single-reading prompt snapshots (`runner/tests/snapshots/`) are kept as formatting
fixtures.

## D2-P: Autonomous Greenhouse Challenge, second edition (included, CC0)

S. Hemming, F. de Zwart, A. Elings, A. Petropoulou, I. Righini, Autonomous Greenhouse Challenge, Second Edition
(2019), 4TU.ResearchData, doi:10.4121/uuid:88d22c60-21b3-4ea8-90db-20249a5be2a7. Licence CC0.
`runner/plugins_data/agc2019_reference_sensors.csv` holds six sensor channels of compartment Reference;
`python make_plugin_data.py agc <extracted folder>` (in `runner/`) rebuilds it and
`python make_plugin_data.py check` checks its SHA-256.

## LoED: The LoRaWAN at the Edge Dataset (link sequence included, CC BY 4.0)

L. Bhatia, M. Breza, R. Marfievici, J. A. McCann, "LoED: The LoRaWAN at the Edge Dataset", Proc. 3rd Workshop on Data
Acquisition to Analysis (DATA '20), 2020, doi:10.1145/3419016.3431491; Zenodo, doi:10.5281/zenodo.4121430.
Licence CC BY 4.0. `runner/plugins_data/loed_link_T3_delivery.csv` is the delivery sequence of one uplink
(gateway `0000024b0b031c97`, device `14000006`). The archive `LoED_LoRaWAN_at_edge_dataset.zip` (398 MB) is downloaded
by `real_links/run.sh` and `channel_study/run.sh` (or given with `NETSTUDY_ARCHIVE=<zip>` /
`--archive <zip>`), and its SHA-256 is checked before every use.
