#!/usr/bin/env bash
# Download the D1 source file (Kaggle dataset wisam1985/iot-agriculture-2024, CC BY-ND 4.0) into data/raw/
# and check its SHA-256. Needs the Kaggle command-line client with an API token (https://www.kaggle.com/docs/api);
# without it, download the dataset in a browser and put IoTProcessed_Data.csv into data/raw/.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAW="$HERE/raw"; FILE="$RAW/IoTProcessed_Data.csv"
mkdir -p "$RAW"
if [ ! -s "$FILE" ]; then
  if command -v kaggle >/dev/null 2>&1; then
    kaggle datasets download -d wisam1985/iot-agriculture-2024 -p "$RAW" --unzip
    [ -s "$FILE" ] || FILE_FOUND="$(find "$RAW" -name IoTProcessed_Data.csv | head -n 1)"
    [ -s "$FILE" ] || { [ -n "${FILE_FOUND:-}" ] && mv "$FILE_FOUND" "$FILE"; }
  else
    echo "The Kaggle client is not installed. Download https://www.kaggle.com/datasets/wisam1985/iot-agriculture-2024"
    echo "and place IoTProcessed_Data.csv in $RAW/, then run this script again."; exit 1
  fi
fi
want="$(awk '$2=="raw/IoTProcessed_Data.csv"{print $1}' "$HERE/SHA256SUMS")"
have="$(sha256sum "$FILE" | awk '{print $1}')"
[ "$want" = "$have" ] || { echo "SHA-256 of $FILE differs: $have (expected $want)"; exit 1; }
echo "IoTProcessed_Data.csv: SHA-256 OK"
