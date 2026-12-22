#!/bin/sh
# U.S. domestic flights 2009-2018 (Kaggle, no login needed) -> data/raw/flights/*.csv
set -eu
cd "$(dirname "$0")/.."
url=https://www.kaggle.com/api/v1/datasets/download/yuanyuwendymu/airline-delay-and-cancellation-data-2009-2018
mkdir -p data/raw/flights
[ -f data/raw/flights.zip ] || { curl -fL --retry 3 -o data/raw/flights.zip.part "$url"; mv data/raw/flights.zip.part data/raw/flights.zip; }
unzip -n data/raw/flights.zip '*.csv' -d data/raw/flights
