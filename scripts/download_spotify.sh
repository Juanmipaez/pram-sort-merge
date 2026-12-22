#!/bin/sh
# Spotify charts (Kaggle, no login needed) -> data/raw/spotify/charts.csv
set -eu
cd "$(dirname "$0")/.."
url=https://www.kaggle.com/api/v1/datasets/download/dhruvildave/spotify-charts
mkdir -p data/raw/spotify
[ -f data/raw/spotify.zip ] || { curl -fL --retry 3 -o data/raw/spotify.zip.part "$url"; mv data/raw/spotify.zip.part data/raw/spotify.zip; }
unzip -n data/raw/spotify.zip '*.csv' -d data/raw/spotify
