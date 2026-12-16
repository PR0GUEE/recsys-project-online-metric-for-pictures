#!/bin/sh
set -eu
dest="${1:?pass an external data directory}"
mkdir -p "$dest"
cd "$dest"
zen=https://zenodo.org/records/15236546/files
for part in trial-metadata fixation-data mouse-movement-data; do
    curl -fsSL --retry 3 "$zen/$part.zip?download=1" -o "$part.zip"
done
v1=https://github.com/andyed/attentional-foraging/releases/download/allserp-v1.1.1
main=adserp_aois_by_trial_id_typed_gapfill.csv
curl -fsSL --retry 3 "$v1/$main" -o "$main"
curl -fsSL --retry 3 "$v1/adserp_aois_by_trial_id_typed.csv" -o tight.csv
curl -fsSL --retry 3 "$v1/adserp_aois_by_trial_id_organic_hybrid.csv" -o hybrid.csv
curl -fsSL --retry 3 'https://raw.githubusercontent.com/andyed/attentional-foraging/240c89ba928eb3bc0d5299602c4d2df7490b9f66/scripts/output/allserp_coordinates/geometry.json' -o geometry.json
