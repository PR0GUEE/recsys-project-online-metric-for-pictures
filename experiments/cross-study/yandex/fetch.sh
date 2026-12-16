#!/bin/sh
set -eu
dest="${1:?pass an external data directory}"
mkdir -p "$dest"
cd "$dest"
base=https://raw.githubusercontent.com/mdodsworth/yandex/1b447715a53404c035d986d75d21319e62ee5709/sample-logs/input
for name in queries metadata clicks; do
    curl -fsSL "$base/$name/part-m-00000" -o "$name.tsv"
done
shasum -a 256 -c <<'CHECK'
6b71e126e8a156b97d2f30abe61ad29871bc56e4e98a24a29d595e4c4428bf26  clicks.tsv
fb31b7d8c24fa903aeec3feef00bf1abf358ad44a7a3d32b85387cfc3f9bbab5  metadata.tsv
18360c786af4140a3d83f9735b9130d71c479b8a3e678c7535d430e29713157d  queries.tsv
CHECK
