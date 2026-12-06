#!/usr/bin/env bash
# Install the shared FR3 ground truth (metrics/ground_truth/fr3/) into the evaluator's cache
# (metrics/cache/) and check every sha256. Never overwrites a cache file with a different hash.
#
#   bash scripts/install_fr3_ground_truth.sh

set -euo pipefail
cd "$(dirname "$0")/.."

SRC=metrics/ground_truth/fr3
DST=metrics/cache

if command -v sha256sum >/dev/null 2>&1; then
    hash_of() { sha256sum "$1" | cut -d' ' -f1; }
else
    hash_of() { shasum -a 256 "$1" | cut -d' ' -f1; }
fi

mkdir -p "$DST"
status=0
while read -r name expected; do
    src="$SRC/$name"
    dst="$DST/$name"
    if [[ ! -f "$src" ]]; then
        echo "[missing ] $src"; status=1; continue
    fi
    if [[ "$(hash_of "$src")" != "$expected" ]]; then
        echo "[bad copy] $src does not have the expected sha256"; status=1; continue
    fi
    if [[ -f "$dst" ]]; then
        if [[ "$(hash_of "$dst")" == "$expected" ]]; then
            echo "[ok      ] $dst already installed"
        else
            echo "[conflict] $dst exists with another sha256; move it away and rerun (left unchanged)"
            status=1
        fi
        continue
    fi
    cp "$src" "$dst"
    if [[ "$(hash_of "$dst")" == "$expected" ]]; then
        echo "[installed] $dst"
    else
        echo "[failed  ] $dst: hash mismatch after copy"; rm -f "$dst"; status=1
    fi
done <<'EOF'
gt_fr3_6d_n1000_s777_3297457ebd.npz 28a1c3cb09ac0a98cae41165ac7a991bba47eb861bd69ce3c205756b9dcefe3b
gt_fr3_6d_n1000_s777_fb7720ec0b.npz 711109df632d22444df9f80fbe87ac994d71687e44c6b6796eddaa4777c01063
gt_fr3_5d_n1000_s777_068e186e5c.npz 90a6fa733143b6a1d8da5679857a327beca5bf08ccf8d80f7751bd0fc384182a
gt_fr3_5d_n1000_s777_f0b43cd65f.npz bf60146d296ef6541c2f33224b26f9c6bcebe5604c4e62ef4b207fa99b80ecc8
EOF

if [[ $status -ne 0 ]]; then
    echo "FR3 ground truth NOT fully installed (see above)."
    exit 1
fi
echo "FR3 ground truth installed and verified in $DST."
