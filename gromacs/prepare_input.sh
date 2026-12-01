#!/usr/bin/env bash
# Make the benchmark input (bench.tpr) ONCE. Every configuration then runs this same
# file, so only the build differs between measurements (like model.gguf for llama).
#
# Usage: gromacs/prepare_input.sh <path/to/gmx> [size] [output.tpr]
#   size = water box of the official GROMACS benchmark set, in thousands of atoms:
#          0024, 0048, 0096 (default), 0192, ...  (water_GMX50_bare, PME)
# Writes gromacs/bench.tpr (or output.tpr) and its .sha256 beside it.
set -euo pipefail

GMX="$1"
SIZE="${2:-0096}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${3:-$HERE/bench.tpr}"
DL="${GROMACS_DOWNLOAD_DIR:-$HERE/download}"
SRC="$DL/water-cut1.0_GMX50_bare/$SIZE"
WATER_SHA256="2219c10acb97787f80f6638132bad3ff2ca1e68600eef1bc8b89d9560e74c66a"

mkdir -p "$DL"
checksum=(sha256sum)
command -v sha256sum >/dev/null || checksum=(shasum -a 256)
archive="$DL/water_GMX50_bare.tar.gz"
if [ ! -f "$archive" ]; then
    curl -sSfL -o "$archive.part" https://ftp.gromacs.org/pub/benchmarks/water_GMX50_bare.tar.gz
    printf '%s  %s\n' "$WATER_SHA256" "$archive.part" | "${checksum[@]}" -c -
    mv -f "$archive.part" "$archive"
else
    printf '%s  %s\n' "$WATER_SHA256" "$archive" | "${checksum[@]}" -c -
fi
if [ ! -s "$SRC/conf.gro" ] || [ ! -s "$SRC/topol.top" ]; then
    tar -xzf "$archive" -C "$DL"
fi

"$GMX" grompp -f "$HERE/bench.mdp" -c "$SRC/conf.gro" -p "$SRC/topol.top" \
    -o "$OUT" -po "$DL/mdout_$SIZE.mdp" -maxwarn 0 > "$DL/grompp_$SIZE.log" 2>&1
echo "water_GMX50_bare/$SIZE" > "$OUT.info"
(cd "$(dirname "$OUT")" && "${checksum[@]}" "$(basename "$OUT")") | tee "$OUT.sha256"
