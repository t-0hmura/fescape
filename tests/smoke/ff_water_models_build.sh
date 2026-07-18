#!/bin/bash
# Build the tiny ACE-ALA-NME systems the force-field / water-model smoke needs, one per (protein FF, water
# model). Needs AmberTools (tleap) on PATH — it is NOT in the fescout runtime env; use an AmberTools env,
# e.g. `conda activate AmberTools24 && bash ff_water_models_build.sh [OUTDIR]`.
# The only thing that varies for fescout's engine is virtual sites: OPC is 4-point (one EPW per water),
# OPC3 / TIP3P are 3-point (none). Systems land in OUTDIR (default: this script's directory).
set -euo pipefail
OUT="${1:-$(cd "$(dirname "$0")" && pwd)}"
mkdir -p "$OUT"; cd "$OUT"
build() {  # name  protein_ff  water_leaprc  box
  cat > "$1.in" <<EOF
source leaprc.protein.$2
source leaprc.water.$3
mol = sequence { ACE ALA NME }
solvatebox mol $4 10.0
addions mol Na+ 0
addions mol Cl- 0
saveamberparm mol $1.parm7 $1.rst7
quit
EOF
  tleap -f "$1.in" > "$1.tleap.log" 2>&1
  [ -f "$1.parm7" ] && echo "built $1.parm7" || { echo "FAILED $1"; tail -5 "$1.tleap.log"; exit 1; }
}
build ff19SB_opc   ff19SB opc   OPCBOX
build ff19SB_opc3  ff19SB opc3  OPC3BOX
build ff14SB_tip3p ff14SB tip3p TIP3PBOX
echo "OK -> $OUT"
