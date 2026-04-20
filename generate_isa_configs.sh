#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"

TEMPLATE="cases/naca0012/config_isa_aoa_template.json"
OUT_DIR="cases/naca0012"

if [ ! -f "$TEMPLATE" ]; then
  echo "Missing template: $TEMPLATE"
  exit 1
fi

angles=(-14 -12 -10 -8 -6 -4 -2 0 4 6 8 10 12 14)

for aoa in "${angles[@]}"; do
  if [ "$aoa" -lt 0 ]; then
    label="m${aoa#-}"
  elif [ "$aoa" -gt 0 ]; then
    label="p${aoa}"
  else
    label="0"
  fi

  out_file="$OUT_DIR/config_isa_aoa_${label}.json"
  sed "s/__AOA__/$aoa/g" "$TEMPLATE" > "$out_file"
  python3 -m json.tool "$out_file" > /dev/null
  echo "Generated $out_file"
done

echo "Done. Generated ${#angles[@]} config files."