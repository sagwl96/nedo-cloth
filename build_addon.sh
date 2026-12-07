#!/usr/bin/env bash
# Assemble the NeDO Cloth extension: add-on + bundled nedo_wgpu + runtime wheels (no numpy), then
# let Blender build one zip per platform.  Usage: ./build_addon.sh [blender]  -> dist/*.zip
set -euo pipefail
cd "$(dirname "$0")"
BLENDER=${1:-blender}
STAGE=$(mktemp -d)/nedo_cloth
mkdir -p "$STAGE/wheels" dist
cp nedo_cloth/*.py nedo_cloth/blender_manifest.toml LICENSE NOTICE "$STAGE/"
cp -r nedo_wgpu "$STAGE/nedo_wgpu"
find addon_wheels -name '*.whl' ! -name 'numpy-*' -exec cp {} "$STAGE/wheels/" \;
"$BLENDER" --factory-startup --command extension build --split-platforms \
  --source-dir "$STAGE" --output-dir dist
ls -la dist
