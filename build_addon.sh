#!/usr/bin/env bash
# Assemble the NeDO Cloth extension: add-on + bundled nedo_solver + runtime wheels (no numpy), then
# let Blender build one zip per platform.  Usage: ./build_addon.sh [blender]  -> dist/*.zip
set -euo pipefail
cd "$(dirname "$0")"
BLENDER=${1:-blender}
STAGE=$(mktemp -d)/nedo_cloth
mkdir -p "$STAGE/wheels" dist
cp nedo_cloth/*.py nedo_cloth/blender_manifest.toml LICENSE NOTICE "$STAGE/"
cp -r nedo_solver "$STAGE/nedo_solver"
for plat in manylinux_2_28_x86_64 win_amd64; do  # Warp (NVIDIA CUDA device): >100 MB, so not kept in git
  ls addon_wheels/warp_lang-1.18.0-*"$plat".whl >/dev/null 2>&1 || python3 -m pip download -q --only-binary=:all: \
    --no-deps --python-version 3.13 --platform "$plat" warp-lang==1.18.0 -d addon_wheels
done
find addon_wheels -name '*.whl' ! -name 'numpy-*' -exec cp {} "$STAGE/wheels/" \;
"$BLENDER" --factory-startup --command extension build --split-platforms \
  --source-dir "$STAGE" --output-dir dist
ls -la dist
