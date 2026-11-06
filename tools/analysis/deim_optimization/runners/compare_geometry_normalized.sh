#!/usr/bin/env bash
A=/mnt/d/cx/thired/deimv2_daod
B=/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/dl_momvc_v2/third_party/deimv2_obb
for rel in engine/deim/obb_geometry.py engine/deim/postprocessor.py engine/data/transforms/obb_transforms.py; do
  echo "--- $rel"
  sha256sum "$A/$rel" "$B/$rel"
  echo -n "normalized equal? "
  if diff <(tr -d '\r' < "$A/$rel") <(tr -d '\r' < "$B/$rel") >/dev/null; then echo YES; else echo NO; fi
done
