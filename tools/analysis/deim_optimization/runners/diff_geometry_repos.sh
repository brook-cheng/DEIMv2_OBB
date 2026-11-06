#!/usr/bin/env bash
A=/mnt/d/cx/thired/deimv2_daod
B=/mnt/d/cx/projects/01_DigitalSurveryCv2D/code/dl_momvc_v2/third_party/deimv2_obb
echo "=== obb_geometry diff ==="
diff "$A/engine/deim/obb_geometry.py" "$B/engine/deim/obb_geometry.py" | head -80
echo "=== postprocessor diff ==="
diff "$A/engine/deim/postprocessor.py" "$B/engine/deim/postprocessor.py" | head -60
echo "=== obb_transforms diff ==="
diff "$A/engine/data/transforms/obb_transforms.py" "$B/engine/data/transforms/obb_transforms.py" | head -80
