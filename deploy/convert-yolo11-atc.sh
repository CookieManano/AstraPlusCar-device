#!/usr/bin/env bash
# Convert an Ultralytics YOLO11 ONNX export (nms=False) for Ascend 310B4.
# Usage: convert-yolo11-atc.sh /path/to/yolo11n.onnx [output-prefix] [soc-version]
set -euo pipefail
if [ "$#" -lt 1 ] || [ "$#" -gt 3 ]; then
  echo "Usage: $0 yolo11n.onnx [output-prefix] [Ascend310B4]" >&2
  exit 2
fi
ONNX=$(readlink -f "$1")
OUTPUT=${2:-yolo11n}
SOC=${3:-Ascend310B4}
if [ ! -f "$ONNX" ]; then
  echo "ONNX model not found: $ONNX" >&2
  exit 1
fi
# ATC uses the system Python. CANN 7.0 conversion needs decorator, sympy,
# scipy and psutil in that interpreter in addition to the toolkit packages.
# On the 7.5 GB vehicle, YOLO11n compilation needs more than 6 GB of memory;
# run it with a larger host or enough swap, and stop the phone service first.
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
atc --model="$ONNX" --framework=5 --output="$OUTPUT" --soc_version="$SOC" \
    --input_shape="images:1,3,640,640" --precision_mode=allow_fp32_to_fp16
