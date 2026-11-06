#!/usr/bin/env bash
ssh -o ConnectTimeout=8 -o BatchMode=yes cx@192.168.1.165 '
ROOT=/home/cx/cx_dir/data/datasets/绝缘子熔断器隔离开关避雷器合并_数据集\(2026_7_31_obb\)
echo "root exists:"; test -d "$ROOT" && echo yes || echo no
echo "=== train labels class counts ==="
if [ -d "$ROOT/labels/train" ]; then
  awk "{c[\$1]++} END {for (k in c) print k, c[k]}" "$ROOT"/labels/train/*.txt 2>/dev/null | sort -n
fi
echo "=== val labels class counts ==="
if [ -d "$ROOT/labels/val" ]; then
  awk "{c[\$1]++} END {for (k in c) print k, c[k]}" "$ROOT"/labels/val/*.txt 2>/dev/null | sort -n
fi
echo "=== classes.txt ==="
cat "$ROOT/classes.txt" 2>/dev/null
' 2>&1 | tail -40
