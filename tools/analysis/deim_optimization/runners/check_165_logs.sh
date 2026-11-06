#!/usr/bin/env bash
ssh -o ConnectTimeout=8 -o BatchMode=yes cx@192.168.1.165 '
  echo "=== dirs ==="
  ls -d /home/cx/cx_dir/projects/deimv2_daod/outputs/jyz* 2>/dev/null | head
  echo "=== log files ==="
  find /home/cx/cx_dir/projects/deimv2_daod/outputs -maxdepth 2 -name "log.txt" -path "*jyz*" 2>/dev/null | head
  echo "=== last test_mAP50 ==="
  grep -h "test_mAP50" /home/cx/cx_dir/projects/deimv2_daod/outputs/jyz*/log.txt 2>/dev/null | tail -2
' 2>&1 | tail -20
