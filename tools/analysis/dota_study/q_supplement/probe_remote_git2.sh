#!/bin/bash
cd /home/cx/cx_dir/projects/deimv2_daod
echo "=== HEAD ==="
git log -1 --format='%h %ci %s'
echo "=== origin/dev ==="
git log -1 --format='%h %ci %s' origin/dev
echo "=== left-right HEAD...origin/dev ==="
git rev-list --left-right --count HEAD...origin/dev
echo "=== is HEAD ancestor of origin/dev ==="
if git merge-base --is-ancestor HEAD origin/dev; then echo YES; else echo NO; fi
echo "=== commits in origin/dev not in HEAD ==="
git log --oneline HEAD..origin/dev | head -5
