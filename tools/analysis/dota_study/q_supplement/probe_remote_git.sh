#!/bin/bash
cd /home/cx/cx_dir/projects/deimv2_daod
echo "=== HEAD / branch ==="
git branch --show-current
git log -3 --oneline
echo "=== status (all) ==="
git status --porcelain=v1 -uall
echo "=== stash ==="
git stash list | head -10
echo "=== remotes ==="
git remote -v
echo "=== local vs origin/dev ==="
git rev-list --left-right --count HEAD...origin/dev 2>/dev/null || echo "no origin/dev"
echo "=== untracked file sizes ==="
for f in $(git ls-files --others --exclude-standard); do
    ls -lh "$f" 2>/dev/null | awk '{print $5, $9}'
done | head -30
