import re
from collections import Counter
from pathlib import Path

D = Path("/data/cx_dir/project_data/model_test/small_cls6")
pat = re.compile(r"^(?P<name>.+)__1__(?P<left>\d+)___(?P<up>\d+)$")
for split in ("train_1024", "val_1024"):
    lb = D / split / "labelTxt"
    files = sorted(lb.glob("*.txt"))
    bad = []
    src = set()
    lefts = []; ups = []
    for f in files:
        m = pat.match(f.stem)
        if not m:
            bad.append(f.name); continue
        src.add(m.group("name")); lefts.append(int(m.group("left"))); ups.append(int(m.group("up")))
    size = sum(f.stat().st_size for f in files)
    print(split, "labels", len(files), "size_MB", round(size/1e6, 1), "bad", len(bad), "source_images", len(src),
          "left_minmax", (min(lefts), max(lefts)) if lefts else None, "up_minmax", (min(ups), max(ups)) if ups else None)
    if bad: print(" bad sample", bad[:5])
    print(" source sample", sorted(src)[:5])
# check image files vs label files stem match
for split in ("train_1024", "val_1024"):
    imgs = {p.stem for p in (D / split / "images").glob("*") if p.is_file()}
    labs = {p.stem for p in (D / split / "labelTxt").glob("*.txt")}
    print(split, "img_count", len(imgs), "lab_count", len(labs), "only_img", len(imgs-labs), "only_lab", len(labs-imgs))
