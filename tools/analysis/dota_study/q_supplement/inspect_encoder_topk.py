"""Read-only inspection of out/dota_study/encoder_topk_full_corrected.json."""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path("/mnt/d/cx/thired/deimv2_daod")


def main() -> None:
    p = REPO / "out/dota_study/encoder_topk_full_corrected.json"
    j = json.loads(p.read_text(encoding="utf-8"))
    print("top-level keys:", list(j))
    for k, v in j.items():
        if isinstance(v, dict):
            print(f"  {k}: dict keys={list(v)[:8]}")
        elif isinstance(v, list):
            print(f"  {k}: list len={len(v)} first={json.dumps(v[0], ensure_ascii=False)[:300] if v else None}")
        else:
            print(f"  {k}: {type(v).__name__} = {str(v)[:120]}")
    s = j.get("summary")
    if isinstance(s, dict):
        print("\nsummary keys:", list(s))
        bs = s.get("by_size")
        if isinstance(bs, dict):
            for b, d in bs.items():
                print(f"  by_size[{b}] = {json.dumps(d, ensure_ascii=False)[:200]}")


if __name__ == "__main__":
    main()
