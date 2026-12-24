"""Run scheme-2 + scheme-1 contract test functions without pytest on 168."""
import importlib.util
import sys
import traceback
from pathlib import Path

REPO = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod")
sys.path.insert(0, str(REPO))

files = [
    REPO / "test/contracts/test_direction1_input_deformer.py",
    REPO / "test/contracts/test_direction1_input_resampler.py",
]
passed = failed = 0
for f in files:
    spec = importlib.util.spec_from_file_location(f.stem, f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in dir(mod):
        if name.startswith("test_") and callable(getattr(mod, name)):
            try:
                getattr(mod, name)()
                print("PASS", name, flush=True)
                passed += 1
            except Exception:
                print("FAIL", name, flush=True)
                traceback.print_exc()
                failed += 1
print(f"SUMMARY: {passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
