"""Run direction3 QueryContextRefiner tests + regressions on 168 without pytest."""
import importlib.util
import sys
import traceback
from pathlib import Path

REPO = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod")
sys.path.insert(0, str(REPO))

files = [
    REPO / "test/contracts/test_direction3_query_refiner.py",
    REPO / "test/contracts/test_direction2_redhf.py",
    REPO / "test/contracts/test_direction2_tinyformer.py",
    REPO / "test/contracts/test_direction1_input_resampler.py",
    REPO / "test/contracts/test_direction1_input_deformer.py",
]
passed = failed = 0
for f in files:
    spec = importlib.util.spec_from_file_location(f.stem, f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    n_pass = n_fail = 0
    for name in sorted(dir(mod)):
        if name.startswith("test_") and callable(getattr(mod, name)):
            try:
                getattr(mod, name)()
                print("PASS", name, flush=True)
                passed += 1; n_pass += 1
            except Exception:
                print("FAIL", name, flush=True)
                traceback.print_exc()
                failed += 1; n_fail += 1
    print(f"== {f.name}: {n_pass} passed, {n_fail} failed ==", flush=True)
print(f"SUMMARY: {passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
