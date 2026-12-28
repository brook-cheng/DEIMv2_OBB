"""Sequential YAMLConfig loads must not leak top-level overrides.""" 

from pathlib import Path

from engine.core import YAMLConfig
from engine.core.yaml_utils import load_config

REPO_ROOT = Path(__file__).resolve().parents[2]
CFG_DIR = REPO_ROOT / "configs/custom_obb/dota15"


def test_default_load_config_does_not_share_top_level_dict():
    first = load_config(str(CFG_DIR / "s_fz_rep3_cls6_168_d2_redhf.yml"))
    second = load_config(str(CFG_DIR / "s_fz_rep3_cls6_168.yml"))
    assert first["DEIM"]["redhf"] == "ReDHF"
    assert second["DEIM"].get("redhf") in (None, "")
    assert second["output_dir"].endswith("dota15_cls6_s_fz")


def test_sequential_yamlconfig_keeps_alternative_neck_adapters_isolated():
    d7 = YAMLConfig(str(CFG_DIR / "s_fz_rep3_cls6_168_d7_hfsp.yml")).global_cfg
    assert d7["DEIM"]["hfsp"] == "HFSPAdapter"
    assert d7["DEIM"].get("fbrt") in (None, "")

    d8 = YAMLConfig(str(CFG_DIR / "s_fz_rep3_cls6_168_d8_fbrt.yml")).global_cfg
    assert d8["DEIM"]["fbrt"] == "FBRTAdapter"
    assert d8["DEIM"].get("hfsp") in (None, "")

    # Loading a configuration with optional keys after scheme configs must
    # not inherit those keys into the shared baseline / direction-config view.
    baseline = YAMLConfig(str(CFG_DIR / "s_fz_rep3_cls6_168.yml")).global_cfg
    assert baseline["DEIM"].get("hfsp") in (None, "")
    assert baseline["DEIM"].get("fbrt") in (None, "")
    assert baseline["DEIMTransformer"].get("tiny_query_quota") in (None, False)
    assert baseline["DEIMCriterion"].get("use_gaussian_loss") in (None, False)
