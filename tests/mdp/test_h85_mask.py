import ast
from pathlib import Path
from types import SimpleNamespace

import torch


def test_only_stair_columns_disable_tracking():
    # Exercise the pure column mapping without starting Kit.
    source = Path("source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/as2w_piperx_headmount_h85d435/low_level/ab_cfg.py")
    tree = ast.parse(source.read_text(encoding="utf8"))
    tree.body = [node for node in tree.body if getattr(node, "name", "") == "column_mask"]
    namespace = {"torch": torch}
    exec(compile(tree, str(source), "exec"), namespace)
    names = ["flat", "pyramid_stairs", "random_rough", "pyramid_stairs_inv", "slope"]
    generator = SimpleNamespace(num_cols=5, sub_terrains={k: SimpleNamespace(proportion=1) for k in names})
    assert namespace["column_mask"](generator, "cpu").tolist() == [True, False, True, False, True]
