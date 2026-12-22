"""
tests/make_fixture.py
=====================
Жинхэнэ өгөгдөлгүйгээр pipeline-ийг шалгах зориулалттай синтетик
PT өгөгдөл + fold design үүсгэнэ. Зөвхөн тест/CI-д хэрэглэнэ.

python tests/make_fixture.py <out_dir> [n_projects] [n_feat]
"""
import json
import os
import sys

import torch
from torch_geometric.data import Data

REL = {"Generalization": 0, "Realization": 1,
       "Association": 2, "Dependency": 3}


def make_project(name: str, n: int, n_feat: int, seed: int) -> Data:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, n_feat, generator=g)

    # y: 0 / 1 / -1 (unlabeled). base rate ~24%
    r = torch.rand(n, generator=g)
    y = torch.zeros(n, dtype=torch.long)
    y[r < 0.24] = 1
    y[torch.rand(n, generator=g) < 0.38] = -1      # ~38% unlabeled

    # Ирмэг: зарим node нь зөвхөн гарах ирмэгтэй (in-degree 0 тест)
    n_e = max(1, int(n * 1.5))
    src = torch.randint(0, n, (n_e,), generator=g)
    dst = torch.randint(0, n, (n_e,), generator=g)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    ei = torch.stack([src, dst])
    et = torch.randint(0, 4, (ei.size(1),), generator=g)
    ec = torch.randint(1, 5, (ei.size(1),))

    d = Data(x=x, y=y, edge_index=ei, num_nodes=n)
    d.edge_type = et
    d.edge_count = ec
    d.edge_attr = torch.nn.functional.one_hot(et, num_classes=4).float()
    d.rel_type_to_id = dict(REL)
    d.feature_names = [f"f{i}" for i in range(n_feat)]
    return d


def main() -> None:
    out = sys.argv[1] if len(sys.argv) > 1 else "fixture"
    n_proj = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    n_feat = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    os.makedirs(out, exist_ok=True)

    families = [f"proj{i}" for i in range(n_proj)]
    for i, fam in enumerate(families):
        # нэг family-д 1-2 release
        for rel_i in range(1 + (i % 2)):
            name = f"{fam}-1.{rel_i}"
            d = make_project(name, 60 + 10 * i, n_feat, seed=100 + i * 7 + rel_i)
            torch.save(d, os.path.join(out, f"{name}.pt"))

    # fold design: family-уудыг fold-уудад тараана
    n_folds = 4
    folds = {str(k + 1): {"families": families[k::n_folds]}
             for k in range(n_folds)}
    with open(os.path.join(out, "fold_design.json"), "w", encoding="utf-8") as f:
        json.dump({"folds": folds}, f, indent=2)

    print(f"[fixture] {out}: {n_proj} family, {n_folds} fold, {n_feat} feature")


if __name__ == "__main__":
    main()
