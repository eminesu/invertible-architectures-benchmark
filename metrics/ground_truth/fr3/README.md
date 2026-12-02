# Shared FR3 ground truth

The exact posterior draws for the committed FR3 conditions (`metrics/conditions/fr3_*.npz`), generated
once with `python -m robot_ik.scripts.generate_gt <task> --split <split> --device cuda` on an RTX 3060
Laptop (see `docs/reports/2026-11-11_fr3-fmpe.md`). Every FR3 model is scored against these four files.
Do not generate your own: regenerated files have the same names but different contents (other seed,
other machine), so results scored against them are not comparable.

Install them into the evaluator's cache before scoring anything on FR3:

```bash
bash scripts/install_fr3_ground_truth.sh
```

The script copies the files into `metrics/cache/` (git-ignored, where `metrics.evaluate` looks for them)
and checks each sha256. If a file of the same name already exists there with another hash, it stops and
leaves it alone; move it away and run the script again. Result JSONs written by `metrics/evaluate.py`
record the hash of the file used in `gt_sha256`.

| File | Set | Poses | Size (bytes) | sha256 |
|---|---|---|---|---|
| `gt_fr3_6d_n1000_s777_3297457ebd.npz` | `fr3_6d` val | 200 | 11,227,802 | `28a1c3cb09ac0a98cae41165ac7a991bba47eb861bd69ce3c205756b9dcefe3b` |
| `gt_fr3_6d_n1000_s777_fb7720ec0b.npz` | `fr3_6d` test | 1000 | 56,125,402 | `711109df632d22444df9f80fbe87ac994d71687e44c6b6796eddaa4777c01063` |
| `gt_fr3_5d_n1000_s777_068e186e5c.npz` | `fr3_5d` val | 200 | 11,223,002 | `90a6fa733143b6a1d8da5679857a327beca5bf08ccf8d80f7751bd0fc384182a` |
| `gt_fr3_5d_n1000_s777_f0b43cd65f.npz` | `fr3_5d` test | 1000 | 56,101,402 | `bf60146d296ef6541c2f33224b26f9c6bcebe5604c4e62ef4b207fa99b80ecc8` |
