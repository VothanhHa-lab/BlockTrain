#!/usr/bin/env python3
"""Kiem chung doc lap: chay lai MOT seed cua thi nghiem dang ky truoc (unseen_faults.py)
vao thu muc rieng (khong ghi de ket qua goc), roi so AUROC voi log.json goc.

Dung:  BT_DATASET=lifesnaps python kiem_chung_1_seed.py --seed 201
       python kiem_chung_1_seed.py --seed 201          (bo Garmin)
Ket qua: <RUNS_DIR>/kiem_chung_seed<s>/  va bang so sanh in ra man hinh + kiem_chung_seed<s>.csv
Luu y: TensorFlow tren CPU co the khong tat dinh hoan toan, nen chenh lech rat nho (~1e-3) la binh thuong.
"""
import argparse, json, os
import pandas as pd
import pipeline as P
import unseen_faults as U

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=201)
ap.add_argument("--tol", type=float, default=0.005, help="nguong chenh lech AUROC coi la khop")
a0 = ap.parse_args()
U.check_prereg()
orig = os.path.join(P.RUNS_DIR, "unseen_faults", f"seed{a0.seed}", "log.json")
if not os.path.exists(orig):
    raise SystemExit(f"Khong thay ket qua goc: {orig}")
U.OUT = os.path.join(P.RUNS_DIR, f"kiem_chung_seed{a0.seed}")
args = argparse.Namespace(n_train=P.N_TRAIN_DEFAULT, n_val=P.N_VAL_DEFAULT, n_test=P.N_TEST_DEFAULT,
                          batch=32, epochs=100, patience=10, redo=True)
data = P.load_data()
U.run_seed(a0.seed, args, data)
new = json.load(open(os.path.join(U.OUT, f"seed{a0.seed}", "log.json")))["auroc"]
old = json.load(open(orig))["auroc"]
rows = []
for t in old:
    for k in old[t]:
        rows.append(dict(test=t, detector=k, goc=old[t][k], chay_lai=new[t][k], chenh=new[t][k] - old[t][k]))
df = pd.DataFrame(rows)
out = f"kiem_chung_seed{a0.seed}_{P.DATASET}.csv"
df.to_csv(out, index=False)
with pd.option_context("display.width", 160, "display.float_format", "{:.4f}".format):
    print(df.to_string(index=False))
mx = df.chenh.abs().max()
print(f"\nChenh lech AUROC lon nhat: {mx:.4f}  ->  {'KHOP (trong nguong %.3f)' % a0.tol if mx <= a0.tol else 'KHONG KHOP: can xem lai'}")
print(f"Da ghi {out}")
