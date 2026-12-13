#!/usr/bin/env python3
"""Kiem chung doc lap thi nghiem dang ky truoc (BlockTrain, LifeSnaps, seed 201).

Chay lai seed 201 vao thu muc rieng (khong ghi de ket qua goc), roi so AUROC voi log.json goc.
Chay duoc theo 3 cach:
  - Bam nut Run trong VS Code / Spyder
  - Dan ca file vao mot o Jupyter (nho Restart Kernel truoc)
  - Terminal:  python3 kiem_chung_seed201.py
Thoi gian: khoang 10-12 phut (lan chay goc 575 s).
"""
import os, sys, json

# ---- 1. Thu muc code (chua pipeline.py, unseen_faults.py, PREREG_unseen_faults.md) ----
CODE = os.path.dirname(os.path.abspath(globals().get("__file__", os.getcwd())))   # thu muc chua file nay
if not os.path.isfile(os.path.join(CODE, "pipeline.py")):
    # neu thu muc bi doi ten: dung thu muc chua chinh file nay
    here = os.path.dirname(os.path.abspath(globals().get("__file__", os.getcwd())))
    if os.path.isfile(os.path.join(here, "pipeline.py")):
        CODE = here
    else:
        raise SystemExit("Khong tim thay pipeline.py. Hay sua bien CODE o dau file "
                         "thanh duong dan thu muc code.")
os.chdir(CODE)
sys.path.insert(0, CODE)

# ---- 2. Chon du lieu LifeSnaps: PHAI dat truoc khi import pipeline ----
os.environ["BT_DATASET"] = "lifesnaps"
for m in ("pipeline", "unseen_faults"):          # tranh dung ban da import nham trong Jupyter
    sys.modules.pop(m, None)

import argparse
import pandas as pd
import pipeline as P
import unseen_faults as U

SEED, TOL = 201, 0.005
print("Thu muc code:", CODE)
print("Du lieu:", P.DATASET, "| ket qua goc:", P.RUNS_DIR, flush=True)
if P.DATASET != "lifesnaps":
    raise SystemExit("Dang chon nham du lieu. Hay Restart Kernel roi chay lai.")

# ---- 3. Kiem tra file dang ky truoc va ket qua goc ----
U.check_prereg()
orig = os.path.join(P.RUNS_DIR, "unseen_faults", f"seed{SEED}", "log.json")
if not os.path.exists(orig):
    raise SystemExit(f"Khong thay ket qua goc: {orig}")

# ---- 4. Chay lai seed vao thu muc rieng, cung tham so voi lan chay goc ----
U.OUT = os.path.join(P.RUNS_DIR, f"kiem_chung_seed{SEED}")
args = argparse.Namespace(n_train=P.N_TRAIN_DEFAULT, n_val=P.N_VAL_DEFAULT, n_test=P.N_TEST_DEFAULT,
                          batch=32, epochs=100, patience=10, redo=True)
data = P.load_data()
U.run_seed(SEED, args, data)

# ---- 5. So sanh voi ket qua goc ----
new = json.load(open(os.path.join(U.OUT, f"seed{SEED}", "log.json")))["auroc"]
old = json.load(open(orig))["auroc"]
df = pd.DataFrame([dict(test=t, detector=k, goc=old[t][k], chay_lai=new[t][k],
                        chenh=new[t][k] - old[t][k]) for t in old for k in old[t]])
out = os.path.join(CODE, f"kiem_chung_seed{SEED}_{P.DATASET}.csv")
df.to_csv(out, index=False)
with pd.option_context("display.width", 160, "display.float_format", "{:.4f}".format):
    print(df.to_string(index=False))
mx = df.chenh.abs().max()
print(f"\nChenh lech AUROC lon nhat: {mx:.4f} -> "
      f"{'KHOP (trong nguong %.3f)' % TOL if mx <= TOL else 'KHONG KHOP: can xem lai'}")
print("Da ghi", out)
