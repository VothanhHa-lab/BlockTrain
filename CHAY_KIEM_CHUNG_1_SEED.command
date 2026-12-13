#!/bin/bash
# Kiem chung doc lap: chay lai seed 201 (LifeSnaps) va so voi ket qua goc. Khoang 10-15 phut. Nhap dup de chay.
cd "$(dirname "$0")" || exit 1
[ -f "$HOME/miniconda3/bin/activate" ] && source "$HOME/miniconda3/bin/activate"
[ -f "$HOME/anaconda3/bin/activate" ] && source "$HOME/anaconda3/bin/activate"
export PYTHONUNBUFFERED=1
BT_DATASET=lifesnaps caffeinate -i python3 kiem_chung_1_seed.py --seed 201 2>&1 | tee log_kiem_chung_seed201.txt
echo "== XONG. Ghi ket qua vao AI_USE_LOG.md (muc 2, dong dau tien)."
read -p "Enter de dong"
