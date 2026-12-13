#!/bin/bash
# Study 4 (dang ky truoc): kiem dinh cheo 6 fold theo nguoi tren 71 nguoi, them ENS, AE va HYBRID_nz.
# TRUOC KHI CHAY: duyet PREREG_study4_cv.md, sua dong Status thanh APPROVED, chay "python3 study4_cv.py freeze" va commit.
# Buoc 1 chay thu nho (~2-3 phut). Buoc 2 chay that 6 fold (uoc tinh 5-6 gio tren CPU). Nhap dup de chay.
cd "$(dirname "$0")" || exit 1
[ -f "$HOME/miniconda3/bin/activate" ] && source "$HOME/miniconda3/bin/activate"
[ -f "$HOME/anaconda3/bin/activate" ] && source "$HOME/anaconda3/bin/activate"
export PYTHONUNBUFFERED=1 BT_DATASET=lifesnaps
if [ ! -f PREREG_study4_cv.sha256 ]; then
  echo "== Chua dong bang PREREG_study4_cv.md (chua co PREREG_study4_cv.sha256). Dung lai."; read -p "Enter de dong"; exit 1
fi
echo "== Buoc 1: chay thu nho (khong dung cho bai bao)"
python3 study4_cv.py smoke 2>&1 | tee log_study4_smoke.txt
if ! grep -q "smoke ok" log_study4_smoke.txt; then
  echo "== Chay thu KHONG thanh cong. Bao Claude doc file log_study4_smoke.txt. Dung lai."; read -p "Enter de dong"; exit 1
fi
echo "== Buoc 2: chay that 6 fold (chay tiep duoc neu bi ngat)"
caffeinate -i python3 study4_cv.py run 2>&1 | tee -a log_study4.txt
echo "== XONG. Gui Claude cac tep runs_lifesnaps/study4_cv/study4_decisions.txt, study4_per_fold.csv, study4_thresholds.csv va cac fold*/log.json."
read -p "Enter de dong"
