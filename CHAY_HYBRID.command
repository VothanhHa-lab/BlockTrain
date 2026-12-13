#!/bin/bash
# Study 3 (dang ky truoc): bo giam sat lai. Buoc 1 chay thu nho (~1-2 phut); neu on thi Buoc 2 chay 5 seed 301-305 (~1-1,5 gio). Nhap dup de chay.
cd "$(dirname "$0")" || exit 1
[ -f "$HOME/miniconda3/bin/activate" ] && source "$HOME/miniconda3/bin/activate"
[ -f "$HOME/anaconda3/bin/activate" ] && source "$HOME/anaconda3/bin/activate"
export PYTHONUNBUFFERED=1 BT_DATASET=lifesnaps
echo "== Buoc 1: chay thu nho (khong dung cho bai bao)"
python3 hybrid_monitor.py smoke 2>&1 | tee log_hybrid_smoke.txt
if ! grep -q "smoke ok" log_hybrid_smoke.txt; then
  echo "== Chay thu KHONG thanh cong. Bao Claude doc file log_hybrid_smoke.txt. Dung lai."; read -p "Enter de dong"; exit 1
fi
echo "== Buoc 2: chay that 5 seed 301-305"
caffeinate -i python3 hybrid_monitor.py run 2>&1 | tee log_hybrid_monitor.txt
echo "== XONG. Bao Claude de doc ket qua (runs_lifesnaps/hybrid_monitor/hybrid_decisions.txt)."
read -p "Enter de dong"
