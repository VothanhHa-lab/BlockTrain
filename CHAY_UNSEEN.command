#!/bin/bash
# Thi nghiem da dang ky truoc (PREREG_unseen_faults.md): phat hien loi cam bien chua gap.
# LifeSnaps (chinh, khoang 1,5-3 gio) roi Garmin (nhan rong, khoang 1 gio). Nhap dup de chay.
cd "$(dirname "$0")" || exit 1
[ -f "$HOME/miniconda3/bin/activate" ] && source "$HOME/miniconda3/bin/activate"
[ -f "$HOME/anaconda3/bin/activate" ] && source "$HOME/anaconda3/bin/activate"
export PYTHONUNBUFFERED=1
[ -f input/lifesnaps_blocktrain_1min.csv ] || { echo "Chua co input/lifesnaps_blocktrain_1min.csv: chay CHAY_LIFESNAPS.command truoc"; read -p "Enter"; exit 1; }
mkdir -p input
[ -f input/BlockTrain_Option1_Wearable_TimeSeries_606641.csv ] || cp "../../BlockTrain_Option1_Wearable_TimeSeries_606641.csv" input/ 2>/dev/null
echo "== LifeSnaps (5 seed)"
BT_DATASET=lifesnaps caffeinate -i python3 unseen_faults.py run 2>&1 | tee -a log_unseen_lifesnaps.txt
BT_DATASET=lifesnaps python3 unseen_faults.py aggregate | tee ket_qua_unseen_lifesnaps.txt
if [ -f input/BlockTrain_Option1_Wearable_TimeSeries_606641.csv ]; then
  echo "== Garmin (5 seed, nhan rong)"
  caffeinate -i python3 unseen_faults.py run 2>&1 | tee -a log_unseen_garmin.txt
  python3 unseen_faults.py aggregate | tee ket_qua_unseen_garmin.txt
fi
echo "== XONG. Ket qua: ket_qua_unseen_lifesnaps.txt, ket_qua_unseen_garmin.txt"
read -p "Enter de dong"
