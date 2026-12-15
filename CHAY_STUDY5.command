#!/bin/bash
cd "$(dirname "$0")"
export BT_DATASET=lifesnaps
caffeinate -i python3 study5_ens_hybrid.py run 2>&1 | tee -a log_study5.txt
echo "Xong. Nhan Enter de dong."; read
