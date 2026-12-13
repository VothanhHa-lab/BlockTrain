#!/bin/bash
# Nhấp đúp file này trong Finder để chạy hướng B (BlockTrain). Cửa sổ Terminal sẽ mở và chạy tự động.
cd "$(dirname "$0")" || exit 1
echo "== Thư mục: $(pwd)"
mkdir -p input
if [ ! -f input/BlockTrain_Option1_Wearable_TimeSeries_606641.csv ]; then
  cp "../../BlockTrain_Option1_Wearable_TimeSeries_606641.csv" input/ || { echo "Không tìm thấy file CSV dữ liệu"; read -p "Nhấn Enter để đóng"; exit 1; }
fi
# Dùng python của conda base nếu có
[ -f "$HOME/miniconda3/bin/activate" ] && source "$HOME/miniconda3/bin/activate"
[ -f "$HOME/anaconda3/bin/activate" ] && source "$HOME/anaconda3/bin/activate"
python3 -c "import tensorflow, sklearn, scipy, pandas" 2>/dev/null || { echo "== Cài thư viện thiếu..."; python3 -m pip install tensorflow scikit-learn scipy pandas; }
echo "== Chạy thử (1 phút)"
python3 pipeline_b.py smoke --task stress || { read -p "Chạy thử lỗi. Nhấn Enter để đóng"; exit 1; }
echo "== Chạy thật: stress rồi energy (khoảng 4–6 giờ, máy sẽ không ngủ)"
caffeinate -i python3 pipeline_b.py run --task stress 2>&1 | tee log_stress.txt
caffeinate -i python3 pipeline_b.py run --task energy 2>&1 | tee log_energy.txt
python3 pipeline_b.py aggregate --task stress | tee ket_qua_stress.txt
python3 pipeline_b.py aggregate --task energy | tee ket_qua_energy.txt
echo "== XONG. Gửi lại ket_qua_stress.txt, ket_qua_energy.txt và thư mục runs/."
read -p "Nhấn Enter để đóng"
