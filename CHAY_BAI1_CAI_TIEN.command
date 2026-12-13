#!/bin/bash
# Bài 1 – cải tiến: U-Attention huấn luyện đầu-cuối (gamma học) + cổng có dấu. Nhấp đúp để chạy.
# Giai đoạn 1 (mặc định): 5 seed mới, khoảng 5–6 giờ. Giai đoạn 2 (LOPO, khoảng 12–14 giờ) chạy riêng sau.
cd "$(dirname "$0")" || exit 1
mkdir -p input
[ -f input/BlockTrain_Option1_Wearable_TimeSeries_606641.csv ] || cp "../../BlockTrain_Option1_Wearable_TimeSeries_606641.csv" input/ || { echo "Không tìm thấy CSV"; read -p "Enter để đóng"; exit 1; }
[ -f "$HOME/miniconda3/bin/activate" ] && source "$HOME/miniconda3/bin/activate"
[ -f "$HOME/anaconda3/bin/activate" ] && source "$HOME/anaconda3/bin/activate"
python3 -c "import tensorflow, sklearn, scipy, pandas" 2>/dev/null || python3 -m pip install tensorflow scikit-learn scipy pandas
echo "== Chạy thử (khoảng 2 phút)"; python3 signed_gate.py smoke || { read -p "Chạy thử lỗi. Enter để đóng"; exit 1; }
echo "== 5 seed mới, có mô hình huấn luyện đầu-cuối (khoảng 5–6 giờ; dừng giữa chừng thì nhấp đúp lại, seed xong được bỏ qua)"
caffeinate -i python3 signed_gate.py run --mode seeds 2>&1 | tee -a log_signed_seeds.txt
python3 signed_gate.py aggregate --mode seeds | tee ket_qua_bai1_seeds.txt
echo "== XONG giai đoạn 1. Gửi lại ket_qua_bai1_seeds.txt"
echo "   Giai đoạn 2 (LOPO) chạy bằng lệnh: caffeinate -i python3 signed_gate.py run --mode lopo"
read -p "Enter để đóng"
