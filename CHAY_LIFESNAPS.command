#!/bin/bash
# BlockTrain trên bộ LifeSnaps (71 người, Fitbit Sense). Nhấp đúp để chạy.
# Bước 1: chuyển rais_anonymized.zip -> input/lifesnaps_blocktrain_1min.csv (khoảng 5–15 phút).
# Bước 2: chạy 5 seed với cấu hình đã khóa từ bộ Garmin (khoảng 5–6 giờ). Kết quả ở runs_lifesnaps/.
cd "$(dirname "$0")" || exit 1
mkdir -p input
ZIP=""
for c in "../../LifeSnaps/rais_anonymized.zip" "../../rais_anonymized.zip" "$HOME/Downloads/rais_anonymized.zip" "$HOME/Desktop/rais_anonymized.zip"; do
  [ -f "$c" ] && { ZIP="$c"; break; }
done
if [ -z "$ZIP" ]; then
  echo "Không thấy rais_anonymized.zip. Hãy tải từ https://zenodo.org/records/7229547"
  echo "và đặt vào thư mục SCIE_Q2/LifeSnaps/ (hoặc Downloads)."; read -p "Enter để đóng"; exit 1
fi
echo "== Dùng: $ZIP"
echo "== Kiểm tra md5 (Zenodo công bố 726afe263ab4b900a721eac19b2ca13a)"
M=$(md5 -q "$ZIP"); echo "   md5 = $M"
[ "$M" = "726afe263ab4b900a721eac19b2ca13a" ] || { echo "md5 KHÔNG khớp: tệp tải chưa đủ hoặc bị hỏng. Tải lại."; read -p "Enter để đóng"; exit 1; }
[ -f "$HOME/miniconda3/bin/activate" ] && source "$HOME/miniconda3/bin/activate"
[ -f "$HOME/anaconda3/bin/activate" ] && source "$HOME/anaconda3/bin/activate"
python3 -c "import tensorflow, sklearn, scipy, pandas" 2>/dev/null || python3 -m pip install tensorflow scikit-learn scipy pandas
python3 -c "import bson" 2>/dev/null || python3 -m pip install pymongo
if [ ! -f input/lifesnaps_blocktrain_1min.csv ]; then
  echo "== Bước 1: chuyển dữ liệu"
  python3 lifesnaps_to_blocktrain.py --src "$ZIP" 2>&1 | tee log_lifesnaps_convert.txt || { read -p "Lỗi chuyển dữ liệu. Enter để đóng"; exit 1; }
fi
export BT_DATASET=lifesnaps
echo "== Chạy thử (khoảng 2–3 phút)"; python3 signed_gate.py smoke || { read -p "Chạy thử lỗi. Enter để đóng"; exit 1; }
echo "== Bước 2: 5 seed (khoảng 5–6 giờ; dừng giữa chừng thì nhấp đúp lại, seed xong được bỏ qua)"
caffeinate -i python3 signed_gate.py run --mode seeds 2>&1 | tee -a log_lifesnaps_seeds.txt
python3 signed_gate.py aggregate --mode seeds | tee ket_qua_lifesnaps_seeds.txt
echo "== XONG. Gửi lại: ket_qua_lifesnaps_seeds.txt, input/lifesnaps_blocktrain_1min_info.json"
echo "   (KHÔNG gửi tệp *_participants.csv: có giới tính/tuổi, chỉ để thầy điền mục SAGER)"
read -p "Enter để đóng"
