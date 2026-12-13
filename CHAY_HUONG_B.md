# Chạy hướng B trên máy Mac

Thư mục `code/` này chứa: pipeline.py (bản 03/11, không sửa), pipeline_b.py (hướng B), lopo.py, feasibility_targets.py.

## 1. Chuẩn bị (một lần)
```
cd "$HOME/Desktop/0.VO THANH HA/0.0CONGVIEC/0 1 PAPER/0 1 Năm 2026- BÀI BÁO/3. Scopus Q4- Hồng Quân/0.SCIE-Q2/SCIE_Q2/Round3_SuaBai_09-12-2026/code"
mkdir -p input
cp "../../BlockTrain_Option1_Wearable_TimeSeries_606641.csv" input/
python3 -c "import tensorflow, sklearn, scipy, pandas; print('ok', tensorflow.__version__)"
```
Nếu dòng cuối báo thiếu tensorflow: `pip install tensorflow scikit-learn scipy` (hoặc dùng môi trường ml_env đã có tensorflow).

## 2. Chạy thử 1 phút
```
python3 pipeline_b.py smoke --task stress
```
Thấy dòng `smoke ok` là được.

## 3. Chạy thật (12 fold mỗi mục tiêu; dừng giữa chừng thì chạy lại đúng lệnh, fold xong được bỏ qua)
```
python3 pipeline_b.py run --task stress  2>&1 | tee log_stress.txt
python3 pipeline_b.py run --task energy  2>&1 | tee log_energy.txt
python3 pipeline_b.py aggregate --task stress
python3 pipeline_b.py aggregate --task energy
```
Ước tính 2–3 giờ mỗi mục tiêu trên CPU. Để máy không ngủ khi chạy: thêm `caffeinate -i` ở đầu lệnh, ví dụ `caffeinate -i python3 pipeline_b.py run --task stress`.

## 4. Sau khi có kết quả
Gửi lại hai thư mục `runs/b_stress/` và `runs/b_energy/` (hoặc chỉ các file *_summary.csv, *_paired.csv, *_per_fold.csv, *_degradation_per_fold.csv).
Nếu U-Attention hoặc cổng mềm có lợi thế, chạy thêm deep ensemble để so sánh công bằng:
```
python3 pipeline_b.py run --task stress --ensemble 3 --redo
```
(khoảng gấp 3 lần thời gian).
