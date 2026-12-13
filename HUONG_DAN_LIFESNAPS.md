# Chạy BlockTrain trên bộ LifeSnaps (71 người)

## 1. Tải dữ liệu (thầy tự làm, khoảng 615 MB)
- Trang tải: https://zenodo.org/records/7229547 (LifeSnaps v4, mở công khai, giấy phép CC BY 4.0).
- Tải tệp `rais_anonymized.zip` và đặt vào `SCIE_Q2/LifeSnaps/`. Nếu để trong Downloads, script cũng tự tìm thấy.
- Không cần giải nén và không cần cài MongoDB.

## 2. Chạy
Nhấp đúp `code/CHAY_LIFESNAPS.command`. Script làm theo thứ tự sau:
1. Kiểm tra md5 của tệp zip với giá trị Zenodo công bố, để chắc tệp tải về đủ và không hỏng.
2. Cài gói `pymongo` nếu máy chưa có (chỉ để đọc tệp .bson).
3. Chuyển `fitbit.bson` thành `input/lifesnaps_blocktrain_1min.csv`, gồm 4 kênh theo phút: nhịp tim, số bước, calo, quãng đường.
4. Chạy thử khoảng 2–3 phút, sau đó chạy 5 seed với **đúng cấu hình đã khóa từ bộ Garmin** (khoảng 5–6 giờ).

Kết quả nằm trong `code/runs_lifesnaps/` và `ket_qua_lifesnaps_seeds.txt`. Kết quả của bộ Garmin vẫn ở `code/runs/`, hai bộ không ghi đè lên nhau.

## 3. Những gì đã sửa trong code
- **`pipeline.py`**
  - Thêm biến môi trường `BT_DATASET` (`garmin` là mặc định, hoặc `lifesnaps`).
  - Chia người tham gia theo tỷ lệ 70/15/15 khi số người khác 13. Với 13 người, cách chia giữ **nguyên như cũ** (9/2/2, seed 2026).
  - Thư mục kết quả tách theo bộ dữ liệu.
- **`signed_gate.py`, `lopo.py`, `pipeline_b.py`:** chỉ đổi đường dẫn thư mục kết quả.
- **`lifesnaps_to_blocktrain.py` (mới):** đọc tệp `.bson` theo cấu trúc mà nhóm tác giả LifeSnaps dùng trong notebook công khai (github.com/Datalab-AUTH/LifeSnaps-EDA).
- Bản cũ của các tệp trên được lưu trong `code/_ban_cu_truoc_LifeSnaps/`.

## 4. Các lựa chọn cần ghi vào bài (phần Methods)
- **Phút "đang đeo":** là phút có nhịp tim. Ở phút không đeo, số bước, calo và quãng đường được đặt là thiếu, vì Fitbit vẫn ghi 0 bước và calo nền khi không đeo đồng hồ. Có thể tắt bằng `--no_wear_mask`.
- **Loại giá trị lỗi:** nhịp tim ngoài khoảng 25–250 bpm bị loại. Số mẫu bị loại được ghi trong `*_info.json`.
- **Gộp dữ liệu:** pipeline gộp các giá trị 1 phút về lưới 3 phút bằng trung vị, giống bộ Garmin.
- **Không chỉnh tham số trên LifeSnaps:** toàn bộ siêu tham số và giá trị γ lấy từ bộ Garmin. Nhờ vậy, LifeSnaps đóng vai trò kiểm chứng độc lập, không phải tập để tinh chỉnh.

## 5. Đã kiểm tra những gì
- Code đã chạy trọn đường ống (chuyển dữ liệu, chia người, huấn luyện, chấm điểm) trên một tệp **SYNTHETIC** cùng cấu trúc. Tệp này chỉ để kiểm tra code, không phải dữ liệu thật.
- **Chưa** chạy trên dữ liệu LifeSnaps thật. Lần chạy thật đầu tiên sẽ in số lượng từng loại bản ghi. Nếu loại `heart_rate` hoặc `steps` bằng 0, cấu trúc tệp khác với notebook: thầy gửi lại `log_lifesnaps_convert.txt` để em sửa.
- Cách chia 70/15/15 khi số người khác 13 chưa được thử trên dữ liệu Garmin. Với 13 người, nhánh code này không được dùng.
