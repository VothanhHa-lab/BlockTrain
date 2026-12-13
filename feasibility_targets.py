"""Hướng B – kiểm tra khả thi: đếm số cửa sổ có nhãn thật cho các mục tiêu dự báo.

Chỉ cần numpy + pandas (không cần tensorflow). Đọc file CSV gốc, dựng lưới 3 phút đúng như pipeline.py
(stress -1/-2 -> thiếu, bỏ trùng, trung vị theo ô 3 phút), rồi với mỗi người tham gia đếm:

  n_input          : số cửa sổ đầu vào hợp lệ (T = 60, >= 1 kênh có >= 10 bước quan sát) – như pipeline.py
  Với mỗi tầm dự báo H (số bước 3 phút sau cửa sổ):
  energy_H         : số cửa sổ có >= MIN_LAB giá trị energy_level quan sát trong H bước kế tiếp
                     (mục tiêu hồi quy: trung bình energy_level trong H bước đó)
  stress_H         : số cửa sổ có >= MIN_LAB giá trị stress_level quan sát trong H bước kế tiếp
  stress_hi_H      : tỉ lệ cửa sổ có trung bình stress > 50 (mục tiêu phân loại "stress cao", thang Garmin)
  energy_sd_H      : độ lệch chuẩn của nhãn energy (kiểm tra nhãn có biến thiên đủ không)
  energy_persist_H : MAE của dự báo "giữ nguyên" (giá trị energy quan sát cuối cùng trong cửa sổ) –
                     mức nền mà mô hình phải vượt

Cách chạy (trong thư mục code/, file CSV đặt ở input/ như pipeline.py):
  python feasibility_targets.py
  python feasibility_targets.py --csv "/đường/dẫn/BlockTrain_Option1_Wearable_TimeSeries_606641.csv"
Kết quả: in bảng ra màn hình và ghi feasibility_targets.csv cạnh script.
"""
import os, argparse
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(ROOT, "input", "BlockTrain_Option1_Wearable_TimeSeries_606641.csv")
CHANNELS = ["spo2", "stress_level", "energy_level", "epoch_to_breaths"]
T, MIN_OBS_VALID = 60, 10
HORIZONS = [20, 40, 60]          # 1 h, 2 h, 3 h
MIN_LAB = 3                      # số giá trị quan sát tối thiểu trong tầm dự báo để tạo nhãn


def load_grids(csv):
    d = pd.read_csv(csv, sep=";", usecols=range(6))
    d.columns = ["timestamp", "pid"] + CHANNELS
    d["timestamp"] = pd.to_datetime(d["timestamp"])
    d.loc[d["stress_level"] < 0, "stress_level"] = np.nan
    d = d.sort_values(["pid", "timestamp"], kind="mergesort").drop_duplicates(["pid", "timestamp"], keep="first")
    d["bin"] = d["timestamp"].dt.floor("3min")
    grids = {}
    for pid, g in d.groupby("pid", sort=True):
        agg = g.groupby("bin")[CHANNELS].median()
        agg = agg.reindex(pd.date_range(agg.index.min(), agg.index.max(), freq="3min"))
        grids[pid] = agg.to_numpy(dtype=np.float64)
    return grids


def window_counts(obs, L):
    """Số quan sát trong mỗi đoạn dài L bắt đầu tại s, cho mọi s (cumsum)."""
    cs = np.concatenate([[0], np.cumsum(obs)])
    return cs[L:] - cs[:-L]


def rolling_sum(x, L):
    cs = np.concatenate([[0.0], np.cumsum(np.nan_to_num(x))])
    return cs[L:] - cs[:-L]


def last_observed(v):
    """Giá trị quan sát gần nhất tại hoặc trước mỗi vị trí (NaN nếu chưa có)."""
    s = pd.Series(v).ffill().to_numpy()
    return s


def analyse(grid):
    n = grid.shape[0]
    row = dict(n_bins=n)
    if n < T + max(HORIZONS):
        row["n_input"] = 0
        return row
    obs = np.isfinite(grid)
    cnt_in = np.stack([window_counts(obs[:, j].astype(int), T) for j in range(4)], 1)   # [n-T+1,4]
    valid = (cnt_in >= MIN_OBS_VALID).any(1)
    row["n_input"] = int(valid.sum())
    e, st = grid[:, 2], grid[:, 1]
    e_last = last_observed(e)
    for H in HORIZONS:
        m = n - T - H + 1                      # cửa sổ s: đầu vào [s, s+T), tầm dự báo [s+T, s+T+H)
        if m <= 0:
            continue
        v = valid[:m]
        ce = window_counts(np.isfinite(e).astype(int), H)[T:T + m]
        se = rolling_sum(e, H)[T:T + m]
        cs_ = window_counts(np.isfinite(st).astype(int), H)[T:T + m]
        ss = rolling_sum(st, H)[T:T + m]
        ok_e = v & (ce >= MIN_LAB)
        ok_s = v & (cs_ >= MIN_LAB)
        ye = se[ok_e] / ce[ok_e]
        ys = ss[ok_s] / cs_[ok_s]
        pers = e_last[np.arange(m) + T - 1][ok_e]           # energy quan sát cuối cùng trong cửa sổ
        okp = np.isfinite(pers)
        row[f"energy_{H}"] = int(ok_e.sum())
        row[f"energy_sd_{H}"] = float(np.std(ye)) if len(ye) else np.nan
        row[f"energy_persist_mae_{H}"] = float(np.mean(np.abs(ye[okp] - pers[okp]))) if okp.any() else np.nan
        row[f"stress_{H}"] = int(ok_s.sum())
        row[f"stress_hi_rate_{H}"] = float(np.mean(ys > 50)) if len(ys) else np.nan
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV)
    a = ap.parse_args()
    grids = load_grids(a.csv)
    rows = []
    for pid, g in grids.items():
        r = analyse(g)
        r = {"participant": pid[:8], **r}
        rows.append(r)
    df = pd.DataFrame(rows)
    tot = {"participant": "TOTAL"}
    for c in df.columns[1:]:
        if c.startswith(("n_", "energy_2", "energy_4", "energy_6", "stress_2", "stress_4", "stress_6")) and "sd" not in c and "mae" not in c and "rate" not in c:
            tot[c] = int(df[c].fillna(0).sum())
    df = pd.concat([df, pd.DataFrame([tot])], ignore_index=True)
    out = os.path.join(ROOT, "feasibility_targets.csv")
    df.to_csv(out, index=False)
    pd.set_option("display.width", 250, "display.max_columns", 50)
    print(df.round(3).to_string(index=False))
    print("\nGhi:", out)


if __name__ == "__main__":
    main()
