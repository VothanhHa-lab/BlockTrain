#!/usr/bin/env python3
"""Chuyen du lieu LifeSnaps (Fitbit Sense, n = 71) sang dinh dang dau vao cua BlockTrain.

Nguon du lieu: LifeSnaps v4, Zenodo DOI 10.5281/zenodo.7229547, giay phep CC BY 4.0
(Yfantidou et al. 2022, Scientific Data 9:663, doi:10.1038/s41597-022-01764-x).
Tep tai ve: rais_anonymized.zip (ban dump MongoDB, trong do co fitbit.bson).

Lam gi:
  * Doc tuan tu fitbit.bson (khong can cai MongoDB; chi can goi pymongo de co module bson).
  * Lay 4 kenh theo phut: heart_rate (trung binh bpm trong phut), steps, calories, distance (m).
    Kieu tai lieu va truong du lieu dung theo notebook tien xu ly cua nhom tac gia
    (github.com/Datalab-AUTH/LifeSnaps-EDA): type "heart_rate" -> data.dateTime, data.value.bpm;
    "steps" / "calories" / "distance" -> data.dateTime, data.value (distance tinh bang cm, doi ra m).
  * Mac dinh coi mot phut la "dang deo" khi phut do co nhip tim. steps/calories/distance o phut
    khong deo duoc dat NaN, vi Fitbit van ghi 0 buoc va calo nen (BMR) khi khong deo dong ho.
    Tat bang --no_wear_mask.
  * Ghi CSV ';' 6 cot: timestamp;pid;heart_rate;steps;calories;distance (chi cac phut co it nhat
    mot kenh), dung bo cuc ma pipeline.py doc. pipeline.py tu gop ve luoi 3 phut (trung vi).
  * Ghi them bang tung nguoi tham gia (so phut, so ngay, gioi tinh/tuoi/BMI neu co trong Profile)
    de dien thong tin SAGER va mo ta du lieu. Bang nay chua thong tin ca nhan: chi luu tren may.

Dung:
  python lifesnaps_to_blocktrain.py --src duong_dan/rais_anonymized.zip
  python lifesnaps_to_blocktrain.py --src duong_dan/fitbit.bson
  python lifesnaps_to_blocktrain.py --src ... --inspect      # chi dem cac type, khong ghi gi
Tham so: --out (mac dinh input/lifesnaps_blocktrain_1min.csv), --start/--end (khoang ngay duoc giu).
"""
import argparse, io, json, os, sys, time, zipfile
from collections import Counter
from datetime import date

import numpy as np

try:
    import bson  # di kem goi pymongo
    from bson.codec_options import CodecOptions
except ImportError:
    sys.exit("Thieu module bson. Cai bang:  pip install pymongo")

ROOT = os.path.dirname(os.path.abspath(__file__))
CH = ["heart_rate", "steps", "calories", "distance"]
TYPES = {"heart_rate": 0, "steps": 1, "calories": 2, "distance": 3}


def open_bson(src):
    """Tra ve (file-like, ten) cua fitbit.bson, ke ca khi nam trong tep zip."""
    if src.lower().endswith(".zip"):
        z = zipfile.ZipFile(src)
        names = [n for n in z.namelist() if n.lower().endswith("fitbit.bson")]
        if not names:
            sys.exit("Khong thay fitbit.bson trong zip. Cac tep .bson co trong zip: "
                     + ", ".join(n for n in z.namelist() if n.lower().endswith(".bson")))
        return io.BufferedReader(z.open(names[0]), buffer_size=1 << 22), names[0]
    return open(src, "rb", buffering=1 << 22), src


class MinuteParser:
    """Doi chuoi thoi gian sang so phut ke tu 00:00 ngay goc. Ho tro
    'YYYY-MM-DDTHH:MM[:SS...]', 'YYYY-MM-DD HH:MM[:SS]', 'MM/DD/YY HH:MM[:SS]'. Ngay duoc cache."""

    def __init__(self, origin):
        self.o = origin.toordinal()
        self.cache = {}

    def __call__(self, s):
        if not isinstance(s, str):
            if hasattr(s, "toordinal"):          # datetime tu bson
                return (s.toordinal() - self.o) * 1440 + s.hour * 60 + s.minute
            return None
        if len(s) >= 16 and s[4] == "-":
            dkey, hh, mm = s[:10], s[11:13], s[14:16]
        elif len(s) >= 14 and s[2] == "/":
            dkey, hh, mm = s[:8], s[9:11], s[12:14]
        else:
            return None
        d = self.cache.get(dkey)
        if d is None:
            try:
                if dkey[4] == "-":
                    dd = date(int(dkey[:4]), int(dkey[5:7]), int(dkey[8:10]))
                else:
                    dd = date(2000 + int(dkey[6:8]), int(dkey[:2]), int(dkey[3:5]))
                d = dd.toordinal() - self.o
            except ValueError:
                d = -10 ** 9
            self.cache[dkey] = d
        try:
            return d * 1440 + int(hh) * 60 + int(mm)
        except ValueError:
            return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="rais_anonymized.zip hoac fitbit.bson")
    ap.add_argument("--out", default=os.path.join(ROOT, "input", "lifesnaps_blocktrain_1min.csv"))
    ap.add_argument("--start", default="2021-04-01", help="ngay dau duoc giu (YYYY-MM-DD)")
    ap.add_argument("--end", default="2022-04-01", help="ngay sau cung (khong gom)")
    ap.add_argument("--no_wear_mask", action="store_true")
    ap.add_argument("--inspect", action="store_true", help="chi dem type va in vai mau, khong ghi")
    a = ap.parse_args()

    origin = date.fromisoformat(a.start)
    nmin = (date.fromisoformat(a.end) - origin).days * 1440
    parse = MinuteParser(origin)
    f, name = open_bson(a.src)
    print(f"Doc {name} ...", flush=True)

    type_count, examples = Counter(), {}
    users = {}                     # id -> dict(sum[4], cnt[4]) cap phat khi gap
    profiles = {}
    n_out_range = Counter()
    n_bad = Counter()
    t0 = time.time()
    it = bson.decode_file_iter(f, codec_options=CodecOptions(tz_aware=False))
    for i, doc in enumerate(it):
        ty = doc.get("type")
        type_count[ty] += 1
        if a.inspect:
            if ty not in examples:
                examples[ty] = {k: (str(v)[:160]) for k, v in doc.items() if k != "_id"}
            if i % 2_000_000 == 0 and i:
                print(f"  {i:,} tai lieu, {time.time()-t0:.0f} s", flush=True)
            continue
        uid = str(doc.get("id"))
        if ty == "Profile":
            dta = doc.get("data") or {}
            profiles[uid] = {k: dta.get(k) for k in ("gender", "age", "bmi")}
            continue
        c = TYPES.get(ty)
        if c is None:
            continue
        dta = doc.get("data") or {}
        m = parse(dta.get("dateTime"))
        if m is None:
            n_bad[ty] += 1
            continue
        if m < 0 or m >= nmin:
            n_out_range[ty] += 1
            continue
        v = dta.get("value")
        if c == 0:
            v = v.get("bpm") if isinstance(v, dict) else None
        try:
            v = float(v)
        except (TypeError, ValueError):
            n_bad[ty] += 1
            continue
        if not np.isfinite(v) or v < 0 or (c == 0 and (v < 25 or v > 250)):
            n_bad[ty] += 1                       # nhip tim ngoai 25-250 bpm coi la loi do
            continue
        u = users.get(uid)
        if u is None:
            u = users[uid] = dict(s=np.zeros((nmin, 4), np.float32), n=np.zeros((nmin, 4), np.uint16))
        u["s"][m, c] += v
        u["n"][m, c] += 1
        if i % 2_000_000 == 0 and i:
            print(f"  {i:,} tai lieu, {len(users)} nguoi, {time.time()-t0:.0f} s", flush=True)

    print(f"Xong doc: {sum(type_count.values()):,} tai lieu trong {time.time()-t0:.0f} s")
    if a.inspect:
        for ty, k in type_count.most_common():
            print(f"{k:>12,}  {ty}")
        print(json.dumps({k: examples[k] for k in ("heart_rate", "steps", "calories", "distance", "Profile")
                          if k in examples}, indent=1, default=str))
        return

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    rows_total, summ = 0, []
    with open(a.out, "w") as g:
        g.write("timestamp;pid;" + ";".join(CH) + "\n")
        for uid in sorted(users):
            u = users[uid]
            with np.errstate(invalid="ignore", divide="ignore"):
                x = np.where(u["n"] > 0, u["s"], np.nan).astype(np.float64)
                x[:, 0] = x[:, 0] / u["n"][:, 0]          # nhip tim: trung binh trong phut
            # steps/calories/distance: Fitbit ghi 1 gia tri/phut; neu trung lap thi da cong -> lay trung binh
            dup = u["n"][:, 1:] > 1
            x[:, 1:][dup] = (u["s"][:, 1:][dup] / u["n"][:, 1:][dup])
            x[:, 3] = x[:, 3] / 100.0                     # cm -> m (theo notebook LifeSnaps-EDA)
            worn = u["n"][:, 0] > 0
            if not a.no_wear_mask:
                x[~worn, 1:] = np.nan
            keep = np.isfinite(x).any(1)
            idx = np.nonzero(keep)[0]
            ts = (np.datetime64(a.start) + idx.astype("timedelta64[m]")).astype(str)
            for t, r in zip(ts, x[idx]):
                g.write(t.replace("T", " ") + ":00;" + uid + ";" +
                        ";".join("" if not np.isfinite(v) else f"{v:.4g}" for v in r) + "\n")
            rows_total += len(idx)
            days = len(np.unique(idx // 1440))
            p = profiles.get(uid, {})
            summ.append(dict(pid=uid, minutes_written=int(len(idx)), minutes_worn=int(worn.sum()),
                             days_with_data=int(days),
                             obs_frac=[round(float(np.isfinite(x[idx, j]).mean()), 3) if len(idx) else 0 for j in range(4)],
                             gender=p.get("gender"), age=p.get("age"), bmi=p.get("bmi")))
            print(f"  {uid[:8]}: {len(idx):>8,} phut, {days:>3} ngay", flush=True)
    sp = os.path.splitext(a.out)[0] + "_participants.csv"
    import csv
    with open(sp, "w", newline="") as g:
        w = csv.DictWriter(g, fieldnames=list(summ[0].keys()))
        w.writeheader(); w.writerows(summ)
    info = dict(source=name, n_documents=sum(type_count.values()), type_counts=dict(type_count.most_common(40)),
                n_participants=len(users), rows_written=rows_total, wear_mask=not a.no_wear_mask,
                window=[a.start, a.end], out_of_window=dict(n_out_range), unparsed_or_invalid=dict(n_bad),
                profiles_found=len(profiles))
    with open(os.path.splitext(a.out)[0] + "_info.json", "w") as g:
        json.dump(info, g, indent=1)
    print(json.dumps({k: info[k] for k in ("n_participants", "rows_written", "out_of_window",
                                           "unparsed_or_invalid", "profiles_found")}, indent=1))
    print(f"Da ghi {a.out}\n      {sp}")
    if sum(n_out_range.values()) > 0.05 * sum(info["type_counts"].get(t, 0) for t in TYPES):
        print("CANH BAO: hon 5% mau nam ngoai khoang --start/--end; hay mo rong khoang ngay.")


if __name__ == "__main__":
    main()
