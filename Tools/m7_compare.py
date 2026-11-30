# M7 실측 대조: 서버 추정기가 실제로 낸 값(live)과 측정소 실측을 날짜별·모델별로 맞추고,
# 오차가 큰 날이 어떤 날이었는지(그날 실측·습도)를 같이 낸다(2026-11-10).
# 기간은 비 거르기를 고친 10/19부터(그 전에는 빗속 사진이 추정돼 모델과 상관없는 오차가 섞였다).
# 실측은 학습 정답과 같은 규칙 — 카메라마다 정한 측정소(data/labels/stations.csv)의, 사진이 속한 1시간 값
# (11:21 사진은 끝 시각 12:00 값). 그 시각 값이 없으면 메우지 않고 뺀다.
# 실측 출처: data/labels/labels.csv(11/2까지, 에어코리아 API) → 없으면 서버 DB observations(10/27부터, 실시간 수집).
#   서버에서 받기: estimates.csv → data/estimates/estimates_vm_1110.csv, observations → data/labels/raw/observations_db_1110.csv
#   python Tools/m7_compare.py                 표 출력 + 서비스 저장소 web/about/data.json에 compare 넣기
#   python Tools/m7_compare.py --no-write      표만
import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data"
SINCE = "2026-10-19"
MODELS = [  # (이름, 화면 이름, 서비스 시작 시각) — docs/운영.md "설치·모델 교체"
    ("incheon_log_top60", "인천 ver", "2026-10-15 11:25"),
    ("incheon_log_top60_h-phys_1019_lr3e-05", "최종 모델 (28일 + 습도)", "2026-11-07 19:59"),
]
HUMID, DUSTY = 85, 25          # 습한 사진(습도 %), 탁한 시간(실측 ㎍/㎥) — 원리 페이지 한계 절과 같은 기준
WORST = 4                      # 오차가 컸던 날 몇 개를 보여 줄지


def station_values():
    lab = pd.read_csv(D / "labels/labels.csv", encoding="utf-8-sig", usecols=["pm_station", "pm_time", "pm25"]).dropna()
    lab = lab.drop_duplicates(["pm_station", "pm_time"]).set_index(["pm_station", "pm_time"]).pm25
    db = pd.read_csv(D / "labels/raw/observations_db_1110.csv").dropna(subset=["pm25"])
    db = db.drop_duplicates(["station_name", "data_time"]).set_index(["station_name", "data_time"]).pm25
    both = lab.index.intersection(db.index)
    diff = (lab[both] - db[both]).abs()
    print(f"겹치는 시간값 {len(both)}개: 같은 값 {(diff < 0.5).mean():.1%}, 평균 차이 {diff.mean():.2f}")
    return lab, db


def load():
    e = pd.read_csv(D / "estimates/estimates_vm_1110.csv", encoding="utf-8-sig")
    e = e[(e["mode"] == "live") & (e.status == "정상") & e.pm25_est.notna()]
    e = e.sort_values("estimated_at").drop_duplicates("image", keep="last")
    st = pd.read_csv(D / "labels/stations.csv", encoding="utf-8-sig", dtype={"camera_id": str}).set_index("camera_id").pm_station
    e["camera_id"] = e.camera_id.astype(str)
    t = pd.to_datetime(e.captured_at)
    e["day"] = t.dt.strftime("%Y-%m-%d")
    e = e[e.day >= SINCE].copy()
    t = pd.to_datetime(e.captured_at)
    e["end"] = (t.dt.floor("h") + pd.Timedelta(hours=1)).dt.strftime("%Y-%m-%d %H:%M")
    lab, db = station_values()
    keys = list(zip(e.camera_id.map(st), e.end))
    e["obs"] = [lab.get(k, db.get(k)) for k in keys]
    print(f"{SINCE}부터 live 정상 추정 {len(e)}장 중 실측 있음 {e.obs.notna().sum()}장")
    e = e[e.obs.notna()].copy()
    starts = [pd.Timestamp(m[2]) for m in MODELS] + [pd.Timestamp("2100-01-01")]
    e["model"] = pd.cut(pd.to_datetime(e.captured_at), starts, right=False, labels=[m[0] for m in MODELS]).astype(str)
    e["err"] = e.pm25_est - e.obs
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--json", default="C:/26_2_AICapstone_service/web/about/data.json")
    args = ap.parse_args()
    e = load()
    mae = lambda x: x.abs().mean()  # noqa: E731
    days = e.groupby("day").agg(n=("err", "size"), mae=("err", mae), bias=("err", "mean"), est=("pm25_est", "mean"), obs=("obs", "mean"),
                               obs_max=("obs", "max"), hum=("humidity", "mean"), humid=("humidity", lambda x: (x >= HUMID).mean()),
                               model=("model", lambda x: x.mode()[0])).reset_index()
    print(days.round(2).to_string(index=False))
    per = e.groupby("model", sort=False).agg(n=("err", "size"), days=("day", "nunique"), mae=("err", mae), bias=("err", "mean"), first=("day", "min"), last=("day", "max"))
    print(per.round(2))
    print("날짜별 오차와의 상관: 습도", round(days.mae.corr(days.hum), 2), "· 실측", round(days.mae.corr(days.obs), 2))

    def case(g, mask):
        g = g[mask(g)]
        return {"n": int(len(g)), "bias": round(float(g.err.mean()), 1) if len(g) else None}
    cases = {m: {"humid": case(g, lambda x: x.humidity >= HUMID), "dusty": case(g, lambda x: x.obs >= DUSTY),
                 "rest": case(g, lambda x: (x.humidity < HUMID) & (x.obs < DUSTY))} for m, g in e.groupby("model", sort=False)}
    print(cases)
    if args.no_write:
        return
    r = lambda v, k=2: round(float(v), k)  # noqa: E731
    worst = days.nlargest(WORST, "mae").sort_values("day")
    compare = {
        "range": {"from": e.day.min(), "to": e.day.max(), "photos": int(len(e)), "last": e.captured_at.max()[:16]},
        "rule": "카메라마다 정한 가장 가까운 측정소의, 사진이 속한 1시간 평균. 그 시각 값이 없으면 뺐다",
        "thresholds": {"humid": HUMID, "dusty": DUSTY},
        "models": [{"model": m, "name": n, "n": int(per.loc[m, "n"]), "days": int(per.loc[m, "days"]), "mae": r(per.loc[m, "mae"]), "bias": r(per.loc[m, "bias"]),
                    "first": per.loc[m, "first"], "last": per.loc[m, "last"]} for m, n, _ in MODELS if m in per.index],
        "days": [{"day": x.day, "n": int(x.n), "mae": r(x.mae), "bias": r(x.bias), "est": r(x.est, 1), "obs": r(x.obs, 1), "obs_max": r(x.obs_max, 0),
                  "hum": r(x.hum, 0), "humid": r(x.humid), "model": x.model} for x in days.itertuples()],
        "worst": list(worst.day),
    }
    p = Path(args.json)
    data = json.loads(p.read_text(encoding="utf-8"))
    data["compare"] = compare
    p.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장:", p)


if __name__ == "__main__":
    main()
