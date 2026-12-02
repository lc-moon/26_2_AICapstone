# 기상값 받아 두기 — 기상청 AWS 1분 자료에서 추정기가 쓰는 관측소의 습도·60분 강수량을 받아 파일에 쌓는다(2026-12-02).
# 추정기(estimate.py)는 사진마다 기상청에 묻지 않고 이 파일만 읽는다. 기상청 API가 30초씩 끌다가 빈 응답을 주는 날
# (12/1~12/2, 12/2 오전 3시간 반) 추정기가 그 자리에서 기다리느라 실행 한 번에 10분을 쓰고 사진을 못 하던 것을 떼어 내려고 만들었다.
# 받는 값은 그대로 '사진 찍은 그 분'의 1분 관측값이다. 다른 시각 값으로 메우지 않는다(현황 §2).
#
#   python Estimator/fetch_weather.py      최근 2시간 중 아직 다 못 받은 분을 받는다 (systemd 타이머가 1분마다 부른다)
#
# 입력: Estimator/stations.json(카메라 → 관측소), .env의 KMA_HUB_KEY
# 결과: data/weather_min/YYYYMMDD.csv  (stn, minute, hm, rn60, fetched_at). 같은 (stn, minute)이 여러 줄이면 마지막 줄이 맞다
#
# stn=0으로 부르면 전국 관측소가 한 번에 온다(12/2 확인: 5분 483KB, 2.1초, 737곳). 쉼표로 여러 곳을 적으면 첫 곳만 온다.
# 그래서 관측소마다 묻지 않고 한 번에 받아 우리 관측소만 남긴다. 응답은 한 줄씩 읽어 버리므로 메모리에는 우리 몫만 남는다.
# 1분값은 1~2분 뒤에 올라오고(10/13), 아직 안 올라온 분까지 범위에 넣으면 30초 끌다 빈 응답이 오기 쉬워 2분 전까지만 묻는다.
# 막 올라온 분은 관측소 몇 곳이 늦을 수 있어, 10분 동안은 빠진 곳이 있으면 다시 받는다. 그 뒤로는 받은 대로 둔다.
import csv
import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/weather_min"
AWS_MIN = "https://apihub.kma.go.kr/api/typ01/cgi-bin/url/nph-aws2_min"
LOOKBACK_MIN = 120    # 이만큼 지난 분까지 채운다 (추정기가 사진을 다루는 범위와 같다)
LAG_MIN = 2           # 이만큼 지난 분까지만 묻는다
RECHECK_MIN = 10      # 이만큼 지나기 전에는 빠진 관측소가 있으면 다시 받는다
CHUNK_MIN = 30        # 한 번 요청에 담는 분 수 (밀린 분을 한 번에 받을 때 응답이 너무 커지지 않게)
TIMEOUT_SEC = 15      # 정상 응답은 1~2초, 빈 응답은 30초 뒤에 온다 → 15초에서 끊고 다음 실행에 다시
BUDGET_SEC = 50       # 한 번 실행에 쓰는 시간. 1분 타이머라 다음 실행 전에 끝낸다
KEEP_DAYS = 3         # 이보다 오래된 날짜 파일은 지운다
FIELDS = ["stn", "minute", "hm", "rn60", "fetched_at"]


def env_key():
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith("KMA_HUB_KEY="):
            return line.split("=", 1)[1].strip().strip('"\'')
    raise SystemExit(".env에 KMA_HUB_KEY가 없습니다")


def our_stations():
    return sorted(set(json.loads((ROOT / "Estimator/stations.json").read_text(encoding="utf-8")).values()))


def load(days):
    """{(stn, 'YYYYMMDDHHMM'): (hm, rn60)} — 빈 칸은 None. 날짜 파일 여러 개를 이어 읽고 나중 줄이 앞 줄을 덮는다"""
    got = {}
    for d in days:
        p = OUT / f"{d:%Y%m%d}.csv"
        if not p.exists():
            continue
        with open(p, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                got[(r["stn"], r["minute"])] = (float(r["hm"]) if r["hm"] else None, float(r["rn60"]) if r["rn60"] else None)
    return got


def missing_ranges(got, stations, now):
    """다시 받아야 할 분을 이어진 구간으로 묶어 최신 구간부터. 구간은 CHUNK_MIN분을 넘지 않는다"""
    last = (now - timedelta(minutes=LAG_MIN)).replace(second=0, microsecond=0)
    need = []
    for i in range(LOOKBACK_MIN - LAG_MIN + 1):
        m = last - timedelta(minutes=i)
        key = m.strftime("%Y%m%d%H%M")
        rows = [got.get((s, key)) for s in stations]
        if any(r is None for r in rows):                         # 한 번도 못 받은 관측소가 있다
            need.append(m)
        elif now - m < timedelta(minutes=RECHECK_MIN) and any(r[0] is None for r in rows):
            need.append(m)                                     # 막 올라온 분인데 습도가 빈 곳이 있다 → 조금 더 기다려 본다
    ranges = []
    for m in need:                                             # need는 최신부터
        if ranges and ranges[-1][0] - m == timedelta(minutes=1) and ranges[-1][1] - m < timedelta(minutes=CHUNK_MIN):
            ranges[-1][0] = m
        else:
            ranges.append([m, m])
    return ranges


def fetch(key, tm1, tm2, stations):
    """[tm1, tm2] 전국 1분값 → 우리 관측소만 {(stn, minute): (hm, rn60)}. 그 분이 응답에 아예 없으면 넣지 않는다.
    실패(연결·시간 초과·자료 줄 없음)는 None"""
    url = AWS_MIN + f"?tm1={tm1:%Y%m%d%H%M}&tm2={tm2:%Y%m%d%H%M}&stn=0&disp=0&help=0&authKey={key}"
    want, out, minutes = set(stations), {}, set()
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT_SEC) as res:
            for raw in res:                                    # 한 줄씩 읽고 버린다
                f = raw.decode("euc-kr", "replace").split()
                if len(f) < 15 or not f[0][:1].isdigit():
                    continue
                minutes.add(f[0])
                if f[1] in want:
                    hm, rn60 = float(f[14]), float(f[11])
                    out[(f[1], f[0])] = (hm if hm > -50 else None, rn60 if rn60 > -50 else None)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None
    if not minutes:
        return None
    for m in minutes:                                          # 그 분은 올라왔는데 우리 관측소 줄이 없으면 빈 값으로 남긴다
        for s in stations:
            out.setdefault((s, m), (None, None))
    return out


def save(rows, now):
    by_day = {}
    for (s, m), (hm, rn60) in rows.items():
        by_day.setdefault(m[:8], []).append({"stn": s, "minute": m, "hm": "" if hm is None else hm,
                                             "rn60": "" if rn60 is None else rn60, "fetched_at": f"{now:%Y-%m-%d %H:%M:%S}"})
    for day, rs in by_day.items():
        p = OUT / f"{day}.csv"
        new = not p.exists()
        with open(p, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerows(sorted(rs, key=lambda r: (r["minute"], r["stn"])))


def prune(now):
    for p in OUT.glob("*.csv"):
        try:
            if datetime.strptime(p.stem, "%Y%m%d") < now - timedelta(days=KEEP_DAYS):
                p.unlink()
        except ValueError:
            pass


def main():
    t0, now = time.time(), datetime.now()
    OUT.mkdir(parents=True, exist_ok=True)
    stations, key = our_stations(), env_key()
    got = load([now - timedelta(days=1), now])
    ranges = missing_ranges(got, stations, now)
    done, failed = 0, 0
    for tm1, tm2 in ranges:
        if time.time() - t0 > BUDGET_SEC - TIMEOUT_SEC:
            break
        rows = fetch(key, tm1, tm2, stations)
        if rows is None:
            failed += 1
            continue
        fresh = {k: v for k, v in rows.items() if got.get(k) != v}  # 이미 같은 값으로 있는 줄은 다시 쓰지 않는다
        save(fresh, now)
        got.update(rows)
        done += len({m for _, m in rows})
    if now.minute == 0:
        prune(now)
    left = len(missing_ranges(got, stations, now))
    if failed or done > 3 or left > 1:                         # 평소(새 분 1~2개)는 조용히. 밀렸거나 실패했을 때만 남긴다
        print(f"{now:%H:%M} 기상 1분값: {done}분 받음, 실패 {failed}번, 남은 구간 {left}개, {time.time() - t0:.1f}초")


if __name__ == "__main__":
    main()
