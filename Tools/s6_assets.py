# 원리 페이지(S6) B안 재료: 글자 없는 사진, "모델이 본 곳" 열지도 층(투명), 그래프 숫자 JSON.
# 글자·표시선·그래프는 페이지(web/about.mjs)가 Pretendard와 사이트 색으로 그린다(2026-11-10).
# 사진 쌍은 Model/gradcam_pairs.py의 pick()(시험 기간 실측 최고 + 같은 시각 ±1시간 최저), 가림도 picture()와 같다.
# 그래프 숫자는 Tools/s6_charts.py와 같은 계산이다. GPU를 쓰므로 학습과 동시에 돌리지 않는다.
#   python Tools/s6_assets.py                      → 서비스 저장소 web/about/img/s6_*.webp, web/about/data.json
#   python Tools/s6_assets.py --out D:/somewhere   다른 곳에 쓰기
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Model"))
import cnn  # noqa: E402
from gradcam import cam_maps  # noqa: E402
from gradcam_pairs import SERVICE, pick, picture  # noqa: E402
from roi import box as roi_box  # noqa: E402

D = ROOT / "data"
NEIGHBOR = 3.24   # 이웃 측정소 실측을 그대로 답으로 낸 MAE — Tools/station_floor.py (s6_charts.py와 같은 값)


def photo_row(r, p):
    return {"captured_at": r.captured_at, "pm25": round(float(r.pm25), 1), "pred": round(float(p), 1), "humidity": round(float(r.humidity))}


def save_webp(rgb, path, q=86):
    Image.fromarray(rgb).save(path, "WEBP", quality=q, method=6)


def heat_layer(shape, heat, b):
    """사진과 같은 크기의 RGBA. 많이 본 곳일수록 진하고, 적게 본 곳은 투명"""
    h, w = shape[:2]
    x0, y0, x1, y1 = round(b[0] * w), round(b[1] * h), round(b[2] * w), round(b[3] * h)
    hm = cv2.resize(heat / max(heat.max(), 1e-8), (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    color = cv2.applyColorMap((hm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[:, :, ::-1]
    out = np.zeros((h, w, 4), np.uint8)
    out[y0:y1, x0:x1, :3] = color
    out[y0:y1, x0:x1, 3] = (np.clip(hm, 0, 1) ** 1.6 * 230).astype(np.uint8)
    return out


def charts():
    p = pd.read_csv(D / "model/cnn/pred_test.csv", encoding="utf-8-sig")
    p = p[p.sheet == "A"].merge(pd.read_csv(D / "labels/labels.csv", encoding="utf-8-sig", usecols=["image", "humidity"]), on="image")
    first, final = p[p.run == "incheon_log_top60"], p[p.run == SERVICE]
    days28 = p[p.run == "incheon_log_top60_1019_lr3e-05"]
    mae = lambda g: round(float((g.pred - g.pm25).abs().mean()), 2)  # noqa: E731
    error = [
        {"name": "늘 평균(13)만 부르기", "mae": round(float((final.pm25 - 13.2).abs().mean()), 2)},
        {"name": "처음 모델 (10/9까지 배움)", "mae": mae(first), "first": True},
        {"name": "4km 떨어진 이웃 측정소 실측", "mae": NEIGHBOR, "reference": True},
        {"name": "최종 모델 (28일 + 습도)", "mae": mae(final), "final": True},
    ]
    bins, labels = [0, 50, 70, 85, 95], ["50% 미만", "50~70%", "70~85%", "85~95%"]
    cut = lambda g: pd.cut(g.humidity, bins, right=False, labels=labels)  # noqa: E731
    bias = lambda g: [round(float(v), 2) for v in g.groupby(cut(g), observed=True).apply(lambda x: (x.pred - x.pm25).mean(), include_groups=False).reindex(labels)]  # noqa: E731
    n = final.groupby(cut(final), observed=True).size().reindex(labels)
    humidity = {"bins": [{"label": l, "n": int(k)} for l, k in zip(labels, n)],
                "series": [{"name": "처음 모델 (14일)", "values": bias(first)},
                           {"name": "28일로 다시 배움", "values": bias(days28)},
                           {"name": "28일 + 습도 (최종)", "values": bias(final), "final": True}]}
    return {"scored": {"from": "10/20", "to": "11/1", "days": 13, "photos": int(len(final))}, "error": error, "humidity": humidity}


def main():
    ap = argparse.ArgumentParser(description="원리 페이지 B안 재료")
    ap.add_argument("--out", default="C:/26_2_AICapstone_service/web/about")
    ap.add_argument("--roi", default="79", help="방법 절 사진(보는 곳) 카메라")
    ap.add_argument("--cam", default="103", help="결과 절 '모델이 본 곳' 카메라")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "img").mkdir(parents=True, exist_ok=True)

    torch.cuda.set_per_process_memory_fraction(0.8)
    info = json.loads((cnn.OUT / SERVICE / "info.json").read_text(encoding="utf-8"))
    model = cnn.make_model(pretrained=False)
    if info.get("hum"):
        model = cnn.HumNet(model, info["hum"]).to(cnn.DEV)
    model.load_state_dict(torch.load(cnn.OUT / SERVICE / "model.pt", map_location=cnn.DEV))
    model.eval()

    d = cnn.load()
    arr = cnn.inputs(d, info["input"])["all"]
    pairs = pick(d[d.part == "A"])
    cams = [args.roi, args.cam]
    rows = np.array([r.name for c in cams for r in pairs[c]])
    maps = cam_maps(getattr(model, "net", model), arr, rows)
    preds = cnn.predict(model, arr, rows, info["log_target"], cnn.hum_input(d, info.get("hum")))
    got = {r: (m, p) for r, m, p in zip(rows, maps, preds)}
    b = roi_box({}, None, info["input"])

    data = {"model": SERVICE, "view": {"top": round(float(b[3]), 2)}}
    for key, cam in (("roi", args.roi), ("gradcam", args.cam)):
        entry = {"camera": cam}
        for day, r in zip(("clear", "hazy"), pairs[cam]):
            m, p = got[r.name]
            im = picture(r, None, b)
            save_webp(im, out / "img" / f"s6_{cam}_{day}.webp")
            entry[day] = photo_row(r, p) | {"photo": f"about/img/s6_{cam}_{day}.webp", "size": [im.shape[1], im.shape[0]]}
            if key == "gradcam":
                Image.fromarray(heat_layer(im.shape, m, b)).save(out / "img" / f"s6_{cam}_{day}_heat.webp", "WEBP", quality=80, method=6)
                entry[day]["heat"] = f"about/img/s6_{cam}_{day}_heat.webp"
        data[key] = entry
        print(cam, {k: {kk: entry[k][kk] for kk in ("captured_at", "pm25", "pred", "humidity")} for k in ("clear", "hazy")}, flush=True)
    data |= charts()
    (out / "data.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print("error", [(e["name"], e["mae"]) for e in data["error"]])
    print("humidity", data["humidity"])
    print("저장:", out)


if __name__ == "__main__":
    sys.exit(main())
