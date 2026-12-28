"""YOLO 추론 코어: 두 모델 x 두 conf 를 돌려 outputs/yolo/<run_id>/ 에 저장한다."""
import json, platform, shutil, socket, sys, uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "yolo"
MODELS = {"det": "yolo26n.pt", "seg": "yolo26n-seg.pt"}
CONFS = [0.25, 0.50]
IMGSZ, DEVICE = 640, "cpu"

_cache = {}


def get_model(key):
    if key not in _cache:
        _cache[key] = YOLO(str(ROOT / "models" / MODELS[key]))
    return _cache[key]


def run(image_path: Path, original_name: str, host: str = "") -> dict:
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    rdir = OUT / run_id
    rdir.mkdir(parents=True)
    src = rdir / ("input" + image_path.suffix.lower())
    shutil.copy(image_path, src)
    img = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]

    results = []
    for mkey, mfile in MODELS.items():
        model = get_model(mkey)
        for conf in CONFS:
            tag = f"{mkey}_conf{conf:.2f}"
            r = model.predict(img, imgsz=IMGSZ, device=DEVICE, conf=conf, verbose=False)[0]
            cv2.imencode(".jpg", r.plot())[1].tofile(str(rdir / f"{tag}.jpg"))
            dets = []
            mdir = rdir / f"{tag}_masks"
            polys = r.masks.xy if r.masks is not None else None
            if polys is not None:
                mdir.mkdir()
            for i, b in enumerate(r.boxes):
                x1, y1, x2, y2 = [round(float(v), 2) for v in b.xyxy[0]]
                d = {"index": i, "class_id": int(b.cls), "class_name": r.names[int(b.cls)],
                     "score": round(float(b.conf), 4), "box_xyxy": [x1, y1, x2, y2]}
                if polys is not None and len(polys[i]) >= 3:
                    m = np.zeros((h, w), np.uint8)
                    cv2.fillPoly(m, [polys[i].astype(np.int32)], 255)
                    mp = mdir / f"{i:03d}_{d['class_name']}.png"
                    cv2.imencode(".png", m)[1].tofile(str(mp))
                    d["mask_file"] = f"{mdir.name}/{mp.name}"
                    d["mask_area_px"] = int((m > 0).sum())
                dets.append(d)
            (rdir / f"{tag}.json").write_text(json.dumps(
                {"model": mfile, "conf": conf, "imgsz": IMGSZ, "image_size_wh": [w, h],
                 "detections": dets}, ensure_ascii=False, indent=2), encoding="utf-8")
            results.append({"tag": tag, "model": mfile, "conf": conf, "count": len(dets),
                            "image": f"{run_id}/{tag}.jpg", "json": f"{run_id}/{tag}.json",
                            "detections": dets})

    manifest = {
        "run_id": run_id,
        "created": datetime.now().isoformat(timespec="seconds"),
        "input": {"original_name": original_name, "saved_as": f"{run_id}/{src.name}",
                  "size_wh": [w, h]},
        "models": {k: {"file": v, "path": f"models/{v}"} for k, v in MODELS.items()},
        "packages": {"ultralytics": ultralytics.__version__, "torch": torch.__version__,
                     "opencv": cv2.__version__, "numpy": np.__version__,
                     "python": sys.version.split()[0]},
        "execution": {"host": socket.gethostname(), "platform": platform.platform(),
                      "served_at": host, "cwd": str(ROOT), "output_dir": str(rdir)},
        "settings": {"imgsz": IMGSZ, "device": DEVICE, "confs": CONFS},
        "results": [{k: v for k, v in x.items() if k != "detections"} for x in results],
    }
    (rdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    # 최상위 manifest.json = 최신 실행 + 누적 목록
    top = OUT / "manifest.json"
    history = json.loads(top.read_text(encoding="utf-8")).get("history", []) if top.exists() else []
    history.append({"run_id": run_id, "input": original_name, "created": manifest["created"]})
    top.write_text(json.dumps({**manifest, "history": history}, ensure_ascii=False, indent=2), encoding="utf-8")
    # 실행 코드 사본
    code = OUT / "code"
    code.mkdir(exist_ok=True)
    for f in ("app.py", "yolo_core.py"):
        shutil.copy(ROOT / f, code / f)
    return {"manifest": manifest, "results": results, "w": w, "h": h}
