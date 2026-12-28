"""yolo26n.pt, yolo26n-seg.pt 를 models/ 에 내려받는다."""
import os
from pathlib import Path
from ultralytics import YOLO

d = Path(__file__).resolve().parent / "models"
d.mkdir(exist_ok=True)
os.chdir(d)  # ultralytics는 현재 폴더로 내려받는다
for n in ("yolo26n.pt", "yolo26n-seg.pt"):
    YOLO(n)
    print("ok", n)
