"""로컬 YOLO 웹 서비스.  실행: .venv\\Scripts\\python app.py  ->  http://127.0.0.1:5000"""
import tempfile
from pathlib import Path

from flask import Flask, render_template_string, request, send_from_directory
from werkzeug.utils import secure_filename

import yolo_core

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024
ALLOWED = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8"><title>로컬 YOLO</title>
<style>
body{font-family:system-ui,'Malgun Gothic',sans-serif;margin:24px;background:#f6f7f9;color:#222}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.card{background:#fff;border-radius:8px;padding:12px;box-shadow:0 1px 3px #0002}
img{max-width:100%;border-radius:4px}table{border-collapse:collapse;width:100%;font-size:12px}
td,th{border-bottom:1px solid #eee;padding:3px 6px;text-align:left}h3{margin:0 0 8px}
.masks img{height:70px;width:auto;margin:2px;background:#000}
.err{color:#b00}.meta{font-size:12px;color:#555}
</style>
<h1>로컬 YOLO (yolo26n / yolo26n-seg)</h1>
<form method=post enctype=multipart/form-data>
<input type=file name=image accept="image/*" required>
<button>실행 (imgsz=640, cpu, conf 0.25 vs 0.50)</button></form>
{% if err %}<p class=err>{{err}}</p>{% endif %}
{% if r %}
<p class=meta>입력: {{m.input.original_name}} ({{m.input.size_wh[0]}}×{{m.input.size_wh[1]}}) ·
ultralytics {{m.packages.ultralytics}} · torch {{m.packages.torch}} ·
저장: outputs/yolo/{{m.run_id}}/ · <a href="/files/{{m.run_id}}/manifest.json">manifest.json</a></p>
<div class=grid>
{% for x in r %}<div class=card>
<h3>{{x.model}} · conf={{'%.2f'|format(x.conf)}} · {{x.count}}개</h3>
<img src="/files/{{x.image}}">
<p><a href="/files/{{x.json}}">박스 JSON</a></p>
<table><tr><th>#<th>클래스<th>점수<th>박스 x1,y1,x2,y2<th>마스크</tr>
{% for d in x.detections %}<tr><td>{{d.index}}<td>{{d.class_name}}<td>{{'%.3f'|format(d.score)}}
<td>{{d.box_xyxy|join(', ')}}<td>{% if d.mask_file %}<a href="/files/{{m.run_id}}/{{d.mask_file}}">png</a>{% endif %}</tr>
{% endfor %}</table>
{% if x.detections and x.detections[0].mask_file %}<div class=masks>
{% for d in x.detections %}<img src="/files/{{m.run_id}}/{{d.mask_file}}" title="{{d.class_name}}">{% endfor %}</div>{% endif %}
</div>{% endfor %}</div>
{% endif %}"""


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template_string(PAGE, r=None, err=None)
    f = request.files.get("image")
    name = secure_filename(f.filename or "") if f else ""
    if not name or Path(name).suffix.lower() not in ALLOWED:
        return render_template_string(PAGE, r=None, err="jpg/png/bmp/webp 이미지를 선택하세요."), 400
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / name
        f.save(p)
        try:
            out = yolo_core.run(p, f.filename, request.host_url)
        except Exception as e:
            return render_template_string(PAGE, r=None, err=f"추론 실패: {e}"), 500
    return render_template_string(PAGE, r=out["results"], m=_Obj(out["manifest"]), err=None)


class _Obj(dict):
    """템플릿에서 m.input.original_name 식으로 접근하기 위한 래퍼."""
    def __getattr__(self, k):
        v = self[k]
        return _Obj(v) if isinstance(v, dict) else v


@app.route("/files/<path:p>")
def files(p):
    return send_from_directory(yolo_core.OUT, p)


if __name__ == "__main__":
    app.run("127.0.0.1", 5000)
