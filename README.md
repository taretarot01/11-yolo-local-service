# 로컬 YOLO 웹 서비스 (yolo26n / yolo26n-seg)

사진 한 장을 올리면 **탐지 모델(yolo26n)** 과 **세그멘테이션 모델(yolo26n-seg)** 로 박스·클래스·점수와 마스크를 보여 주고,
`conf=0.25` 와 `conf=0.50` 결과를 2×2 로 나란히 비교하는 로컬 웹 서비스입니다. (`imgsz=640`, `device=cpu`)

## 실행 방법

환경: Windows 11, Python 3.15.2, CPU 전용 (torch 2.16.0+cpu, ultralytics 8.4.263)

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python download_models.py     # models/ 에 yolo26n.pt, yolo26n-seg.pt 다운로드
.\.venv\Scripts\python app.py                 # http://127.0.0.1:5000
```

브라우저에서 이미지를 올리면 실행됩니다. 서버는 `127.0.0.1` 에만 열리므로 이미지는 이 PC 밖으로 나가지 않습니다.

## 파일 구성

| 파일 | 역할 |
|---|---|
| `app.py` | Flask 웹 화면 (업로드, 2×2 비교, 표, 파일 링크) |
| `yolo_core.py` | 추론·저장·manifest 기록 |
| `download_models.py` | 모델 가중치 다운로드 |
| `outputs/yolo/<run_id>/` | 실행별 결과 이미지, 박스 JSON, 마스크 PNG, manifest.json |
| `outputs/yolo/manifest.json` | 최신 실행 + 누적 실행 목록 |
| `outputs/yolo/code/` | 실행 당시 코드 사본 |

저장 결과 한 번에 4세트(`det_conf0.25`, `det_conf0.50`, `seg_conf0.25`, `seg_conf0.50`)가 만들어집니다.
마스크는 모델이 낸 다각형을 **원본 해상도**로 채운 인스턴스별 PNG 입니다. `manifest.json` 에는 입력 파일, 모델·패키지 버전, 실행 위치, 설정이 있습니다.

## 도구 선택 이유

- **ultralytics**: 요구된 `yolo26n.pt` / `yolo26n-seg.pt` 를 바로 불러올 수 있는 공식 패키지.
- **Flask**: 업로드 → 결과 표시만 필요해서 가장 단순한 로컬 서버를 택함.
- **CPU**: 과제 조건(`device=cpu`). 이 PC 에는 GPU 가 있지만 설치된 torch 가 CPU 빌드라 사용하지 않음.
- **conf 두 값 비교**: 임계값이 결과를 얼마나 바꾸는지 같은 화면에서 확인하기 위함.

## 입력 자료와 사용 범위

- 예시 입력: Ultralytics 공개 샘플 `bus.jpg` (https://ultralytics.com/images/bus.jpg). 사람이 찍혀 있지만 **사람 수와 위치(박스)만 탐지**하며 신원 식별·판정은 하지 않음.
- 본인이 직접 올린 개인 사진의 결과는 저장소에 포함하지 않음(`.gitignore`). 다른 사람이 찍힌 사진을 쓸 때는 공유 동의를 받은 자료만 사용할 것.
- 모델 가중치(`*.pt`)는 저장소에 넣지 않고 `download_models.py` 로 받음 (Ultralytics 라이선스 AGPL-3.0 확인 필요).

## 원본 대조 기록 (bus.jpg, 810×1080)

| 모델 | conf | 검출 수 | 내용 |
|---|---|---|---|
| yolo26n | 0.25 / 0.50 | 5 / 5 | bus 0.88, person 0.87·0.86·0.85·0.66 |
| yolo26n-seg | 0.25 / 0.50 | 5 / 5 | bus 0.86, person 0.88·0.86·0.81·0.65 |

- 원본 이미지와 결과 이미지를 눈으로 비교: 버스 1대와 보이는 사람 4명에 박스·마스크가 맞게 붙었음. 가장자리에 걸친 사람(왼쪽 0.65, 오른쪽 0.86)은 몸이 잘려 있어 마스크도 잘린 부분까지만 있음.
- **처음 예상**: conf 0.50 에서는 낮은 점수 검출이 사라질 것. **실제**: 최저 점수가 0.65 라 두 conf 결과가 **완전히 같았음**. 이 사진으로는 임계값 효과를 보여 주지 못함.
- 탐지 모델과 seg 모델은 같은 객체를 잡았지만 점수·박스 좌표가 조금 다름(서로 다른 가중치).

## 확인 필요 / 한계

- **확인 필요**: 버스 창 안쪽처럼 가려지거나 작은 사람이 있었는지는 정답(라벨) 없이 눈으로만 봐서 놓친 대상을 단정할 수 없음. 정확도(mAP 등)는 측정하지 않음.
- 사진 1장(공개 샘플)만 검증함. 어두운 사진, 작은 물체, 다른 해상도에서의 동작은 미확인.
- 점수가 0.25 미만이라 걸러진 대상은 화면에 나타나지 않음. "없음"이 아니라 "임계값 아래"일 수 있음.
- 개발용 Flask 서버이며 로컬 단일 사용자 전제. 업로드 크기 30MB 제한, 확장자(jpg/png/bmp/webp)만 검사.
