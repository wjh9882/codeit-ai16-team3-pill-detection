# codeit-ai16-team3-pill-detection

# 💊 경구약제 이미지 객체 검출(Object Detection) 프로젝트

코드잇 스프린트 AI 엔지니어 16기 3팀의 초급 프로젝트 레포지토리입니다.  
사진 속 최대 4개의 경구약제 위치(Bounding Box)와 클래스(알약명)를 정밀하게 검출하는 모델을 개발합니다.

---

## 📌 1. 프로젝트 개요
* **목표:** 모바일 환경에서 촬영된 경구약제 이미지 내 알약 객체 탐지 및 분류 성능 극대화
* **평가 지표:** `mAP@[0.75:0.95]` (Kaggle Private Competition 기준)
* **진행 기간:** 2026.12.07 ~ 프로젝트 종료일

---

## 👥 2. 팀원 및 역할 분담

| 이름 | GitHub | 담당 역할 (초기 / 실험 파트) |
| :--- | :--- | :--- |
| 공윤하 | `@earthbomunow` | PM, 회의 진행, Kaggle 일일 제출 총괄 |
| 팀원1 | `@` | GitHub/협업 환경 세팅, 데이터 탐색(EDA) 및 모델 실험 |
| 팀원2 | `@` | 데이터 전처리 및 증강(Augmentation) 실험 |
| 팀원3 | `@` | 베이스라인 모델 구축 및 아키텍처 튜닝 |

---

## 📂 3. 디렉토리 구조
```text
codeit-ai16-team3-pill-detection/
├── configs/           # 모델 하이퍼파라미터 및 데이터 경로 설정 파일 (.yaml)
├── notebooks/         # 개인별 EDA 및 실험용 Colab 노트북 (.ipynb)
├── src/               # 검증된 공통 모듈 코드 (dataset.py, train.py, inference.py)
├── .gitignore         # 대용량 데이터셋, 가중치(.pt), 제출 파일(.csv) 제외 설정
└── README.md          # 프로젝트 개요 및 협업 가이드
```

---

## 🛠 4. 개발 환경 및 데이터 경로
* **실행 환경:** Google Colab (GPU 런타임) / Python 3.x / PyTorch / Ultralytics (YOLO)
* **데이터 관리:** 원본 이미지와 학습된 가중치(`best.pt`)는 팀 공용 Google Drive에서 관리하며 GitHub에 업로드하지 않습니다.

---

## 🤝 5. 협업 규칙 (Git & Kaggle)
1. **브랜치 전략:** `main` 브랜치에 직접 Push 하지 않고, 반드시 개인 브랜치(`feat/작업내용`)를 생성해 작업 후 Pull Request(PR)를 통해 병합합니다.
2. **Kaggle 제출 규칙:** 팀 전체 일일 제출 한도(10회)를 준수하기 위해, 로컬 검증 점수(Val mAP)가 개선된 모델에 한해 팀 디스코드 공유 후 제출합니다.
3. **데이터 보안 준수:** 대회 규정상 사용 금지된 AI Hub 데이터셋(`TL_2_조합.zip`, `TS_2_조합.zip`)은 일절 사용하지 않습니다.
