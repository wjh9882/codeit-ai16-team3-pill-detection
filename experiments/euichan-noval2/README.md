# euichan-noval2 — 최고 점수 모델(Kaggle Public 1.00000) 재현

> **한 줄 요약:** 팀 최종 제출 1번 모델의 학습·평가·제출 노트북이에요. v4 nomask96(96종)에서 **val2 785장을 학습에서 뺀** YOLO11s 모델이고, Kaggle Public **1.00000**을 받았어요.

## 1. 모델 정보

| 항목 | 값 |
|---|---|
| 노트북 | `exp_의찬_v4_nomask96_noval2.ipynb` |
| 실험 이름 | `exp_의찬_v4_nomask96_noval2_p50_mps` |
| 모델 | YOLO11s (COCO 사전학습 `yolo11s.pt`) |
| 데이터 | 대회 train + AI Hub v4 nomask96 (96종) − val2 785장 = **7,227장** |
| 설정 | 입력 640, 50에포크, batch 16, seed 42, `patience=50`(조기 종료 없음), `deterministic=True`, 나머지 기본값 |
| 환경 | 맥 MPS(32비트), Python 3 · ultralytics **8.4.229** (`requirements.txt`) |
| 학습 시간 | 약 4.3시간 (맥) |
| 사용 가중치 | `best.pt` (47에포크) |
| 제출 설정 | 신뢰도 0.001 이상, 이미지당 최대 10개 (`configs/base.yaml`의 `submission`) |
| 점수 | val1 0.9965 · val2 원본 정답 0.9784 / 수정본 0.9888 · **Kaggle Public 1.00000** |

## 2. 필요한 파일

| 파일 | 어디에 | 비고 |
|---|---|---|
| 팀 공통 코드 (`src/`, `configs/`, `splits/`) | 이 저장소 | 노트북은 저장소 최상위(`pill-detection/`)에서 실행돼요 |
| `aihub_v4_nomask_96.zip` | 팀 드라이브 공용 폴더 | 외부 데이터. **저장소에 올리지 않아요** |
| `val2_v4nomask_th014.json` | 이 저장소 `experiments/euichan-val2/` | val2 목록 785장. **다시 만들지 말고 이 파일을 그대로** 써야 같은 785장이 빠져요 |
| `val2_gt_v4nomask.json` | 이 저장소 `experiments/euichan-val2/` | val2 정답 (원본). 수정본은 `val2_gt_v4nomask_fixed.json` |
| `kaggle.json` | 각자 발급 | 대회 데이터 다운로드용. **절대 공유·업로드 금지** |
| `best.pt` (선택) | 팀 드라이브 `공용/val2_v4nomask/v4_nomask96_noval2_best.pt` | 학습 없이 제출 파일만 재현할 때. 19.3MB, SHA-256 `99148d95cc378ec3…` (`experiments/seungwoo/val2_mac_640.json`의 값과 같음) |

## 3. 실행 방법

### A. 처음부터 다시 학습
1. `pip install -r requirements.txt` (torch는 각자 환경에 맞게)
2. **맥:** `aihub_v4_nomask_96.zip`을 `pill-detection` 폴더의 **상위 폴더**에, val2 json 2개를 상위 폴더의 `val2_work/`에 둡니다.
   **코랩:** T4 GPU, `pill-detection.zip`과 `kaggle.json`을 `/content`에 올리면 나머지 파일은 팀 드라이브에서 자동 복사돼요.
3. 노트북을 **위에서부터 순서대로** 실행: 2(데이터 준비) → 2-1(AI Hub 병합, 8,012장) → 2-2(96종 번호표) → 2-3(val2 785장 빼기, **7,227장**이면 정상) → 4(학습) → 5(평가) → 6(제출 파일)
4. 제출 파일: `submissions/exp_의찬_v4_nomask96_noval2_p50_{장치}.csv`

### B. 학습 없이 제출 파일만 재현
1. 드라이브의 `best.pt`를 받아 둡니다.
2. 노트북의 1~2-3 셀(데이터 준비)을 실행한 뒤, 4(학습) 셀 대신 `BEST = Path("best.pt 경로")`로 지정하고 5·6 셀을 실행합니다.

## 4. 재현 범위 (꼭 읽어 주세요)

- **가중치로 재현:** 같은 `best.pt`로 예측하면 같은 결과가 나와요. 승우님이 RTX 2080 SUPER에서 val2 세 지표를 소수 넷째 자리까지 재현했어요.
- **처음부터 학습:** 같은 seed·같은 기기면 결과가 같았어요(코랩 T4에서 val1·Public 완전 일치 확인). **다른 기기나 seed에서는** val2가 약 0.006 범위에서 흔들려요(seed 5개: 0.9873 ± 0.0023). 맥에서 이 모델을 다시 학습해 본 적은 없어요.
- 코랩에서 같은 설정으로 학습한 모델(seed 42)은 Public 0.99970이었어요. 1.00000과의 차이는 흔들림 범위 안이에요(보고서 6.6).

## 5. 저장소용으로 바꾼 것

원본 노트북(`notebooks/exp_의찬_v4_nomask96_noval2.ipynb`)에서 아래만 바꿨어요. 학습·평가 코드는 그대로예요.
- 예전 실험에서 남은 셀 `BEST = Path(BEST).parent / "last.pt"` 삭제 (이번 실행에서는 돌리지 않았지만, 위에서부터 실행하면 잘못된 가중치로 평가돼요)
- "최종 제출용이 아니에요" 안내 문구를 "팀 최종 제출 1번"으로 수정
