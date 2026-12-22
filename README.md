![알약을 찾아라! 경구약제 이미지 객체 검출, 코드잇 AI 16기 3조. 점수 0.676에서 1.000](images/quest/title.png)

![스테이지별 Kaggle Public 점수: 0.67638, 0.73725, 0.98905, 0.99966, 1.00000. 약사: 머리를 바꾸는 것보다 좋은 문제집을 주는 게 더 중요했어요](images/quest/stages.png)

<p align="center">
  <a href="report.pdf?raw=true"><b>📄 최종 보고서 PDF 다운로드</b></a> ·
  <a href="#재현-방법"><b>🔁 재현 방법</b></a> ·
  <a href="#협업일지"><b>📝 협업일지</b></a> ·
  <a href="https://www.kaggle.com/competitions/ai-16-object-detection"><b>🏆 Kaggle 대회</b></a> ·
  <a href="https://whatspill-app.vercel.app"><b>💊 앱 데모 보기(샘플)</b></a>
</p>

## 🎮 게임 방법

**미션:** 알약 사진 한 장을 보고 **어디에 어떤 알약이 있는지** 찾아라!

탐지 로봇 YOLO가 알약마다 네모 박스를 치고 이름을 붙입니다. 박스를 정확하게 그릴수록 점수가 높습니다. 약 정보와 함께 먹으면 안 되는 약을 알려 주는 앱에 쓰는 상황을 가정했습니다.

| | |
|---|---|
| **난이도** | 대회가 준 학습 사진은 232장뿐이고, 시험 사진에는 학습 때 못 본 알약이 나옵니다. |
| **공략법** | 모델을 바꾸는 대신 **데이터를 늘리고 고쳤습니다.** |
| **최고 기록** | Kaggle Public **0.67638 → 1.00000** (1점 만점) |

> Public은 시험 사진의 절반으로 매긴 점수입니다. 나머지 절반인 Private 점수는 대회 마감 후 공개됩니다.

![파티원 소개: 윤하 파티장, 의찬 시험장 건축가, 재희 수집가, 승우 감정사](images/quest/party.png)

## 🗺️ 모험 기록

### 스테이지 1. 무기를 바꿔 보자

외부 데이터(v2)를 더해 0.73725가 된 뒤, YOLO의 크기와 버전을 다섯 가지로 바꿨지만 점수 차이는 0.012뿐이었습니다.

![모델 다섯 가지의 Kaggle Public 점수는 0.73659부터 0.74889까지 거의 같다. 약사: 배운 책이 같으면 모르는 건 똑같이 몰라요](images/quest/weapons.png)

<details>
<summary><b>📊 모델 비교 표와 학습 곡선</b></summary>

| 모델 | val1 | val1 IoU 0.95 | Kaggle Public |
|---|---|---|---|
| YOLO11m | 0.9920 | 0.966 | 0.74889 |
| YOLOv8s | 0.9865 | 0.940 | 0.74436 |
| YOLO11s | 0.982 | 0.918 | 0.73725 |
| YOLO12s | 0.9938 | 0.977 | 0.73720 |
| YOLO11n | 0.9924 | 0.968 | 0.73659 |

![YOLO12s 학습 곡선](images/training_curve_yolo12s.png)

</details>

### 스테이지 2. 보스 1, 회색 가림막

대회 대상 56종이 아닌 알약은 회색으로 가려 두었는데, 시험에는 그런 알약도 나왔습니다. 가림막을 걷고 새 알약 40종의 이름을 가르쳤습니다.

![가린 채로 학습하면 0.73725, 이름을 붙여 학습하면 0.98905. 약사: 시험에 나올 알약을 가려 둔 채 공부한 셈이었어요](images/quest/boss1.png)

### 스테이지 3. 사진을 다섯 배로 모으자

학습 사진을 1,592장에서 8,012장으로 늘리자 점수가 0.99966이 되었습니다.

![학습 사진 1,592장일 때 0.98905, 8,012장일 때 0.99966. 약사: 여러 각도와 조합으로 많이 볼수록 덜 헷갈려요](images/quest/collect.png)

### 최종 스테이지. 새 시험장과 보스 2

기존 검증 사진(val1)은 45장뿐이라 모델의 우열을 가릴 수 없었습니다. 그래서 시험 사진과 난이도가 비슷한 **785장짜리 검증셋 val2**를 만들었습니다. val2를 학습에서 뺀 모델이 Public 1.00000을 기록했습니다.

![val1 45장과 val2 785장 비교. 약사: 실력을 가리려면 더 넓은 시험지가 필요했죠](images/quest/training.png)

<details>
<summary><b>📊 val2 난이도와 seed 반복 실험</b></summary>

![기준값별 val2와 test의 난이도 비교](images/val2_threshold.png)

**같은 설정으로 다섯 번 학습하면:** seed만 바꿔도 val2는 0.9836~0.9895, Public은 0.99939~1.00000 사이에서 움직였습니다. 그래서 val2에서 0.006보다 작은 차이는 우열로 보지 않았습니다.

![seed 5개의 val2와 Public](images/seed_stability.png)

</details>

val2에서 처음 찾은 오류 39개의 대부분은 모델이 아니라 **정답 라벨의 오류**였습니다. 라벨 24건을 고치고 val2를 학습하지 않은 모델로 다시 보니 오류는 8개였습니다.

![오류가 39개에서 8개로 줄었다. 약사: AI가 틀린 줄 알았는데 정답지가 틀렸더라고요](images/quest/boss2.png)

<details>
<summary><b>📊 오류 분석과 사진 조건별 점수</b></summary>

![오류 종류별 개수: 연습과 본 실행](images/error_before_after.png)

**남은 오류 8개:** 중복 5개, 놓침 2개, 혼동 1개입니다. 비슷하게 생긴 캡슐(38954와 13161)을 헷갈리거나 새 알약 31705를 놓쳤습니다.

**사진 조건별 점수:** 촬영 각도, 알약 개수, 알약 사이 거리로 나눠도 점수는 0.987~0.993으로 비슷했습니다.

![조건별 점수와 오류 수](images/condition_analysis.png)

</details>

## 🎁 보너스: WhatsPill 데모 (시연용)

**[👉 WhatsPill 데모 보기](https://whatspill-app.vercel.app)**

> ⚠️ **시연용 데모입니다.** 화면에 나오는 결과는 미리 준비한 샘플이며, 올린 사진을 실제로 분석한 것이 아닙니다. 약을 확인하거나 복용을 판단하는 데 쓰지 마세요.

알약 사진을 찍으면 약 이름, 효능, 복용법, 주의사항을 알려 주는 앱을 만든다면 어떤 모습일지 보여 주는 화면입니다.

<p align="center">
  <img src="images/app_1_home.png" width="23%" alt="첫 화면">
</p>

앱에 연결할 때를 대비해, 일반 PC에서도 빠르게 돌도록 모델을 가볍게 만드는 실험도 했습니다. INT8 변환 후에도 정확도는 원본의 99.43%를 유지했습니다.

![모델 포맷별 추론 시간과 파일 크기](images/lightweight.png)

---

# 자세한 내용

## 최종 모델

| 모델 | 학습 데이터 | 학습 환경 | val2 (수정본) | Kaggle Public | Private |
|---|---|---|---|---|---|
| **1. noval2** | v4 nomask96에서 val2 제외, 7,227장 | Mac (MPS) | 0.9888 | **1.00000** | 마감 후 공개 |
| 2. full | v4 nomask96 전체, 8,001장 | Colab T4 | 평가 제외 | 0.99866 | 마감 후 공개 |

공통 설정: YOLO11s, 입력 640, batch 16, seed 42. 평가 지표는 mAP@[0.75:0.95]입니다.

## 데이터

| 이름 | 사진 | 알약 종류 | 설명 |
|---|---|---|---|
| 대회 train | 232장 | 56종 | 라벨이 빠진 8장을 빼고 train 179장, val1 45장으로 나눔 |
| AI Hub v4 nomask96 | 7,833장 | 96종 | 대회 56종 + 새 알약 40종인 외부 데이터 |
| val2 | 785장 | 94종 | v4에서 닮은 사진끼리 묶어 통째로 떼어 냄 |
| 대회 test | 842장 | - | Kaggle 채점용 |

대회 가이드에서 금지한 조합 데이터(TS_2, TL_2)는 쓰지 않았습니다. 원본 데이터 묶음과 모델 가중치는 저장소에 올리지 않았고, val2 정답 좌표와 실험별 설명 그림만 있습니다. 외부 데이터는 [AI Hub](https://aihub.or.kr)의 경구약제 이미지 데이터로, 한국지능정보사회진흥원의 사업결과입니다.

## 재현 방법

최고 점수(Public 1.00000) 모델은 **1. noval2**입니다.

```bash
pip install -r requirements.txt
```

1. **데이터 준비:** 대회 데이터는 노트북이 Kaggle에서 받습니다. 외부 데이터 `aihub_v4_nomask_96.zip`은 팀 드라이브에서 관리합니다. val2 목록은 [`val2_v4nomask_th014.json`](experiments/euichan-val2/val2_v4nomask_th014.json)을 그대로 씁니다.
2. **학습 코드:** [`exp_의찬_v4_nomask96_noval2.ipynb`](experiments/euichan-noval2/exp_%EC%9D%98%EC%B0%AC_v4_nomask96_noval2.ipynb)를 위에서부터 실행합니다. 필요한 파일과 실행 순서는 [재현 안내](experiments/euichan-noval2/README.md)에 있습니다.
3. **학습 설정:** YOLO11s(COCO 사전학습), 입력 640, 50에포크, batch 16, seed 42, **patience 50**, Mac MPS
4. **가중치:** [`v4_nomask96_noval2_best.pt`](https://drive.google.com/file/d/1Ksacbw9FaXCCtKM44xMC2gUyU7_wy7fr/view) (팀 드라이브 `공용/val2_v4nomask/`). 파일 확인용 SHA-256은 [재현 기록](experiments/seungwoo/val2_mac_640.json)에 있습니다.
5. **예측 설정:** 신뢰도 하한 0.001, 사진당 최대 10개. 96종 예측을 걸러 내지 않고 그대로 제출

> 같은 데이터를 Colab T4에서 학습한 모델(seed 42)의 Public은 0.99970이었습니다. 기기가 다르면 점수가 조금 달라질 수 있습니다.

같은 가중치를 다른 컴퓨터(RTX 2080 SUPER)에서 다시 추론해 제출했을 때도 Public 1.00000이 나왔습니다.

## 코드 흐름과 폴더

![베이스라인 공통 파이프라인](images/pipeline.png)

| 위치 | 내용 |
|---|---|
| [`src/`](src) | 공통 코드: 데이터 준비, 분할, 평가, 제출 파일 만들기 |
| [`configs/`](configs) | 공통 설정, 알약 번호표(56종), 라벨 오류 수정 목록 |
| [`splits/`](splits) | 팀 공통 train 179장 / val1 45장 분할 |
| [`scripts/`](scripts) | Mac 학습 환경 설치 |
| [`notebooks/`](notebooks) | [베이스라인](notebooks/00_baseline.ipynb), 승우 실험 노트북 |
| [`experiments/euichan-noval2/`](experiments/euichan-noval2) | 의찬: 최고 점수 모델 학습·평가·제출 노트북과 재현 안내 |
| [`experiments/euichan-val2/`](experiments/euichan-val2) | 의찬: val2 만들기, 정답 라벨 24건 수정 |
| [`experiments/jaehee/`](experiments/jaehee/) | 재희: AI Hub v4 데이터 확장·가림 해제(`nomask96`) 학습 및 모델 경량화 비교 |
| [`experiments/yunha/`](experiments/yunha) | 윤하: 모델 비교, 오류 분석, 중복 제거 실험, 조건별 분석 |
| [`experiments/seungwoo/`](experiments/seungwoo) | 승우: 새 알약 40종 신뢰도 분석, 최종 모델 재현 |
| [`experiments/seungwoo-label-fixes/`](experiments/seungwoo-label-fixes) | 승우: 사진 70장 라벨 검토 |
| [`experiments/seungwoo-v4-yolo11m/`](experiments/seungwoo-v4-yolo11m) | 승우: v4 데이터 + YOLO11m 학습 기록 |
| [`experiments.csv`](experiments.csv) | 실험 기록 일부(3건). 전체 비교는 위 표와 보고서에 있음 |

## 한계와 다음 단계

- 모든 사진이 스튜디오에서 찍은 것이라, 휴대폰 사진이나 겹친 알약에서의 성능은 확인하지 못했습니다.
- 학습 데이터에 라벨 오류가 의심되는 사진이 212장(2.6%) 남아 있습니다. 고쳐서 다시 학습하는 것이 다음 단계입니다.
- 웹 데모는 실제 모델과 연결했을 때 인식 결과가 어긋나 지금은 샘플 결과만 보여 줍니다. 연결을 바로잡는 일이 남아 있습니다.

## 팀원

| 이름 | 맡은 일 |
|---|---|
| 윤하 (팀장) | 일정과 합의 정리, 모델 비교, 오류 분석 |
| 의찬 | 공통 코드와 베이스라인, val2 제작, 정답 라벨 수정 |
| 재희 | 외부 데이터 구축, 가림 해제, 경량화, WhatsPill 데모 |
| 승우 | 라벨 검토, 새 알약 신뢰도 분석, 최종 제출 재현 |

### 협업일지

<!-- 채우기 3: "준비 중"을 [보기](링크)로 바꾸기. 마감 12/23 23:50 -->

| 윤하 | 의찬 | 재희 | 승우 |
|---|---|---|---|
| [보기](https://app.notion.com/p/43258beb523d80dd8db2cbb84548d260) | [보기](https://app.notion.com/p/42f2607f0e1a81e7ae68cdfdc39dd456?v=42f2607f0e1a819eaef2000c27f6ad16) | [보기](https://github.com/wjh9882/code-it-project-log) | [보기](https://velog.io/@zeronyang/series/Daily-%ED%98%91%EC%97%85%EC%9D%BC%EC%A7%80) |

<details>
<summary><b>용어가 낯설다면</b></summary>

| 용어 | 뜻 |
|---|---|
| 객체 검출 | 사진에서 물체의 위치(박스)와 종류를 함께 찾는 일 |
| YOLO | 객체 검출에 널리 쓰는 AI 모델. 뒤의 n, s, m은 크기 |
| IoU | 예측 박스와 정답 박스가 겹치는 정도. 1이면 완전히 같음 |
| mAP@[0.75:0.95] | IoU 0.75~0.95 기준의 평균 점수. 박스를 정확히 그려야 높음 |
| 라벨 | 사람이 미리 달아 둔 정답 박스와 이름 |
| seed | 학습의 무작위 순서를 정하는 숫자 |

</details>
