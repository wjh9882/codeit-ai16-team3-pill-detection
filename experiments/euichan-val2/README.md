# euichan-val2 — 두 번째 검증셋(val2)

> **한 줄 요약:** AI Hub v4 nomask에서 "형제 사진"을 묶음째 떼어 낸 **검증셋 785장(알약 94종, 새 알약 40종 전부 포함)**. 기존 val1과 Kaggle Public이 만점에 가까워 실험끼리 비교가 안 되는 문제를 해결하려고 만들었어요.

## 1. 왜 만들었나

| 문제 | 내용 |
|---|---|
| val1이 포화됨 | val1(45장)은 0.99 이상이라 실험 차이가 안 보여요 |
| val1에 없는 알약 | val1은 **24종**뿐이고, nomask에서 추가된 **새 알약 40종**은 한 장도 없어요 |
| Kaggle도 포화됨 | Public이 0.9997~1.0이라 차이가 우연과 구별되지 않아요 |
| 형제 사진 | AI Hub는 같은 배치에서 알약 하나만 바꿔 찍은 사진이 대부분이에요. 조합 이름으로만 나누면 거의 같은 사진이 train에 남아서 val도 만점이 나와요 |

## 2. 만든 방법

1. 사진을 16×16 흑백으로 줄여서 밝기를 표준화하고, **같은 각도(70/75/90도) 사진끼리** 픽셀 차이 평균(=차이 값, 0이면 똑같음)을 계산
2. 차이가 **기준값 0.14보다 작으면 형제 사진**으로 보고 한 묶음으로 연결 (A–B, B–C가 형제면 A·B·C 한 묶음). 같은 조합의 3각도는 항상 한 묶음
3. 대회 train(항상 학습에 쓰임)과 닮은 묶음, 150장 넘는 거대 묶음은 제외
4. seed 42로 섞은 뒤 **묶음째** 골라 약 10%를 val2로 만듦. 모든 알약이 train에 60% 이상(최소 3장) 남도록, 여러 알약이 고르게 들어가도록 선택

**기준값 0.14를 고른 이유:** "val2 사진이 train과 닮은 정도"가 "test 사진이 train과 닮은 정도"와 가장 비슷한 기준이에요.

| 기준 | val2 장수 | 알약 | 새 알약 | val2 가운데 값 | test 가운데 값 |
|---|---|---|---|---|---|
| 0.12 | 784 | 94 | 40 | 0.170 (test보다 쉬움) | 0.197 |
| **0.14** | **785** | **94** | **40** | **0.190** | 0.197 |
| 0.16 | 799 | 93 | 39 | 0.224 | 0.197 |
| 0.20 | 783 | 89 | 38 | 0.258 (test보다 어려움) | 0.197 |

![난이도 비교](figures/val2_difficulty_bar.png)

## 3. 결과

- val2: **785장**(v4 nomask 7,833장의 10%), 묶음 181개, 박스 **2,898개** (새 알약 박스 1,127개)
- 알약 **94종**(라벨에 쓰인 종류 전부), 새 알약 **40종 전부**, 각도 263/261/261
- 알약별 val2 비율 3~26%, val2에 3장 이하인 알약 0종

**val2를 뺀 기준 모델** (v4 nomask 96종, yolo11s, 640, 50ep, seed 42, 학습 7,227장)

| 장치 | val1 | **val2** | val2 IoU 0.75 | val2 IoU 0.95 | Kaggle Public |
|---|---|---|---|---|---|
| Colab T4 (AMP) | 0.9985 | **0.9777** | 0.9876 | 0.9441 | 0.99970 |
| 맥 MPS (fp32) | 0.9965 | **0.9784** | 0.9890 | 0.9420 | 1.00000 |

- val2를 빼고 학습해도 Kaggle은 전체 학습(0.99966)과 같아요 → **성능 손해 없이** 검증셋 확보
- 차이가 보이는 건 val2뿐이고, 특히 **IoU 0.95(약 0.94)** 에서 점수가 빠져요 → 박스 정밀도가 남은 과제
- 장치를 바꿔도 val2 차이는 0.0007 → nomask96 설정에서는 장치·AMP 영향이 거의 없어요

## 4. 파일

| 파일 | 내용 |
|---|---|
| `02_val2_v4nomask_의찬_colab.ipynb` | val2를 처음부터 다시 만드는 코랩 노트북 (1~7단계, 결과를 드라이브 `공용/val2_v4nomask/`에 저장) |
| `val2_v4nomask_th014.json` | val2 사진 이름 785개 + 만든 설정(기준값, seed 등) + 알약별 장수 |
| `val2_gt_v4nomask.json` | val2 정답 (COCO 형식, bbox = [x, y, w, h] 픽셀, category_id = 대회 번호) |
| `figures/` | 형제 사진 예시, 기준값별 난이도 비교(분포·막대), 정답 박스 확인 그림 |

## 5. 사용법

**① 학습에서 val2 빼기** (v4 nomask zip을 train에 합친 직후, 96종 번호표 셀 다음에 실행)

```python
V2_LIST = json.load(open("val2_v4nomask_th014.json", encoding="utf-8"))["val2"]
val2_img_dir = Path(cfg["work_dir"]) / "val2" / "images"
val2_img_dir.mkdir(parents=True, exist_ok=True)
for fn in V2_LIST:
    if (train_img_dir / fn).exists():
        shutil.move(str(train_img_dir / fn), str(val2_img_dir / fn))
    (train_lbl_dir / (Path(fn).stem + ".txt")).unlink(missing_ok=True)
for cache in (yolo_dir / "labels").glob("*.cache"):
    cache.unlink()
print(len(list(train_img_dir.glob("*"))))   # 7,227장이면 정상
```

**② val2로 채점하기** (val1과 같은 설정: conf 0.001, 이미지당 최대 10개)

```python
val2_gt = load_gt_coco("val2_gt_v4nomask.json")
val2_preds = predict_folder(model, [val2_img_dir / k for k in val2_gt], class_map,
                            key_fn=lambda p: Path(p).name, imgsz=640, device=DEVICE, **cfg["submission"])
print(full_report(val2_gt, val2_preds)["mAP75_95"])
```

전체 예시는 `notebooks/exp_의찬_v4_nomask96_noval2.ipynb`의 2-3 셀, 5-1 셀을 참고하세요.

## 6. 주의할 점

- **val2 점수를 보려면 val2 785장을 반드시 학습에서 빼야 해요.** 빼지 않은 모델은 정답을 미리 본 셈이에요 (예: 기존 v4 nomask 모델 0.9838).
- **최종 제출용 모델은 지금처럼 전체 데이터로 학습해요.** val2는 실험 비교용이에요.
- **v4 nomask zip 기준이에요.** category_id는 대회 번호라 어떤 모델이든 쓸 수 있지만, 학습할 때 YOLO 번호 ↔ 대회 번호 변환은 꼭 **학습에 쓴 zip의 번호표**로 해야 해요 (v2 nomask zip은 새 알약 40종의 순서가 달라요).
- **val2는 test보다 살짝 어려운 시험이에요.** 형제 사진을 떼어 내는 방식이라, test에 23% 있는 "학습 데이터와 아주 닮은 사진"이 val2에는 없어요. 그래서 val2 점수(0.978)가 Kaggle(0.9997)보다 낮게 나와요. **절대 점수보다 실험끼리의 순위**를 보는 용도로 써 주세요.
- **정답 라벨에 AI Hub 원본 오류가 일부 섞여 있어요** (윤하님 오류 분석: 정답 박스가 옆 알약 위에 그려진 경우 등). 모든 모델이 같은 정답으로 채점되니 비교는 공정하지만, 0.001 수준의 차이는 조심해서 해석해 주세요. 수정본은 따로 만들 예정이에요.
- **비교할 때는 조기 종료를 끄는 걸 추천해요** (`patience`를 에포크 수와 같게). val1이 작아서 best.pt 선택이 우연에 흔들릴 수 있어요 (맥에서 7에포크 모델이 best로 저장된 사례).
