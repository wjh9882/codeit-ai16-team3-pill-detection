# 승우 · 알약 라벨 보정

- `aihub_label_fixes.json`에 대회 데이터 박스 보정 3장, AI Hub 라벨 수정 38장, 학습에 사용하는 AI Hub 마스킹 30장과 학습 제외 4장을 기록했습니다. 마스킹과 라벨 수정이 같은 이미지에 적용될 수 있습니다.
- `review.html`에서 이번 검토 대상 70장의 라벨 좌표와 변경 내역을 파일명으로 검색할 수 있습니다.

## 검토 페이지 사용법

1. GitHub에서 `review.html`을 내려받아 Chrome 또는 Edge에서 엽니다.
2. **수정 전 폴더**에 기존 `work_aihub`를, **수정 후 폴더**에 보정된 `fix_work_aihub`를 선택합니다. 사진은 선택한 폴더에서 브라우저가 직접 읽습니다.
3. **작업 → 학습 제외**에서 제외한 사진 4장과 사유를 볼 수 있습니다.

## 수정 목록 적용 기준

- 대회 원본 주석에는 `base_bbox_fixes`의 기존 박스와 새 박스를 대응시켜 YOLO 라벨과 검증용 COCO 정답에 동일한 보정을 적용합니다.
- AI Hub는 팀 공용 `aihub_extracted.zip`을 기준으로 합니다. `mask_xyxy`는 원본 이미지 픽셀 좌표, `labels_before`와 `labels_after`는 YOLO 라벨입니다. `exclude_reason`이 있는 파일은 학습셋에서 제외합니다.
- 보정 후 로컬에서 학습 1,588장과 검증 45장의 이미지·라벨 대응을 확인했습니다. YOLO 클래스 순서는 수정 목록의 `category_ids`와 같아야 합니다.
