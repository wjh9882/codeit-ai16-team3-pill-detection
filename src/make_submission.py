"""모델 예측 → Kaggle 제출 CSV.

⚠️ 자주 하는 실수 세 가지를 여기서 한 번에 처리해요.
1. bbox 형식: YOLO 는 [x1, y1, x2, y2] 를 내지만, 제출은 [x, y, w, h] (COCO 형식, 픽셀)
2. category_id: YOLO 번호(0, 1, 2...)가 아니라 대회 category_id(1900, 16548...)
3. image_id: 테스트 이미지 파일명의 숫자 (예: 123.png → 123)
"""
from pathlib import Path

import pandas as pd

COLUMNS = ["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"]


def test_image_id(path):
    return int(Path(path).stem)


def yolo_result_to_preds(result, class_map, image_key, conf_threshold=0.001, max_per_image=10):
    """ultralytics Results 한 장 → 예측 dict 목록 (evaluate / 제출 공용)"""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    conf = boxes.conf.cpu().numpy()
    order = conf.argsort()[::-1]
    out = []
    for i in order:
        if conf[i] < conf_threshold or len(out) >= max_per_image:
            continue
        x1, y1, x2, y2 = xyxy[i]
        out.append(dict(image_key=image_key, category_id=class_map.to_category(cls[i]),
                        bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)], score=float(conf[i])))
    return out


def predict_folder(model, image_paths, class_map, key_fn, conf_threshold=0.001, max_per_image=10,
                   imgsz=640, batch=16, **predict_kwargs):
    """폴더(또는 경로 목록)의 이미지 전부 예측. key_fn: 경로 → 이미지 구분값"""
    preds = []
    image_paths = [str(p) for p in image_paths]
    for i in range(0, len(image_paths), batch):
        results = model.predict(image_paths[i:i + batch], imgsz=imgsz, conf=conf_threshold,
                                max_det=max(max_per_image, 10), verbose=False, **predict_kwargs)
        for r in results:
            preds += yolo_result_to_preds(r, class_map, key_fn(r.path), conf_threshold, max_per_image)
    return preds


def preds_to_submission(preds, path=None):
    rows = []
    for k, p in enumerate(sorted(preds, key=lambda p: (p["image_key"], -p["score"])), start=1):
        x, y, w, h = p["bbox"]
        rows.append([k, int(p["image_key"]), int(p["category_id"]),
                     int(round(x)), int(round(y)), int(round(w)), int(round(h)), round(float(p["score"]), 5)])
    df = pd.DataFrame(rows, columns=COLUMNS)
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    return df


def validate_submission(df_or_path, test_dir, class_map=None):
    """제출 전 점검. 문제 목록을 돌려준다 (빈 목록이면 통과)."""
    df = pd.read_csv(df_or_path) if isinstance(df_or_path, (str, Path)) else df_or_path
    problems = []
    if list(df.columns) != COLUMNS:
        problems.append(f"컬럼 이름/순서가 달라요: {list(df.columns)}")
        return problems
    test_ids = {int(p.stem) for p in Path(test_dir).glob("*.png")}
    missing = test_ids - set(df["image_id"])
    if missing:
        problems.append(f"예측이 하나도 없는 테스트 이미지 {len(missing)}장 (예: {sorted(missing)[:5]})")
    extra = set(df["image_id"]) - test_ids
    if extra:
        problems.append(f"테스트 폴더에 없는 image_id {len(extra)}개 (예: {sorted(extra)[:5]})")
    if df["annotation_id"].duplicated().any():
        problems.append("annotation_id 에 중복이 있어요")
    if ((df["score"] < 0) | (df["score"] > 1)).any():
        problems.append("score 가 0~1 범위를 벗어났어요")
    if ((df["bbox_w"] <= 0) | (df["bbox_h"] <= 0)).any():
        problems.append("너비나 높이가 0 이하인 박스가 있어요")
    if (df["category_id"] < 100).all():
        problems.append("category_id 가 전부 100 미만이에요. YOLO 번호를 그대로 쓴 것 같아요!")
    if class_map is not None:
        unknown = set(df["category_id"]) - set(class_map.category_ids)
        if unknown:
            problems.append(f"변환표에 없는 category_id: {sorted(unknown)[:5]}")
    return problems
