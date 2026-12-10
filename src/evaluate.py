"""대회 지표와 같은 방식의 mAP 계산: mAP@[0.75:0.95].

대회 설명
- IoU 0.75 ~ 0.95, 0.05 간격으로 AP 를 구해 평균
- 클래스별 AP 를 평균 (정답에 한 번도 나오지 않는 클래스는 평균에서 제외)
- 신뢰도(score)가 높은 예측부터 반영

COCO 방식(101점 보간)을 따라 직접 구현했어요. Kaggle 의 실제 채점 코드와 소수점 이하가 조금 다를 수 있지만,
'실험 A 가 B 보다 나은가'를 비교하는 용도로는 충분해요.

입력 형식
- gt   : {image_key: [(category_id, [x, y, w, h]), ...]}
- preds: [{"image_key", "category_id", "bbox": [x, y, w, h], "score"}, ...]
"""
import json
from collections import defaultdict

import numpy as np

COMPETITION_IOUS = [0.75, 0.80, 0.85, 0.90, 0.95]
COCO_IOUS = [round(0.5 + 0.05 * i, 2) for i in range(10)]


def iou_xywh(a, b):
    """a: (N,4) b: (M,4) xywh → (N,M) IoU"""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, 0, None], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, 1, None], b[None, :, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(union > 0, inter / union, 0.0)


def _ap_101(tp, n_gt):
    if n_gt == 0:
        return np.nan
    if len(tp) == 0:
        return 0.0
    tp = np.asarray(tp, float)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, np.finfo(float).eps)
    for i in range(len(precision) - 2, -1, -1):          # 오른쪽에서 왼쪽으로 최댓값 (envelope)
        precision[i] = max(precision[i], precision[i + 1])
    rs = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, rs, side="left")
    return float(np.mean([precision[i] if i < len(precision) else 0.0 for i in idx]))


def evaluate(gt, preds, iou_thresholds=COMPETITION_IOUS, max_dets=100):
    """반환: {"mAP": 평균, "per_class": {category_id: AP}, "per_iou": {iou: mAP}}"""
    gt_by = defaultdict(lambda: defaultdict(list))            # cls → img → boxes
    for img, objs in gt.items():
        for c, b in objs:
            gt_by[int(c)][img].append(b)
    # 이미지별 상위 max_dets 개만
    by_img = defaultdict(list)
    for p in preds:
        by_img[p["image_key"]].append(p)
    kept = []
    for img, ps in by_img.items():
        kept += sorted(ps, key=lambda p: -p["score"])[:max_dets]
    pred_by = defaultdict(list)
    for p in kept:
        pred_by[int(p["category_id"])].append(p)

    per_class, per_iou = {}, defaultdict(list)
    for c, imgs in gt_by.items():                              # 정답에 있는 클래스만 평가
        n_gt = sum(len(v) for v in imgs.values())
        ps = sorted(pred_by.get(c, []), key=lambda p: -p["score"])
        ious_cache = {}
        aps = []
        for t in iou_thresholds:
            used = {img: np.zeros(len(v), bool) for img, v in imgs.items()}
            tp = []
            for k, p in enumerate(ps):
                g = imgs.get(p["image_key"])
                if not g:
                    tp.append(0); continue
                if k not in ious_cache:
                    ious_cache[k] = iou_xywh([p["bbox"]], g)[0]
                ious = ious_cache[k].copy()
                ious[used[p["image_key"]]] = -1
                j = int(np.argmax(ious))
                if ious[j] >= t:
                    used[p["image_key"]][j] = True
                    tp.append(1)
                else:
                    tp.append(0)
            ap = _ap_101(tp, n_gt)
            aps.append(ap)
            per_iou[t].append(ap)
        per_class[c] = float(np.mean(aps))
    return dict(mAP=float(np.mean(list(per_class.values()))) if per_class else 0.0,
                per_class=per_class,
                per_iou={t: float(np.mean(v)) for t, v in per_iou.items()})


def full_report(gt, preds):
    """대회 지표 + 참고용 mAP50, mAP50-95 를 한 번에"""
    comp = evaluate(gt, preds, COMPETITION_IOUS)
    return dict(mAP75_95=comp["mAP"],
                mAP50=evaluate(gt, preds, [0.5])["mAP"],
                mAP50_95=evaluate(gt, preds, COCO_IOUS)["mAP"],
                per_class=comp["per_class"], per_iou=comp["per_iou"])


def load_gt_coco(path, key="file_name"):
    """prepare_data 가 만든 work/val_gt.json → evaluate 용 gt. key 는 이미지를 구분할 값."""
    d = json.load(open(path, encoding="utf-8"))
    id2key = {im["id"]: im[key] for im in d["images"]}
    gt = {k: [] for k in id2key.values()}
    for a in d["annotations"]:
        gt[id2key[a["image_id"]]].append((a["category_id"], a["bbox"]))
    return gt
