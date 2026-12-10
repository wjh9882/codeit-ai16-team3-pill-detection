"""원본 데이터 → 학습용 데이터.

하는 일
1. 알약마다 하나씩 있는 JSON 을 이미지 단위로 합친다.
2. configs/label_fixes.json 의 라벨 오류를 고친다.
3. 라벨이 빠진 이미지를 처리한다 (기본: 학습에서 제외).
4. YOLO 형식 데이터셋(images/, labels/, data.yaml)을 만든다.

사용법
    python -m src.prepare_data            # 저장소 루트에서
    또는 노트북에서  from src.prepare_data import prepare;  prepare(cfg)
"""
import glob
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import yaml

from .class_map import ClassMap
from .split import make_or_load_split
from .utils import REPO_ROOT, codes_in_file_name, load_config


# ---------------------------------------------------------------- 1. 읽기
def load_raw_annotations(data_root):
    """{file_name: {"id", "width", "height", "anns": [{"category_id", "bbox"}]}} 와 {category_id: 이름}"""
    images, id_to_name = {}, {}
    files = sorted(glob.glob(os.path.join(data_root, "train_annotations", "**", "*.json"), recursive=True))
    if not files:
        raise FileNotFoundError(f"{data_root}/train_annotations 에 JSON 이 없어요.")
    for f in files:
        with open(f, encoding="utf-8") as fp:
            d = json.load(fp)
        im = d["images"][0]
        rec = images.setdefault(im["file_name"], dict(id=im["id"], width=im["width"],
                                                      height=im["height"], anns=[]))
        for c in d.get("categories", []):
            id_to_name[int(c["id"])] = (c.get("name") or "").strip()
        for a in d.get("annotations", []):
            b = a.get("bbox")
            if isinstance(b, list) and len(b) == 4:
                rec["anns"].append(dict(category_id=int(a["category_id"]), bbox=[float(v) for v in b]))
    return images, id_to_name


# ---------------------------------------------------------------- 2~3. 오류 수정
def apply_label_fixes(images, fixes, missing_policy="drop"):
    report = defaultdict(list)
    for fx in fixes.get("bbox_fixes", []):
        rec = images.get(fx["file_name"])
        if rec is None:
            report["bbox_fix_not_found"].append(fx["file_name"]); continue
        for a in rec["anns"]:
            if a["category_id"] == fx["category_id"] and [round(v) for v in a["bbox"]] == fx["wrong_bbox"]:
                a["bbox"] = [float(v) for v in fx["fixed_bbox"]]
                report["bbox_fixed"].append(fx["file_name"])
    for add in fixes.get("add_boxes", []):
        if add["file_name"] in images and sum(add["bbox"][2:]) > 0:
            images[add["file_name"]]["anns"].append(dict(category_id=int(add["category_id"]),
                                                         bbox=[float(v) for v in add["bbox"]]))
            report["box_added"].append(add["file_name"])
    # 파일명에 적힌 알약 코드와 실제 라벨을 비교해서 빠진 라벨을 다시 확인한다 (목록에 없는 새 오류도 잡힘)
    dropped = []
    for fn, rec in list(images.items()):
        have = {a["category_id"] for a in rec["anns"]}
        missing = [c for c in codes_in_file_name(fn) if c not in have]
        if missing:
            report["missing_label"].append(f"{fn} 빠짐:{missing}")
            if missing_policy == "drop":
                dropped.append(fn)
                del images[fn]
    # 이미지 밖으로 나간 박스는 이미지 안으로 잘라낸다
    for fn, rec in images.items():
        W, H = rec["width"], rec["height"]
        for a in rec["anns"]:
            x, y, w, h = a["bbox"]
            x1, y1, x2, y2 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
            if (x1, y1, x2, y2) != (x, y, x + w, y + h):
                report["bbox_clipped"].append(f"{fn} {a['bbox']}")
            a["bbox"] = [x1, y1, x2 - x1, y2 - y1]
        rec["anns"] = [a for a in rec["anns"] if a["bbox"][2] > 1 and a["bbox"][3] > 1]
    report["dropped_images"] = dropped
    return images, dict(report)


# ---------------------------------------------------------------- 4. YOLO 데이터셋
def _link_or_copy(src, dst):
    if os.path.islink(dst) and os.readlink(dst) != str(src):
        os.remove(dst)              # 다른 컴퓨터에서 만든 링크 → 다시 만든다
    if os.path.lexists(dst):
        return
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write_yolo_dataset(images, split, class_map, data_root, out_dir):
    out_dir = Path(out_dir)
    for part in ("train", "val"):
        (out_dir / "images" / part).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / part).mkdir(parents=True, exist_ok=True)
    n = defaultdict(int)
    for part in ("train", "val"):
        for fn in split[part]:
            if fn not in images:      # 제외된 이미지
                continue
            rec = images[fn]
            W, H = rec["width"], rec["height"]
            _link_or_copy(os.path.join(data_root, "train_images", fn), out_dir / "images" / part / fn)
            lines = []
            for a in rec["anns"]:
                x, y, w, h = a["bbox"]
                lines.append(f"{class_map.to_yolo(a['category_id'])} "
                             f"{(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
            (out_dir / "labels" / part / (Path(fn).stem + ".txt")).write_text("\n".join(lines) + "\n")
            n[part] += 1
    data_yaml = out_dir / "data.yaml"
    yaml.safe_dump(dict(path=str(out_dir.resolve()), train="images/train", val="images/val",
                        names=class_map.yolo_names()), open(data_yaml, "w"), allow_unicode=True, sort_keys=False)
    return data_yaml, dict(n)


def save_coco(images, files, path):
    """평가용 정답 파일(COCO 형식). files 에 있는 이미지만."""
    out = dict(images=[], annotations=[])
    k = 1
    for fn in files:
        if fn not in images:
            continue
        rec = images[fn]
        out["images"].append(dict(id=rec["id"], file_name=fn, width=rec["width"], height=rec["height"]))
        for a in rec["anns"]:
            out["annotations"].append(dict(id=k, image_id=rec["id"], category_id=a["category_id"], bbox=a["bbox"]))
            k += 1
    Path(path).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------- 전체 실행
def prepare(cfg):
    data_root, work = cfg["data_root"], Path(cfg["work_dir"])
    work.mkdir(parents=True, exist_ok=True)
    images, id_to_name = load_raw_annotations(data_root)
    n_raw = len(images)
    fixes = json.loads((REPO_ROOT / cfg["label_fixes"]).read_text(encoding="utf-8"))
    images, report = apply_label_fixes(images, fixes, cfg.get("missing_label_policy", "drop"))
    class_map = ClassMap.build_or_extend(id_to_name)
    split = make_or_load_split(images, REPO_ROOT / cfg["split_file"], cfg["val_ratio"], cfg["seed"])
    data_yaml, counts = write_yolo_dataset(images, split, class_map, data_root, work / "yolo")
    save_coco(images, split["val"], work / "val_gt.json")
    save_coco(images, split["train"], work / "train_gt.json")
    val_classes = {a["category_id"] for fn in split["val"] if fn in images for a in images[fn]["anns"]}
    summary = dict(raw_images=n_raw, used_images=len(images), train_images=counts.get("train", 0),
                   val_images=counts.get("val", 0), classes=len(class_map), val_classes=len(val_classes),
                   fixes={k: len(v) for k, v in report.items()}, data_yaml=str(data_yaml))
    (work / "prepare_report.json").write_text(json.dumps(dict(summary=summary, details=report),
                                                         ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(prepare(load_config()), ensure_ascii=False, indent=1))
