"""train / val 분할: '알약 조합' 단위로 나눈다.

왜? 같은 알약 조합을 카메라 각도만 바꿔(70°/75°/90°) 여러 번 찍은 사진이 있어서,
그냥 무작위로 나누면 거의 같은 사진이 train 과 val 에 동시에 들어가 val 점수가 부풀려진다.

규칙
- 같은 조합의 사진은 항상 같은 쪽에 둔다.
- 모든 클래스가 train 에 최소 한 번은 남도록 한다 (희귀 클래스 보호).
- 한 번 만든 분할은 splits/ 에 저장하고, 이후에는 항상 그 파일을 불러온다 → 팀 전체가 같은 val 사용.
"""
import json
import random
from collections import defaultdict
from pathlib import Path

from .utils import combo_key


def make_split(images, val_ratio=0.2, seed=42):
    combos = defaultdict(list)
    for fn in images:
        combos[combo_key(fn)].append(fn)
    combo_classes = {k: {a["category_id"] for fn in fns for a in images[fn]["anns"]} for k, fns in combos.items()}
    train_combos_per_class = defaultdict(int)
    for k, cs in combo_classes.items():
        for c in cs:
            train_combos_per_class[c] += 1
    keys = sorted(combos)
    random.Random(seed).shuffle(keys)
    target = val_ratio * len(images)
    val_keys, n_val = [], 0
    for k in keys:
        if n_val >= target:
            break
        if all(train_combos_per_class[c] > 1 for c in combo_classes[k]):   # 옮겨도 train 에 남는가
            val_keys.append(k)
            n_val += len(combos[k])
            for c in combo_classes[k]:
                train_combos_per_class[c] -= 1
    val_set = set(val_keys)
    split = dict(seed=seed, val_ratio=val_ratio,
                 train=sorted(fn for k in keys if k not in val_set for fn in combos[k]),
                 val=sorted(fn for k in val_keys for fn in combos[k]),
                 val_combos=sorted(val_keys))
    return split


def make_or_load_split(images, path, val_ratio=0.2, seed=42):
    path = Path(path)
    if path.exists():
        split = json.loads(path.read_text(encoding="utf-8"))
        # 분할 이후 새로 쓸 수 있게 된 이미지(라벨을 고친 이미지 등)는 같은 조합이 있는 쪽에 넣는다
        known = set(split["train"]) | set(split["val"])
        val_combos = set(split.get("val_combos", []))
        for fn in sorted(set(images) - known):
            split["val" if combo_key(fn) in val_combos else "train"].append(fn)
            print(f"[split] 분할 파일에 없던 이미지 추가: {fn}")
        print(f"[split] 저장된 분할을 불러왔어요: {path.name} (train {len(split['train'])} / val {len(split['val'])})")
        return split
    split = make_split(images, val_ratio, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[split] 새 분할을 만들었어요: {path.name} (train {len(split['train'])} / val {len(split['val'])})")
    return split
