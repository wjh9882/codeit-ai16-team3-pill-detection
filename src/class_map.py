"""YOLO 클래스 번호(0, 1, 2...) ↔ 대회 category_id(1900, 16548...) 변환표.

⚠️ 제출 파일에는 반드시 대회 category_id 를 써야 해요. YOLO 번호를 그대로 쓰면 0점.
변환표는 configs/class_map.json 에 저장해서 팀 전체가 같은 순서를 쓴다.
새 클래스(외부 데이터 등)가 생기면 '맨 뒤에 추가'만 하고 기존 순서는 절대 바꾸지 않는다.
"""
import json
from pathlib import Path

from .utils import REPO_ROOT

DEFAULT_PATH = REPO_ROOT / "configs" / "class_map.json"


class ClassMap:
    def __init__(self, category_ids, names):
        self.category_ids = [int(c) for c in category_ids]
        self.names = list(names)
        self._to_yolo = {c: i for i, c in enumerate(self.category_ids)}

    def __len__(self):
        return len(self.category_ids)

    def to_yolo(self, category_id):
        return self._to_yolo[int(category_id)]

    def to_category(self, yolo_idx):
        return self.category_ids[int(yolo_idx)]

    def name_of(self, category_id):
        return self.names[self.to_yolo(category_id)]

    def yolo_names(self):
        """data.yaml 의 names 항목용 {0: '1900', ...} (YOLO 내부 이름은 category_id 문자열)"""
        return {i: str(c) for i, c in enumerate(self.category_ids)}

    def save(self, path=DEFAULT_PATH):
        data = [{"yolo_idx": i, "category_id": c, "name": n}
                for i, (c, n) in enumerate(zip(self.category_ids, self.names))]
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path=DEFAULT_PATH):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data = sorted(data, key=lambda d: d["yolo_idx"])
        return cls([d["category_id"] for d in data], [d["name"] for d in data])

    @classmethod
    def build_or_extend(cls, id_to_name, path=DEFAULT_PATH):
        """기존 변환표가 있으면 새 클래스만 뒤에 붙이고, 없으면 category_id 오름차순으로 새로 만든다."""
        path = Path(path)
        if path.exists():
            cm = cls.load(path)
            new = sorted(set(map(int, id_to_name)) - set(cm.category_ids))
            if new:
                cm = cls(cm.category_ids + new, cm.names + [id_to_name[c] for c in new])
                cm.save(path)
                print(f"[class_map] 새 클래스 {len(new)}개를 뒤에 추가했어요: {new}")
            return cm
        ids = sorted(map(int, id_to_name))
        cm = cls(ids, [id_to_name[c] for c in ids])
        cm.save(path)
        print(f"[class_map] 새 변환표를 만들었어요: {len(cm)}개 클래스 → {path}")
        return cm
