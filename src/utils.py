"""공통 유틸: 설정 불러오기, 데이터 폴더 찾기, seed 고정."""
import glob
import os
import random
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(path="configs/base.yaml"):
    """설정 파일을 읽는다. 상대 경로는 저장소 루트 기준."""
    p = Path(path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    with open(p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["data_root"] = str(find_data_root(cfg.get("data_root", "auto")))
    # 전처리 결과 폴더. Colab 에서는 빠른 로컬 디스크(/content/work)를 쓰도록 환경변수로 바꿀 수 있다
    cfg["work_dir"] = str(_abs(os.environ.get("PILL_WORK_DIR") or cfg.get("work_dir", "work")))
    return cfg


def _abs(p):
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def _is_data_root(p):
    p = Path(p)
    return (p / "train_annotations").is_dir() and (p / "train_images").is_dir()


def find_data_root(value="auto"):
    """train_images / train_annotations / test_images 가 있는 폴더를 찾는다.

    순서: 설정값 → 환경변수 PILL_DATA_ROOT → 저장소 위 폴더 → Kaggle → Colab
    """
    candidates = []
    if value and value != "auto":
        candidates.append(_abs(value))
    if os.environ.get("PILL_DATA_ROOT"):
        candidates.append(Path(os.environ["PILL_DATA_ROOT"]))
    candidates += [REPO_ROOT.parent, REPO_ROOT / "data"]
    candidates += [Path(p) for p in glob.glob("/kaggle/input/*")]
    candidates += [Path(p) for p in glob.glob("/kaggle/input/*/*")]
    candidates += [Path("/content/data"), Path("/content/pill_project"),
                   Path("/content/drive/MyDrive/pill_project")]
    for c in candidates:
        if _is_data_root(c):
            return c.resolve()
    raise FileNotFoundError(
        "데이터 폴더를 찾지 못했어요. configs/base.yaml 의 data_root 를 직접 지정하거나 "
        "환경변수 PILL_DATA_ROOT 를 설정해 주세요.\n찾아본 곳: " + ", ".join(map(str, candidates)))


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def combo_key(file_name):
    """파일명에서 '알약 조합' 부분만 꺼낸다.

    K-003351-013900-036637_0_2_0_2_70_000_200.png → K-003351-013900-036637
    같은 조합을 각도만 바꿔 찍은 사진은 같은 key 를 가진다.
    """
    return Path(file_name).name.split("_")[0]


def codes_in_file_name(file_name):
    """파일명에 적힌 알약 코드 목록 → category_id(int) 목록."""
    return [int(c) for c in combo_key(file_name).split("-")[1:]]
