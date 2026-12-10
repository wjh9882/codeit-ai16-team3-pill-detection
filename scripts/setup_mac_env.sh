#!/bin/bash
# ==========================================================
# 맥(Apple Silicon) 로컬 학습 환경 만들기
#   사용법 (pill-detection 폴더에서):  bash scripts/setup_mac_env.sh
#   한 번만 실행하면 돼요. 5~10분 걸려요.
# ==========================================================
set -e
ENV_NAME="pill"
cd "$(dirname "$0")/.."

echo "▶ 1/4  conda 찾기"
CONDA_BIN=""
for c in "$(command -v conda 2>/dev/null)" "$HOME/anaconda3/bin/conda" "$HOME/miniconda3/bin/conda" \
         "/opt/anaconda3/bin/conda" "/opt/miniconda3/bin/conda" "/opt/homebrew/anaconda3/bin/conda" \
         "/opt/homebrew/Caskroom/miniconda/base/bin/conda"; do
  if [ -n "$c" ] && [ -x "$c" ]; then CONDA_BIN="$c"; break; fi
done

if [ -n "$CONDA_BIN" ]; then
  echo "   conda 사용: $CONDA_BIN"
  eval "$("$CONDA_BIN" shell.bash hook)"
  if conda env list | grep -q "^$ENV_NAME "; then
    echo "   '$ENV_NAME' 환경이 이미 있어요. 그대로 씁니다."
  else
    echo "▶ 2/4  가상환경 만들기 ($ENV_NAME, Python 3.11)"
    conda create -y -n "$ENV_NAME" python=3.11
  fi
  conda activate "$ENV_NAME"
else
  echo "   conda 가 없어서 python venv 를 씁니다."
  PY=$(command -v python3.11 || command -v python3.12 || command -v python3)
  echo "▶ 2/4  가상환경 만들기 (.venv, $($PY --version))"
  "$PY" -m venv .venv
  source .venv/bin/activate
fi

echo "▶ 3/4  패키지 설치 (requirements.txt + 노트북 커널)"
python -m pip install -q --upgrade pip
python -m pip install -q -r requirements.txt ipykernel

echo "▶ 4/4  VS Code 에서 고를 수 있게 노트북 커널 등록"
python -m ipykernel install --user --name "$ENV_NAME" --display-name "Python (pill)"

echo ""
echo "===== 확인 ====="
python - <<'PY'
import sys, torch, ultralytics
print("Python      :", sys.version.split()[0])
print("torch       :", torch.__version__)
print("ultralytics :", ultralytics.__version__)
print("MPS(맥 GPU) :", "✅ 사용 가능" if torch.backends.mps.is_available() else "❌ 사용 불가 (CPU 로 돌아요)")
PY
echo ""
echo "✅ 끝! VS Code 에서 노트북 오른쪽 위 커널 선택 → 'Python (pill)' 을 고르세요."
