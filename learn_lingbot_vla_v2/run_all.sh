#!/usr/bin/env bash
# 一键跑通 TinyVLA2（对应 LingBot-VLA v2）
#   ./run_all.sh            # 完整（约 15 分钟）
#   ./run_all.sh --quick    # 快速（约 2 分钟）
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-/home/zjh/miniforge3/envs/lingbot-debug/bin/python}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}

if [[ "${1:-}" == "--quick" ]]; then STEPS=40; LOG=20; else STEPS=600; LOG=100; fi

echo "########################################################"
echo "# 1/3  维度自检 + v1→v2 差异对照"
echo "########################################################"
"$PY" -m tinyvla2.verify_dims --show-diff

echo
echo "########################################################"
echo "# 2/3  训练（MoE + AdaRMSNorm + woclip 归一化）"
echo "########################################################"
"$PY" -m tinyvla2.train --steps "$STEPS" --log-every "$LOG" --out runs/main

echo
echo "########################################################"
echo "# 3/3  摘要"
echo "########################################################"
"$PY" - <<'PYEOF'
import json, pathlib
d = json.loads(pathlib.Path("runs/main/summary.json").read_text())
print(json.dumps(d, indent=2, ensure_ascii=False))
PYEOF
echo
echo "完成。对照 README 第 3 节看 v2 的四个实质变化。"
