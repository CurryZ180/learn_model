#!/usr/bin/env bash
# 一键跑通全部检查与训练。用法：
#   ./run_all.sh              # 完整流程（约 20 分钟）
#   ./run_all.sh --quick      # 快速版（约 3 分钟）
set -euo pipefail

cd "$(dirname "$0")"
PY="${PY:-/home/zjh/miniforge3/envs/lingbot-debug/bin/python}"

QUICK=0
[[ "${1:-}" == "--quick" ]] && QUICK=1

if [[ $QUICK -eq 1 ]]; then
  STEPS=40;  OC_STEPS=40;  LOG_EVERY=20
else
  STEPS=1200; OC_STEPS=100; LOG_EVERY=100
fi

echo "############################################################"
echo "# 1/4  维度契约自检（证明与上游 LingBot-VLA shape 一致）"
echo "############################################################"
"$PY" -m tinyvla.verify_dims

echo
echo "############################################################"
echo "# 2/4  实现正确性检查（三级 overfit 判据）"
echo "############################################################"
"$PY" -m tinyvla.overfit_check --steps "$OC_STEPS"

echo
echo "############################################################"
echo "# 3/4  训练"
echo "############################################################"
"$PY" -m tinyvla.train --steps "$STEPS" --lr 3e-3 --log-every "$LOG_EVERY" --out runs/main

echo
echo "############################################################"
echo "# 4/4  结果摘要"
echo "############################################################"
"$PY" - <<'EOF'
import json, pathlib
p = pathlib.Path("runs/main/summary.json")
d = json.loads(p.read_text())
print(json.dumps(d, indent=2, ensure_ascii=False))
print()
print(f"loss 曲线: {pathlib.Path('runs/main/loss.jsonl')}")
print(f"检查点   : {pathlib.Path('runs/main/tinyvla.pt')}")
EOF

echo
echo "全部完成。接下来读 README.md 第 7 节「踩坑记录」对照理解。"
