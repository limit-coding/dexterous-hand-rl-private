#!/bin/zsh
set -u
cd "${0:A:h}" || exit 1

echo "=== GMH15 右手 · 一键 54mm 魔方握姿 ==="
echo "请确认灵巧手空手、电源和 USB 已接好（手指将回零并平滑走到握姿后锁定）。"
echo ""

.venv/bin/python scripts/apply_cube54_grasp.py --open
status=$?

echo ""
if [[ $status -eq 0 ]]; then
  echo "已完成！网页 http://127.0.0.1:8765/motors 已打开。"
  echo "  • 想缓慢松开：在网页点「✋ 松开」，或运行 .venv/bin/python scripts/apply_cube54_grasp.py --release"
  echo "  • 紧急停止：在网页按 空格 / Esc 或「■ 停止」"
  echo "  • 关闭整个服务：双击「停止灵巧手.command」"
else
  echo "执行未完成（退出码 $status），请查看上面的提示。"
fi
echo ""
read -r "?按回车关闭此终端窗口（不会取消当前的保持握持）…"
