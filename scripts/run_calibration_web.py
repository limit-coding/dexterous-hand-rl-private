#!/usr/bin/env python3
"""Local step-by-step web wizard for GMH15 tactile & kinematics calibration.

Starts a local HTTP server (default http://127.0.0.1:8788) and optionally opens
the browser so you can run each calibration step in order with one click.

Usage:
  .venv/bin/python scripts/run_calibration_web.py --open
"""
from __future__ import annotations

import argparse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
PYTHON_BIN = str(ROOT / ".venv" / "bin" / "python") if (ROOT / ".venv" / "bin" / "python").exists() else sys.executable
HAND_API_BASE = "http://127.0.0.1:8765"

STEPS: list[dict] = [
    {
        "id": "tactile_baseline",
        "order": 1,
        "title": "第 1 步：327 点触觉空载基线",
        "desc": "只读采集 30 帧无载触觉，标定零漂与噪声（不使能电机，请保持手部悬空不碰物体）。",
        "motion": False,
        "script": "scripts/calibrate_gmh15_tactile.py",
        "args": ["baseline", "--frames", "30"],
    },
    {
        "id": "tactile_poke_thumb",
        "order": 2,
        "title": "第 2a 步：点按标定 — 拇指指尖 (127 点)",
        "desc": "点击启动后，用小探头/手指稳定轻压拇指指尖垫约 4 秒。",
        "motion": False,
        "script": "scripts/calibrate_gmh15_tactile.py",
        "args": ["poke", "--finger", "thumb", "--zone", "tip_center", "--duration", "4.0", "--non-interactive"],
    },
    {
        "id": "tactile_poke_index",
        "order": 3,
        "title": "第 2b 步：点按标定 — 食指指尖 (50 点)",
        "desc": "点击启动后，轻压食指指尖垫约 4 秒。",
        "motion": False,
        "script": "scripts/calibrate_gmh15_tactile.py",
        "args": ["poke", "--finger", "index", "--zone", "tip_center", "--duration", "4.0", "--non-interactive"],
    },
    {
        "id": "tactile_poke_middle",
        "order": 4,
        "title": "第 2c 步：点按标定 — 中指指尖 (50 点)",
        "desc": "点击启动后，轻压中指指尖垫约 4 秒。",
        "motion": False,
        "script": "scripts/calibrate_gmh15_tactile.py",
        "args": ["poke", "--finger", "middle", "--zone", "tip_center", "--duration", "4.0", "--non-interactive"],
    },
    {
        "id": "tactile_poke_ring",
        "order": 5,
        "title": "第 2d 步：点按标定 — 无名指指尖 (50 点)",
        "desc": "点击启动后，轻压无名指指尖垫约 4 秒。",
        "motion": False,
        "script": "scripts/calibrate_gmh15_tactile.py",
        "args": ["poke", "--finger", "ring", "--zone", "tip_center", "--duration", "4.0", "--non-interactive"],
    },
    {
        "id": "tactile_poke_pinky",
        "order": 6,
        "title": "第 2e 步：点按标定 — 小指指尖 (50 点)",
        "desc": "点击启动后，轻压小指指尖垫约 4 秒。",
        "motion": False,
        "script": "scripts/calibrate_gmh15_tactile.py",
        "args": ["poke", "--finger", "pinky", "--zone", "tip_center", "--duration", "4.0", "--non-interactive"],
    },
    {
        "id": "tactile_poke_palm_neg",
        "order": 7,
        "title": "第 2f 步：负对照 — 轻压掌心",
        "desc": "点击启动后轻压掌心约 4 秒，确认掌压不会串扰到指尖垫。",
        "motion": False,
        "script": "scripts/calibrate_gmh15_tactile.py",
        "args": ["poke", "--finger", "palm_neg", "--zone", "neg_control", "--duration", "4.0", "--non-interactive"],
    },
    {
        "id": "kin_index",
        "order": 8,
        "title": "第 3 步：食指高段空载慢扫 (M1)",
        "desc": "需先在 8765 页面完成位置初始化！逐级慢扫食指 0→10000 counts，过流自动退回并在退出时失能。",
        "motion": True,
        "script": "scripts/calibrate_gmh15_kinematics.py",
        "args": ["--mode", "unloaded", "--motors", "1", "--step", "250", "--current-limit", "450"],
    },
    {
        "id": "kin_thumb_cmc",
        "order": 9,
        "title": "第 4 步：拇指 CMC 方向确认 (M5)",
        "desc": "单独慢扫拇指基轴 M5，观察/拍摄物理运动方向与正负号，退出自动失能。",
        "motion": True,
        "script": "scripts/calibrate_gmh15_kinematics.py",
        "args": ["--mode", "thumb_cmc", "--step", "250", "--current-limit", "450"],
    },
    {
        "id": "kin_all",
        "order": 10,
        "title": "第 5 步：全手 7 路空载慢扫（可选）",
        "desc": "逐一慢扫 7 个电机，生成完整耦合曲线与 MuJoCo DIP 偏差报告。",
        "motion": True,
        "script": "scripts/calibrate_gmh15_kinematics.py",
        "args": ["--mode", "unloaded", "--step", "500", "--current-limit", "450"],
    },
    {
        "id": "tactile_record",
        "order": 11,
        "title": "第 6 步：10 Hz 完整数据录制 (10 秒)",
        "desc": "只读录制 10 秒同步的 UnifiedFrame（含 327 点触觉与 15 关节），验证整条数据链路。",
        "motion": False,
        "script": "scripts/calibrate_gmh15_tactile.py",
        "args": ["record", "--hz", "10", "--duration", "10"],
    },
]
STEP_BY_ID = {s["id"]: s for s in STEPS}


class RunnerManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._active_step: str | None = None
        self._active_cmd: list[str] = []
        self._logs: deque[str] = deque(maxlen=400)
        self._step_states: dict[str, dict] = {
            s["id"]: {"status": "idle", "returncode": None, "updated_at": None}
            for s in STEPS
        }

    def build_command(self, step_id: str, side: str, dry_run: bool) -> list[str]:
        if step_id not in STEP_BY_ID:
            raise ValueError(f"Unknown step_id: {step_id}")
        if side not in ("right", "left"):
            raise ValueError(f"Invalid side: {side}")
        step = STEP_BY_ID[step_id]
        cmd = [PYTHON_BIN, str(ROOT / step["script"]), *step["args"], "--side", side]
        if dry_run:
            cmd.append("--dry-run")
        return cmd

    def start(self, step_id: str, side: str, dry_run: bool) -> dict:
        cmd = self.build_command(step_id, side, dry_run)
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return {"ok": False, "error": f"当前已有步骤在运行中: {self._active_step}"}
            self._logs.clear()
            self._logs.append(f"$ {' '.join(cmd)}")
            self._active_step = step_id
            self._active_cmd = cmd
            self._step_states[step_id] = {
                "status": "running",
                "returncode": None,
                "updated_at": time.time(),
            }
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            proc = self._proc

        t = threading.Thread(target=self._watch, args=(step_id, proc), daemon=True)
        t.start()
        return {"ok": True, "step_id": step_id, "cmd": cmd}

    def _watch(self, step_id: str, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            with self._lock:
                self._logs.append(line.rstrip("\n"))
        rc = proc.wait()
        with self._lock:
            self._step_states[step_id] = {
                "status": "done" if rc == 0 else ("stopped" if rc in (130, -2, -15) else "failed"),
                "returncode": rc,
                "updated_at": time.time(),
            }
            if self._proc is proc:
                self._proc = None
                self._active_step = None
            self._logs.append(f"[退出码: {rc}]")

    def stop(self) -> dict:
        with self._lock:
            proc = self._proc
            step_id = self._active_step
        if proc is None or proc.poll() is not None:
            return {"ok": True, "message": "当前没有运行中的步骤"}
        try:
            proc.send_signal(signal.SIGINT)
            with self._lock:
                self._logs.append("[已发送 SIGINT，等待脚本安全失能并退出...]")
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        return {"ok": True, "stopped_step": step_id}

    def status(self) -> dict:
        with self._lock:
            running = self._proc is not None and self._proc.poll() is None
            return {
                "running": running,
                "active_step": self._active_step if running else None,
                "active_cmd": self._active_cmd if running else [],
                "steps": dict(self._step_states),
                "logs": list(self._logs),
            }


def probe_hand_server(side: str) -> dict:
    try:
        with urllib.request.urlopen(f"{HAND_API_BASE}/api/state", timeout=0.6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        hand = (data.get("hands") or {}).get(side) or {}
        teleop = (data.get("teleop") or {}).get(side) or {}
        return {
            "online": True,
            "connected": bool(hand.get("connected")),
            "sn": hand.get("sn"),
            "motor_enabled": bool(hand.get("motor_enabled")),
            "initialized": teleop.get("last_init_result") == 1,
            "sample_hz": hand.get("sample_hz"),
        }
    except Exception:
        return {"online": False, "connected": False, "sn": None, "motor_enabled": False, "initialized": False}


HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GMH15 标定控制台</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --muted:#94a3b8; --text:#f8fafc; --ok:#22c55e; --warn:#f59e0b; --err:#ef4444; --pri:#3b82f6; --border:#334155; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Helvetica Neue",sans-serif; background:var(--bg); color:var(--text); }
  .wrap { max-width:980px; margin:0 auto; padding:20px; }
  header { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; padding:16px 20px; background:var(--card); border:1px solid var(--border); border-radius:12px; margin-bottom:16px; }
  h1 { margin:0; font-size:20px; }
  .controls { display:flex; flex-wrap:wrap; align-items:center; gap:10px; }
  select, button { font-size:14px; border-radius:8px; border:1px solid var(--border); padding:8px 12px; cursor:pointer; }
  select { background:#0b1220; color:var(--text); }
  .btn-run { background:var(--pri); color:#fff; border-color:var(--pri); font-weight:600; }
  .btn-run:disabled { opacity:.45; cursor:not-allowed; }
  .btn-stop { background:var(--err); color:#fff; border-color:var(--err); font-weight:700; }
  .banner { padding:10px 14px; border-radius:10px; margin-bottom:16px; font-size:13px; display:flex; justify-content:space-between; align-items:center; gap:12px; border:1px solid var(--border); background:#111c33; }
  .banner.live { background:#3b1818; border-color:#7f1d1d; color:#fecaca; }
  .pill { display:inline-block; padding:2px 8px; border-radius:999px; font-size:12px; font-weight:600; }
  .pill.idle { background:#334155; color:#cbd5e1; }
  .pill.running { background:#1d4ed8; color:#dbeafe; }
  .pill.done { background:#15803d; color:#dcfce7; }
  .pill.failed, .pill.stopped { background:#991b1b; color:#fee2e2; }
  .pill.motion { background:#78350f; color:#fef3c7; }
  .grid { display:grid; grid-template-columns:1fr; gap:10px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; display:flex; align-items:center; justify-content:space-between; gap:14px; }
  .card.active { border-color:var(--pri); box-shadow:0 0 0 1px var(--pri); }
  .meta h3 { margin:0 0 4px 0; font-size:15px; display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
  .meta p { margin:0; font-size:13px; color:var(--muted); }
  .logbox { margin-top:16px; background:#020617; border:1px solid var(--border); border-radius:10px; padding:12px; }
  .logbox h2 { margin:0 0 8px 0; font-size:14px; color:var(--muted); display:flex; justify-content:space-between; }
  pre { margin:0; max-height:280px; overflow:auto; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:12px; line-height:1.45; color:#e2e8f0; white-space:pre-wrap; word-break:break-word; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>GMH15 标定控制台（按顺序点击即可）</h1>
    <div class="controls">
      <select id="side">
        <option value="right" selected>右手 (right)</option>
        <option value="left">左手 (left)</option>
      </select>
      <select id="mode">
        <option value="dry" selected>模拟演练 (Dry-Run)</option>
        <option value="live">真机实测 (Live 8765)</option>
      </select>
      <button class="btn-stop" id="stopBtn" onclick="stopRun()">紧急停止</button>
    </div>
  </header>

  <div id="banner" class="banner">
    <span id="modeText">当前为【模拟演练】模式：不会连接真机或发送电机指令，可先点一遍熟悉流程。</span>
    <span id="hwStatus">8765 服务：检测中...</span>
  </div>

  <div id="steps" class="grid"></div>

  <div class="logbox">
    <h2><span>实时输出日志</span><span id="runTag">空闲</span></h2>
    <pre id="logs">点击上方任意步骤的「启动」开始...</pre>
  </div>
</div>

<script>
const STEPS = __STEPS_JSON__;
const STATUS_LABEL = { idle:'未开始', running:'运行中...', done:'已完成', failed:'失败', stopped:'已中止' };

function renderSteps(state) {
  const box = document.getElementById('steps');
  const running = state && state.running;
  const active = state && state.active_step;
  box.innerHTML = STEPS.map(s => {
    const st = (state && state.steps && state.steps[s.id]) ? state.steps[s.id].status : 'idle';
    const motionBadge = s.motion ? '<span class="pill motion">会动电机</span>' : '';
    return `
      <div class="card ${active === s.id ? 'active' : ''}">
        <div class="meta">
          <h3>${s.title} <span class="pill ${st}">${STATUS_LABEL[st] || st}</span> ${motionBadge}</h3>
          <p>${s.desc}</p>
        </div>
        <button class="btn-run" ${running ? 'disabled' : ''} onclick="startStep('${s.id}')">启动</button>
      </div>`;
  }).join('');
}

function updateBanner() {
  const mode = document.getElementById('mode').value;
  const b = document.getElementById('banner');
  const t = document.getElementById('modeText');
  if (mode === 'live') {
    b.className = 'banner live';
    t.textContent = '⚠️ 当前为【真机实测】模式：第 3–5 步会驱动真实电机，请确保已初始化且周围无障碍！';
  } else {
    b.className = 'banner';
    t.textContent = '当前为【模拟演练】模式：不会连接真机或发送电机指令，可先点一遍熟悉流程。';
  }
}

async function startStep(stepId) {
  const side = document.getElementById('side').value;
  const dryRun = document.getElementById('mode').value === 'dry';
  const step = STEPS.find(s => s.id === stepId);
  if (!dryRun && step && step.motion) {
    if (!confirm(`确认在真机（${side}）执行「${step.title}」？\n请确保已完成位置初始化，手部周围安全。`)) return;
  }
  const r = await fetch('/api/start', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ step_id: stepId, side, dry_run: dryRun })
  });
  const data = await r.json();
  if (!data.ok) alert(data.error || '启动失败');
  poll();
}

async function stopRun() {
  await fetch('/api/stop', { method: 'POST' });
  poll();
}

async function poll() {
  try {
    const side = document.getElementById('side').value;
    const r = await fetch(`/api/status?side=${encodeURIComponent(side)}`);
    const data = await r.json();
    renderSteps(data);
    document.getElementById('runTag').textContent = data.running ? `运行中: ${data.active_step}` : '空闲';
    const pre = document.getElementById('logs');
    if (data.logs && data.logs.length) {
      pre.textContent = data.logs.join('\n');
      pre.scrollTop = pre.scrollHeight;
    }
    const hw = data.hand_server || {};
    document.getElementById('hwStatus').textContent = hw.online
      ? `8765 在线 | 连接:${hw.connected ? '是' : '否'} | 初始化:${hw.initialized ? '已就绪' : '未完成'} | 电机:${hw.motor_enabled ? '使能' : '失能'}`
      : '8765 服务：未连接（真机前请先启动灵巧手服务）';
  } catch (e) {}
}

document.getElementById('mode').addEventListener('change', updateBanner);
document.getElementById('side').addEventListener('change', poll);
updateBanner();
renderSteps(null);
poll();
setInterval(poll, 500);
</script>
</body>
</html>
"""


def make_handler(manager: RunnerManager):
    html_bytes = HTML_PAGE.replace("__STEPS_JSON__", json.dumps(STEPS, ensure_ascii=False)).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict, code: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/" or self.path.startswith("/?"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            if self.path.startswith("/api/status"):
                side = "left" if "side=left" in self.path else "right"
                payload = manager.status()
                payload["hand_server"] = probe_hand_server(side)
                self._send_json(payload)
                return
            self._send_json({"error": "not found"}, code=404)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8") or "{}")
            except json.JSONDecodeError:
                self._send_json({"ok": False, "error": "invalid json"}, code=400)
                return

            if self.path == "/api/start":
                try:
                    res = manager.start(
                        step_id=str(body.get("step_id", "")),
                        side=str(body.get("side", "right")),
                        dry_run=bool(body.get("dry_run", True)),
                    )
                    self._send_json(res, code=200 if res.get("ok") else 409)
                except ValueError as exc:
                    self._send_json({"ok": False, "error": str(exc)}, code=400)
                return

            if self.path == "/api/stop":
                self._send_json(manager.stop())
                return

            self._send_json({"error": "not found"}, code=404)

    return Handler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GMH15 标定控制台 Web 界面")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8788)
    ap.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    args = ap.parse_args(argv)

    manager = RunnerManager()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(manager))
    url = f"http://{args.host}:{args.port}/"
    print(f"GMH15 标定控制台已启动: {url}", flush=True)
    if args.open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        manager.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
