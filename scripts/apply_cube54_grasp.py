#!/usr/bin/env python3
"""One-click GMH15 right-hand 54mm cube grasp launcher.

Reads config/gmh15_right_cube54_grasp.json, ensures the local motor server is
running, initializes (clearing recoverable warnings), steps smoothly in 500-count
increments to the configured 7-motor pose, and locks server-side hold.

Examples:
  .venv/bin/python scripts/apply_cube54_grasp.py            # init + smooth move + hold
  .venv/bin/python scripts/apply_cube54_grasp.py --open     # also open /motors in browser
  .venv/bin/python scripts/apply_cube54_grasp.py --release  # slowly open to 0 and disable
  .venv/bin/python scripts/apply_cube54_grasp.py --stop     # emergency stop (disable now)
  .venv/bin/python scripts/apply_cube54_grasp.py --record   # save current live 7 counts to JSON
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / 'config/gmh15_right_cube54_grasp.json'
EXPECTED_ORDER = ['index', 'middle', 'ring', 'little', 'thumb CMC', 'thumb MCP', 'thumb IP']
URL = 'http://127.0.0.1:8765'

sys.path.insert(0, str(ROOT))
from hand_client import Hand  # noqa: E402


def server_state():
    try:
        with urllib.request.urlopen(URL + '/api/state', timeout=1.5) as resp:
            return json.load(resp)
    except Exception:
        return None


def ensure_server():
    data = server_state()
    if data and data.get('hands', {}).get('right', {}).get('connected'):
        print('检测到本地灵巧手服务已在运行，直接复用。', flush=True)
        return

    # Ensure OrbStack / Docker is ready before spawning run_mac_hand.py
    if subprocess.run(['docker', 'info'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0:
        print('正在启动 OrbStack…', flush=True)
        subprocess.run(['open', '-a', 'OrbStack'], check=False)
        for _ in range(45):
            if subprocess.run(['docker', 'info'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
                break
            time.sleep(1)
        else:
            raise SystemExit('OrbStack 未就绪，请先打开 OrbStack 后重试。')

    log_dir = ROOT / 'runs/mac_driver'
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d-%H%M%S')
    log_path = log_dir / f'server-grasp-{stamp}.log'
    print(f'正在启动本地电机控制服务…（日志：{log_path}）', flush=True)

    # Start detached so server-side hold survives after this script exits.
    with log_path.open('wb') as log_fh:
        subprocess.Popen(
            [str(ROOT / '.venv/bin/python'), str(ROOT / 'scripts/run_mac_hand.py'),
             '--motor-only', '--no-render', '--allow-motion'],
            cwd=str(ROOT),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    for _ in range(45):
        data = server_state()
        h = (data or {}).get('hands', {}).get('right', {})
        if h.get('connected') and h.get('age_ms', 9999) < 600:
            print(f'服务已就绪：{URL}/motors（设备 {h.get("sn")}）', flush=True)
            return
        time.sleep(0.5)

    tail = log_path.read_text(encoding='utf-8', errors='replace').splitlines()[-10:]
    raise SystemExit('服务未连上灵巧手，请检查 USB 和电源。最近日志：\n' + '\n'.join(tail))


def load_pose(path: Path, motor_hi):
    pose = json.loads(path.read_text(encoding='utf-8'))
    if pose.get('side') != 'right' or pose.get('motor_order') != EXPECTED_ORDER:
        raise SystemExit(f'配置文件手型或电机顺序不匹配：{path}')
    counts = pose.get('motor_counts')
    if not isinstance(counts, list) or len(counts) != 7:
        raise SystemExit(f'motor_counts 必须是 7 个整数：{path}')
    for i, (v, hi) in enumerate(zip(counts, motor_hi), start=1):
        if isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= hi:
            raise SystemExit(f'电机 {i} 目标 {v} 超出安全上限 [0, {hi}]')
    return pose, counts


def wait_disarmed(hand: Hand, timeout=12.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        h, t = hand.state()
        if not t.get('active') and not h.get('motor_enabled'):
            return h, t
        time.sleep(0.15)
    raise RuntimeError(f'等待失能超时：teleop={t}')


def record_current_pose(hand: Hand, config_path: Path):
    h, _ = hand.state()
    pos = h.get('motor_positions')
    if not h.get('connected') or not pos or len(pos) != 7:
        raise SystemExit('未读取到有效的 7 路电机位置反馈。')
    pose = json.loads(config_path.read_text(encoding='utf-8'))
    pose['motor_counts'] = [int(v) for v in pos]
    if h.get('joints_degrees'):
        pose['real_measured_joints_deg'] = [round(float(x), 1) for x in h['joints_degrees']]
    pose['real_tuning_note'] = f'Recorded from live hand {h.get("sn")} at {time.strftime("%Y-%m-%d %H:%M:%S")}'
    config_path.write_text(json.dumps(pose, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'已将当前实测 7 路计数 {pose["motor_counts"]} 写入 {config_path}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', type=Path, default=DEFAULT_CONFIG, help='握姿 JSON 路径')
    ap.add_argument('--step', type=int, default=500, help='每步单路最大移动计数（默认 500）')
    ap.add_argument('--init', action='store_true', help='强制重新执行位置初始化')
    ap.add_argument('--open', action='store_true', help='完成后在浏览器打开 /motors 页面')
    ap.add_argument('--release', action='store_true', help='缓慢松开至 0 并失能')
    ap.add_argument('--stop', action='store_true', help='立即急停失能')
    ap.add_argument('--record', action='store_true', help='读取当前真机 7 路计数并保存回配置文件')
    args = ap.parse_args()

    if args.step <= 0 or args.step > 2000:
        raise SystemExit('--step 必须在 1..2000 之间')

    if args.stop or args.release or args.record:
        if not server_state():
            raise SystemExit('本地灵巧手服务未运行。')
        hand = Hand('right')
        if args.record:
            record_current_pose(hand, args.config)
            return
        if args.stop:
            print('发送急停：', hand.post(dict(action='stop')), flush=True)
            wait_disarmed(hand, timeout=5.0)
            print('已确认失能。', flush=True)
            return
        if args.release:
            print('发送缓慢松开…', flush=True)
            r = hand.post(dict(action='release', control_enabled=True))
            if not r.get('accepted'):
                raise SystemExit(f'松开请求被拒绝：{r}')
            wait_disarmed(hand, timeout=15.0)
            print('已缓慢松开并确认失能。', flush=True)
            return

    ensure_server()
    with urllib.request.urlopen(URL + '/api/teleop/config', timeout=2) as resp:
        cfg = json.load(resp)
    pose, goal = load_pose(args.config, cfg.get('motor_hi', [10000, 10000, 10000, 10000, 10000, 7200, 7700]))
    print(f'目标握姿（{pose.get("name", args.config.name)}）：{goal}', flush=True)

    hand = Hand('right')
    h, t = hand.state()

    # If another hold/session is active, release smoothly first.
    if t.get('holding') or t.get('releasing'):
        print('检测到当前正在保持握持，先缓慢松开…', flush=True)
        hand.post(dict(action='release', control_enabled=True))
        h, t = wait_disarmed(hand, timeout=15.0)
    elif t.get('active') or h.get('motor_enabled'):
        raise SystemExit(f'另一控制会话正在占用右手（owner={t.get("owner")}），请先停止后再运行。')

    diag = h.get('device_diagnostics', {})
    need_init = (
        args.init
        or t.get('last_init_result') != 1
        or bool(diag.get('faults'))
        or diag.get('hand_status') != 1
    )
    if need_init:
        print('执行空手位置初始化（自动清除可恢复软告警，约 2 秒）…', flush=True)
        init_diag = hand.initialize()
        print('位置初始化通过：', init_diag, flush=True)
        time.sleep(0.4)

    seq = int(time.time() * 1000)

    def send_counts(counts):
        nonlocal seq
        seq += 1
        r = hand.post(dict(action='motor_target', control_enabled=True, sequence=seq, motor_counts=counts))
        if not r.get('accepted'):
            raise RuntimeError(f'motor_target 被拒绝：{r}')

    held = False
    try:
        hand.arm(raw_motor=True)
        print('已使能（原始电机模式），开始平滑逼近握姿…', flush=True)
        for step_idx in range(1, 40):
            h, t = hand.check_active()
            actual = list(h['motor_positions'])
            delta = [g - a for g, a in zip(goal, actual)]
            max_d = max(abs(d) for d in delta)
            if max_d <= 50:
                break
            frac = float(args.step) / max(float(args.step), float(max_d))
            nxt = goal[:] if max_d <= args.step else [int(round(a + d * frac)) for a, d in zip(actual, delta)]
            send_counts(nxt)
            t0 = time.monotonic()
            while time.monotonic() - t0 < 1.5:
                time.sleep(0.1)
                h, t = hand.check_active()
                if max(abs(p - n) for p, n in zip(h['motor_positions'], nxt)) <= 80:
                    break
            print(f'  步 {step_idx:2d}: 位置={h["motor_positions"]} 电流={h.get("motor_current")}', flush=True)
            if nxt == goal:
                break

        send_counts(goal)
        time.sleep(0.8)

        r = hand.post(dict(action='hold', control_enabled=True))
        if not r.get('accepted'):
            raise RuntimeError(f'保持握持请求被拒绝：{r}')
        for _ in range(30):
            time.sleep(0.1)
            h, t = hand.check_active()
            if t.get('holding'):
                held = True
                break
        if not held:
            raise RuntimeError(f'未确认进入保持握持：{t}')

        # Detach heartbeat and confirm server holds past 600ms watchdog
        hand._hb_stop.set()
        time.sleep(1.2)
        h, t = hand.state()
        if not (t.get('active') and t.get('holding') and h.get('motor_enabled')):
            raise RuntimeError(f'保持握持校验失败：{t}')

        print('\n已进入「保持握持」锁定！可以直接放魔方：', flush=True)
        print(f'  目标计数：{goal}', flush=True)
        print(f'  实测计数：{h["motor_positions"]}', flush=True)
        print(f'  实测电流：{h.get("motor_current")}', flush=True)
        print(f'  关节角度：{[round(x, 1) for x in h.get("joints_degrees", [])]}', flush=True)
        print(f'  剩余保持：{t.get("hold_remaining_s")} 秒（期间可随时在网页点「✋ 松开」或「■ 停止」）', flush=True)
        if args.open:
            subprocess.run(['open', URL + '/motors'], check=False)
    except Exception:
        if not held:
            try:
                hand.stop()
            except Exception:
                pass
        raise


if __name__ == '__main__':
    main()
