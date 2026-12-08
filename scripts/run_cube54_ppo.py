#!/usr/bin/env python3
"""Run the frozen GMH15 cube-turning PPO loop on the empty right hand."""
import argparse
from collections import deque
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

import numpy as np
import torch

root = Path(__file__).resolve().parents[1]
base = root / 'simtoolreal_runs/palm_tag_ppo/continuous_hand'
rounds = base / '持续实验'
sys.path[:0] = [str(root), str(base)]
import hand_client
from bare_hand_teleop.drivers import GMH15HttpDriver
from residual_ppo import LIMIT, MOTORS, Policy, features

URL = 'http://127.0.0.1:18765'
SERIAL = 'H15R49G00039'
FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')
EXPECTED = '44cb393783e98e7e278b73965a45a2cc9b8cca01b92359cbff85898c41fbf12d'
EMPTY_CAPS = np.asarray([2000, 2000, 2000, 2000, 800, 1200, 1200])
# Steady PPO count range and its device-specific rehearsal range, in motor order.
SIM_GRASP_RANGE = np.asarray([[0, 100], [0, 850], [4200, 7800], [7600, 8500],
                              [9850, 9963], [2400, 5600], [7500, 7700]])
REAL_GRASP_RANGE = np.asarray([[1900, 1999], [1800, 2099], [1850, 3200], [4900, 5475],
                               [6900, 7000], [0, 600], [3200, 3384]])


class CubeSpinPolicy:
    def __init__(self):
        path = rounds / '第十八轮/fusion_spawnppo18_iter12.pt'
        if hashlib.sha256(path.read_bytes()).hexdigest() != EXPECTED:
            raise RuntimeError('PPO 权重摘要不匹配')
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint['iteration'] != 12:
            raise RuntimeError('PPO 迭代号错误')
        self.model = Policy().eval()
        self.model.load_state_dict(checkpoint['model'])
        validation = json.loads((rounds / '第十八轮/fusion_spawnppo18_618734.json').read_text())
        self.params = np.asarray(json.loads((base / 'run/rhythm_a7.json').read_text())[0]['params'], dtype=np.float32)
        self.params[7:9] += validation['frozen_entry']
        self.warp, self.warp_center = validation['warp']
        library = json.loads((rounds / '第八轮/entry_library8.json').read_text())
        self.weights = np.asarray(library['weights'][1], dtype=np.float32)
        self.tables = [np.asarray(t, dtype=np.float32) for t in json.loads(
            (rounds / '第十一轮/motor_counts11.json').read_text())['tables']]
        with np.load(base / 'rhythm.npz') as z:
            self.gait, self.start = z['gait'], z['start']
        self.center = self.gait.mean(axis=0)
        self.reset()

    def reset(self):
        self.phase = np.float32(self.params[8])
        self.tick = 0
        self.last = torch.zeros((1, 3))
        self.history = deque(maxlen=11)

    def start_steady(self):
        self.reset()
        self.tick = 210
        onset = math.ceil(float(self.params[7]) / .02)
        self.phase += np.float32((self.tick - onset) * .02 * self.params[0])

    def lookup(self, values, inverse=False):
        source, dest = (1, 0) if inverse else (0, 1)
        return np.asarray([np.interp(v, t[:, source], t[:, dest])
                           for v, t in zip(values, self.tables, strict=True)], dtype=np.float32)

    def wave(self, phase, channel):
        sample = (phase % 1) * len(self.gait)
        index = int(sample)
        fraction = sample - index
        return self.gait[index, channel] + fraction * (
            self.gait[(index + 1) % len(self.gait), channel] - self.gait[index, channel])

    def reference(self, frames):
        frequency, amplitude, ring_bias, thumb_bias, pinky_bias, thumb_phase, tracking, onset, _ = self.params
        t = self.tick * .02
        phase = self.phase
        if t > 3.4:
            phase += min(1., (t - 3.4) / .8) * self.warp * np.sin(
                4 * np.pi * (phase % 1 - self.warp_center))
        wave = np.asarray([self.wave(phase + (thumb_phase if i == 5 else 0), i)
                           for i in range(7)], dtype=np.float32)
        target = self.center + amplitude * (wave - self.center)
        target[[2, 5, 3]] += [ring_bias, thumb_bias, pinky_bias]
        error = (frames[-1, 7:14] - frames[-1, :7]) * .5
        target += tracking * np.clip(error, -.09, .09)
        blend = np.clip((t - onset) / .4, 0, 1)
        start = self.start[min(self.tick + 1, len(self.start) - 1)]
        target = np.clip(start + blend * (target - start), 0, 1)
        if t >= onset + .4:
            step = .02 * frequency
            phase_thumb = phase + thumb_phase
            ring_closing = self.wave(phase + step, 2) > wave[2]
            thumb_closing = self.wave(phase_thumb + step, 5) > wave[5]
            force = np.expm1(frames[-1, -5:])
            if not ring_closing and thumb_closing:
                delay = amplitude * (self.wave(phase - step * 1.5, 2) - wave[2])
                target[2] += np.clip(delay, 0, .045) * np.clip(1 - force[0] / .25, 0, 1)
            if not thumb_closing and ring_closing:
                delay = amplitude * (self.wave(phase_thumb - step * 1.5, 5) - wave[5])
                target[5] += np.clip(delay, 0, .045) * np.clip(1 - force[3] / .25, 0, 1)
            target = np.clip(target, 0, 1)
        if 0 < t < 3.2:
            first = np.sin(np.pi * t / 1.5) ** 2 if t < 1.5 else 0.
            second = np.sin(np.pi * (t - 1.) / 2.2) ** 2 if t > 1. else 0.
            residual = first * self.weights[:3] + second * self.weights[3:6]
            force = np.expm1(frames[[0, 1, 3], -5:]).mean(axis=0)[[3, 0]]
            gate = np.clip(1 - np.abs(error[[2, 5]]) / .09, 0, 1)
            residual[1:] += max(first, second) * self.weights[6:] * np.clip(1 - force / 2, -1, 1) * gate
            target[[1, 2, 5]] = np.clip(target[[1, 2, 5]] + np.clip(residual, -.1, .1), 0, 1)
        if t >= onset:
            self.phase += np.float32(.02 * frequency)
        return target

    @torch.inference_mode()
    def step(self, actual, sent, force, hold, *, grasp=False):
        if grasp:
            actual = grasp_target(actual, inverse=True)
            sent = grasp_target(sent, inverse=True)
        enc = self.lookup(actual, inverse=True)
        command = self.lookup(sent, inverse=True)
        frame = np.concatenate((2 * enc - 1, 2 * command - 1, np.log1p(np.minimum(force, 20)))).astype(np.float32)
        if not self.history:
            self.history.extend([frame] * 10)
        self.history.append(frame)
        frames = np.asarray(self.history)[[0, 5, 8, 10]]
        if hold:
            return None
        decision = self.tick % 5 == 0
        inputs = None
        if decision:
            inputs = features(torch.from_numpy(frames[None]), torch.tensor([self.phase]), self.tick, self.last)
            self.last = self.model.actor(inputs).tanh()
        target = self.reference(frames)
        ppo = target.copy()
        ppo[MOTORS] = np.clip(ppo[MOTORS] + LIMIT * self.last.numpy()[0], 0, 1)
        self.tick += 1
        return inputs, self.lookup(target), self.lookup(ppo)


def feedback(hand, *, driver=None):
    frame, control = hand.state()
    diag = frame.get('device_diagnostics', {})
    if driver is not None and (not driver.armed or control.get('owner') != driver.owner
            or not control.get('active') or not frame.get('motor_enabled') or control.get('error')):
        raise RuntimeError(f'控制已停止：{control.get("error") or driver.fault or control.get("reason")}')
    if (frame.get('sn') != SERIAL or not frame.get('connected') or frame.get('age_ms', 1000) > 300
            or len(frame.get('motor_current') or []) != 7 or diag.get('faults') != []):
        raise RuntimeError(f'设备反馈失效或有故障：帧龄 {frame.get("age_ms")} ms，{frame.get("error")}, {diag.get("faults")}')
    actual = np.asarray(frame['motor_positions'], dtype=np.float32)
    if actual.shape != (7,) or not np.isfinite(actual).all() or (actual < 0).any():
        raise RuntimeError('编码器位置无效')
    sent = np.asarray(control.get('motor_sent') or actual, dtype=np.float32)
    fingers = {f['key']: f['force'] for f in frame['fingers']}
    xyz = np.asarray([fingers[f] for f in FINGERS], dtype=np.float32)
    if xyz.shape != (5, 3) or not np.isfinite(xyz).all():
        raise RuntimeError('触觉反馈不完整')
    force = np.linalg.norm(np.round(xyz * 10), axis=1) / 10
    if (force > 5).any():
        raise RuntimeError(f'空手轨迹出现意外指腹受力：{force} N')
    return actual, sent, force, frame, control


def wait_for_driver(opener, log_path):
    def online():
        try:
            with opener.open(URL + '/api/teleop/config', timeout=.3) as response:
                return json.load(response)
        except (OSError, ValueError):
            return None

    cfg = online()
    process = None
    if cfg is None:
        print('启动 GMH15 驱动…', flush=True)
        with log_path.open('w') as log:
            process = subprocess.Popen(
                [sys.executable, str(root / 'scripts/run_mac_hand.py'), '--side', 'right',
                 '--no-render', '--allow-motion', '--port', '18765'],
                cwd=root, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 15
            while cfg is None:
                if process.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError(f'驱动启动失败，见 {log_path}')
                time.sleep(.1)
                cfg = online()
        except BaseException:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=15)
            raise
    if cfg.get('demo') or cfg.get('motor_only') or cfg.get('motion_locked') or 'right' not in cfg.get('hands', []):
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait(timeout=15)
        raise RuntimeError('需要启用运动权限和五指触觉的 GMH15 右手驱动')
    return process, np.asarray(cfg['motor_hi'])


def grasp_target(counts, *, inverse=False):
    # The actor's count tables are expressed in simulation coordinates.
    source, dest = (REAL_GRASP_RANGE, SIM_GRASP_RANGE) if inverse else (SIM_GRASP_RANGE, REAL_GRASP_RANGE)
    return np.asarray([np.interp(count, src, dst)
                       for count, src, dst in zip(counts, source, dest, strict=True)])


def approach_grasp(hand, driver, actual, log):
    high = REAL_GRASP_RANGE[:, 1]
    waypoints = (
        [1999, 0, 0, 0, 0, 0, 0], [1999, 0, 0, 0, 4800, 0, 0],
        [1999, 0, 0, 0, 7000, 0, 0], [1999, 0, 0, 0, 7000, 0, 1800],
        [1999, 0, 0, 0, 7000, 0, 3384], [1999, 2099, 2041, 0, 7000, 0, 3384],
        [1999, 2099, 2041, 5475, 7000, 0, 3384],
        [1999, 2099, 3200, 5475, 7000, 0, 3384],
        [1999, 2099, 3200, 5475, 7000, 300, 3384], high,
    )
    previous = actual.copy()
    for step, endpoint in enumerate(waypoints):
        endpoint = np.asarray(endpoint)
        ramp_time = max(.5, np.abs(endpoint - previous).max() / 3000.)
        started = time.monotonic()
        last_sequence = None
        loaded = 0
        while (elapsed := time.monotonic() - started) < ramp_time + .5:
            blend = min(1., elapsed / ramp_time)
            driver.submit(np.rint((1 - blend) * previous + blend * endpoint))
            measured, sent, force, frame, _ = feedback(hand, driver=driver)
            if frame['sequence'] != last_sequence:
                last_sequence = frame['sequence']
                current = max(map(abs, frame['motor_current']))
                loaded = loaded + 1 if current > 350 else 0
                log.write(json.dumps(dict(phase='grasp_check', step=step, goal=endpoint.tolist(),
                    encoder=measured.tolist(), sent=sent.tolist(), current=frame['motor_current'],
                    force=force.tolist(), sdk_degrees=frame.get('joints_degrees'))) + '\n')
                if current > 450 or loaded >= 2 or max(force) > 1:
                    raise RuntimeError(f'示教握姿第 {step + 1} 步出现意外负载')
            time.sleep(.035)
        if np.max(np.abs(measured - endpoint)) > 160:
            raise RuntimeError(f'示教握姿第 {step + 1} 步跟踪误差过大')
        previous = endpoint
    return measured


def spin(policy, hand, bounds, seconds, log_path, *, grasp=False, speed=.5):
    if not grasp:
        bounds = np.minimum(bounds, EMPTY_CAPS)
    gain = bounds / np.asarray([table[-1, 1] for table in policy.tables])
    actual, sent, force, frame, control = feedback(hand)
    if frame.get('motor_enabled') is not False or control.get('active'):
        raise RuntimeError('另一会话正在控制')
    if grasp and (control.get('error') or max(force) > 1):
        raise RuntimeError('上一次有停机记录或当前还有接触，请先解除卡滞')
    if control.get('last_init_result') != 1 or (grasp and np.max(actual) > 50):
        hand.initialize()
        time.sleep(.2)
        actual, sent, force, frame, control = feedback(hand)
    if control.get('error') or np.any(actual > bounds):
        raise RuntimeError('右手有上次停机记录或当前姿态超出空手范围，请先确认已解除卡滞并回零')
    if grasp and np.max(actual) > 50:
        raise RuntimeError('示教握姿循环需要从张开零位进入')

    driver = GMH15HttpDriver(base=URL, hardware_enabled=True, motor_mode=True, send_hz=10)
    driver.connect()
    decisions = 0
    loops = 0
    try:
        driver.arm()
        started = time.monotonic()
        while True:
            driver.submit(actual)
            warm_frame, warm_control = hand.state()
            if not driver.armed or warm_control.get('error'):
                raise RuntimeError(f'使能后控制停止：{driver.fault or warm_control.get("error")}')
            if warm_frame.get('motor_enabled') and warm_frame.get('age_ms', 9999) <= 200:
                break
            if time.monotonic() - started >= 1.:
                raise RuntimeError('使能后电机反馈未刷新')
            time.sleep(.02)
        observed, sent, force, _, _ = feedback(hand, driver=driver)
        anchor = sent.copy()
        policy.reset()
        tick = 0
        initial_phase = None
        previous_loops = 0
        period = .02 / speed if grasp else .02
        loaded_frames = 0
        last_sequence = None
        with log_path.open('x', buffering=1) as log:
            if grasp:
                print('正在依次进入实物示教握姿。Ctrl+C 停止。', flush=True)
                anchor = approach_grasp(hand, driver, observed, log)
                policy.start_steady()
                print(f'握姿点位通过，开始 {speed:g} 倍速 PPO 空手拨动。', flush=True)
            else:
                print('PPO 已启动，空手小幅拨动。Ctrl+C 停止。', flush=True)
            deadline = time.monotonic()
            while seconds is None or tick < 30 + round(seconds / period):
                if grasp or tick % 5 == 0:
                    observed, sent, force, frame, control = feedback(hand, driver=driver)
                    if grasp and frame['sequence'] != last_sequence:
                        last_sequence = frame['sequence']
                        current = max(map(abs, frame['motor_current']))
                        loaded_frames = loaded_frames + 1 if current > 350 else 0
                        if current > 450 or loaded_frames >= 2 or max(force) > 1:
                            raise RuntimeError(f'循环出现意外负载，电流 {frame["motor_current"]}，触觉 {force.tolist()} N')
                decision = policy.step(observed, sent, force, tick < 30, grasp=grasp)
                target = anchor
                if decision is not None:
                    inputs, _, requested = decision
                    blend = min(1., (tick - 29) * .02)
                    mapped = grasp_target(requested) if grasp else requested * gain
                    target = (1 - blend) * anchor + blend * mapped
                    if initial_phase is None and policy.tick * .02 >= policy.params[7]:
                        initial_phase = float(policy.phase)
                    if initial_phase is not None:
                        loops = int(float(policy.phase) - initial_phase)
                    if inputs is not None:
                        if not torch.isfinite(inputs).all() or not np.isfinite(target).all():
                            raise RuntimeError('PPO 输入或输出无效')
                        decisions += 1
                        log.write(json.dumps(dict(phase='ppo', tick=tick, cycles=loops, timestamp=frame['timestamp'],
                            encoder=observed.tolist(),
                            sent=sent.tolist(), target=np.rint(np.clip(target, 0, bounds)).tolist(),
                            current=frame['motor_current'], force=force.tolist(),
                            sdk_degrees=frame.get('joints_degrees'),
                            actor_input=inputs.tolist()[0], actor_output=policy.last.tolist()[0])) + '\n')
                if loops // 10 > previous_loops // 10:
                    print(f'完成 {loops} 个拨动周期', flush=True)
                    previous_loops = loops
                driver.submit(np.rint(np.clip(target, 0, bounds)))
                deadline = max(deadline + period, time.monotonic())
                time.sleep(max(0, deadline - time.monotonic()))
                tick += 1
            log.write(json.dumps(dict(phase='finish', cycles=loops, decisions=decisions)) + '\n')
    except KeyboardInterrupt:
        print('收到停止指令。', flush=True)
    finally:
        driver.close()
        for _ in range(15):
            end, status = hand.state()
            if end.get('motor_enabled') is False and not status.get('active') and end.get('connected'):
                print(f'已确认电机失能。完成 {loops} 个拨动周期，PPO 推理 {decisions} 次。日志 {log_path}', flush=True)
                break
            time.sleep(.1)
        else:
            raise RuntimeError('未确认电机失能')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, help='Run the policy for this many seconds after entering its grasp pose.')
    parser.add_argument('--grasp', action='store_true', help='Rehearse the calibrated grasp and steady rotation.')
    parser.add_argument('--speed', type=float, default=.5, help='Relative pace of the grasp rehearsal, from 0.25 to 0.5.')
    args = parser.parse_args()
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds < .1):
        parser.error('--seconds must be finite and at least 0.1')
    if not .25 <= args.speed <= .5:
        parser.error('--speed must be between 0.25 and 0.5')
    torch.set_num_threads(1)
    policy = CubeSpinPolicy()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    urllib.request.install_opener(opener)
    hand_client.B = URL
    run_dir = root / 'runs'
    run_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    process, bounds = wait_for_driver(opener, run_dir / f'cube54-ppo-driver-{stamp}.log')
    try:
        hand = hand_client.Hand()
        deadline = time.monotonic() + 4
        while not hand.state()[0].get('connected'):
            if time.monotonic() >= deadline:
                raise RuntimeError('GMH15 右手未连接')
            time.sleep(.1)
        spin(policy, hand, bounds, args.seconds, run_dir / f'cube54-ppo-{stamp}.jsonl',
             grasp=args.grasp, speed=args.speed)
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait(timeout=15)


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
