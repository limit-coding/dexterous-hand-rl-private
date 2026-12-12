# GMH15 上真机标定操作手册

以下以右手为例。标定左手时统一切换启动参数、采集参数、状态查询中的手型与序列号，并使用独立的标定文件。第 6 节的 `tendon7` 导出示例使用仓库的右手模型。

## 1. 上机前离线自检

在仓库检出目录内打开终端，再执行以下命令。

```sh
cd "$(git rev-parse --show-toplevel)"
.venv/bin/pytest -q tests/test_gmh15_calibration_scripts.py
DRY="$(mktemp -d)"
.venv/bin/python scripts/calibrate_gmh15_kinematics.py --dry-run --out "$DRY/sweep.jsonl"
.venv/bin/python scripts/calibrate_gmh15_kinematics.py --dry-run --mode thumb_cmc \
  --max-count 1000 --out "$DRY/cmc.jsonl"
.venv/bin/python scripts/calibrate_gmh15_tactile.py baseline --dry-run \
  --calib-out "$DRY/tactile.json" --out "$DRY/baseline.jsonl"
.venv/bin/python scripts/calibrate_gmh15_tactile.py poke --dry-run --non-interactive \
  --finger index --zone tip_center --calib-out "$DRY/tactile.json" --out "$DRY/poke.jsonl"
.venv/bin/python scripts/calibrate_gmh15_tactile.py record --dry-run \
  --duration 1 --out "$DRY/record.jsonl"
```

确认扫程摘要中 `stopped` 为 `true`，食指点按有活跃 taxel 且区域为 35，录制文件每帧包含 327 个三轴点。

## 2. 开机、初始化与安全检查

- 固定手掌，清空手指全行程和回退路径。检查供电、USB、急停或断电开关。停用其他遥操作、抓取和串口程序。
- 打开 OrbStack，先在一个终端启动只读服务。全程保留触觉采集，以便检查指力和 327 点反馈。

```sh
.venv/bin/python scripts/run_mac_hand.py --side right --no-render
```

- 打开 `http://127.0.0.1:8765/`，核对左右手和设备序列号。确认连接正常、反馈持续刷新、电机失能、故障列表为空。用实际设备序列号替换右手的 `<RIGHT_HAND_SN>` 或左手的 `<LEFT_HAND_SN>`。
- 开始运动采集前执行第 4 节的操作，按「位置初始化」并等到 `last_init_result == 1`、电机重新失能。初始化可能以厂商默认速度运动。脚本自行启用 raw motor 控制，网页保持失能。
- 遇到异响、急停或干涉，按网页「停止并失能」或直接用现场急停。脚本收到 Ctrl-C 后请求失能。超限时脚本停止扫程并尝试受控回退。每轮结束后核对摘要 `stopped` 和网页电机状态。

## 3. 第一步 · 触觉零点与分区点按

保持五个指垫完全卸载，等温度稳定。以下在第二个终端执行，后续各节沿用同一终端的 `CAL` 和 `TC`。

```sh
CAL="runs/gmh15_calibration_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$CAL"
TC="$CAL/gmh15_right_tactile_calib.json"
.venv/bin/python scripts/calibrate_gmh15_tactile.py baseline --side right --frames 30 \
  --calib-out "$TC" --out "$CAL/baseline.jsonl"

for finger in index middle ring pinky thumb; do
  for zone in tip_center tip_distal tip_proximal tip_left tip_right; do
    .venv/bin/python scripts/calibrate_gmh15_tactile.py poke --side right \
      --finger "$finger" --zone "$zone" --calib-out "$TC" --out "$CAL/poke_${finger}_${zone}.jsonl" || break 2
  done
done
.venv/bin/python scripts/calibrate_gmh15_tactile.py poke --side right \
  --finger palm_neg --zone neg_control --calib-out "$TC" --out "$CAL/palm_neg.jsonl"
.venv/bin/python scripts/calibrate_gmh15_tactile.py record --side right \
  --hz 10 --duration 10 --out "$CAL/tactile_record.jsonl"
```

每次根据提示按回车，再用软圆头轻按指定位置并在 4 秒内松开。正对指垫、指尖朝上时，`u` 向右、`v` 向远端。输出中的 `*` 表示该点超过噪声阈值，区域编号采用 TouchWAM 的 0 基索引。右手食指、中指、无名指、小指、拇指分别对应 35、39、43、47、31。掌心负对照只按掌心，保持指垫悬空，期望无活跃指尖点，试验的 `region_id` 为 `null`。

标定文件保存逐点 XYZ 中位数、MAD、各指温度、轴符号及点按历史。`taxel_uv_measured` 标记点按定位得到的近似坐标，其余坐标采用适配器的规则网格。当前协议使用 SDK 的轴符号默认值，切向标定标志为 `false`。

## 4. 第二步 · 空载慢扫和拇指 CMC 方向确认

结束第 2 节的只读进程，在同一服务终端按慢速配置重启。网页上执行一次位置初始化，等 `last_init_result == 1` 后回到采集终端。先短扫 M1，核对一下位置、电流和回退，再补约 6700–10000 counts 的高段。

```sh
GMH15_MOTOR_SLEW_CPS=1200 GMH15_MOTOR_SPEED=250 \
  .venv/bin/python scripts/run_mac_hand.py --side right --no-render --allow-motion
```

```sh
curl -fsS http://127.0.0.1:8765/api/state | .venv/bin/python -c \
  'import json,sys; s=json.load(sys.stdin); h=s["hands"]["right"]; t=s["teleop"]["right"]; assert h["connected"] and h["sn"]=="<RIGHT_HAND_SN>" and h["motor_enabled"] is False and not t["active"] and t["last_init_result"]==1 and not h["device_diagnostics"]["faults"]; print(h["sn"], "ready")'
.venv/bin/python scripts/calibrate_gmh15_kinematics.py --side right --mode unloaded \
  --motors 1 --max-count 1500 --out "$CAL/m1_check.jsonl"
.venv/bin/python scripts/calibrate_gmh15_kinematics.py --side right --mode unloaded \
  --motors 1 --start-count 6700 --max-count 10000 --step 100 --settle-timeout 15 \
  --out "$CAL/m1_high.jsonl"
.venv/bin/python scripts/calibrate_gmh15_kinematics.py --side right --mode unloaded \
  --settle-timeout 15 --out "$CAL/unloaded.jsonl"
.venv/bin/python scripts/calibrate_gmh15_kinematics.py --side right --mode thumb_cmc \
  --max-count 1000 --step 100 --out "$CAL/thumb_cmc.jsonl"
```

`--start-count` 前的移动仍按步长执行并检查电流。检查 M1 高段的 MCP 是否进入平台，以及 SDK 的 PIP、DIP 是否继续变化。必要时用侧视视频核对关节角。M6、M7 的目标上限分别为 7200、7700 counts。低速服务配置下，回到基准也受 `--settle-timeout` 约束。

面对掌面观察 M5 正向小步，记录屈伸（FE）或外展内收（AA）和对应符号。用帧里的 `joints_degrees_15[12]` 与 8 路编码器对齐观察结果。FE 用 `GMH15ActionAdapter(thumb_cmc_slot=1)`，AA 用 slot 2，再按实测方向设置 `signs` 的第 5 项。

## 5. 第三步 · 核验抓取接触补丁与带载采样

Mac 启动器部署的是只读挂载的 `mac_driver/`。当前 raw motor 控制已包含接触超前限制及使能时的电流上限。使用该版本重启服务即可部署，并核对容器内代码和服务端参数。Pi 上部署时同步整套当前 `mac_driver/`，并沿用 Pi 启动说明中的端口及挂载方式。仓库中的历史接触补丁面向旧版角度控制。
[Pi 启动说明](RASPBERRY_PI.md) · [历史角度控制补丁](../patches/teleop_grasp_contact/README.md)

```sh
docker exec gmh15-mac cat /opt/teleop/teleop_control.py | cmp mac_driver/teleop_control.py -
docker exec gmh15-mac sh -c 'grep -n "CONTACT_LEAD\|GRIP_CURRENT\|CURRENT_STOP" /opt/teleop/teleop_control.py'
curl -fsS http://127.0.0.1:8765/api/state | .venv/bin/python -c \
  'import json,sys; t=json.load(sys.stdin)["teleop"]["right"]; print({k:t[k] for k in ("grip_current","current_stop","motor_slew_cps","motor_hi")})'
```

默认服务配置的握力电流上限为 450 SDK 单位，原始电机目标最多超前实测位置 1500 counts。先做空手开合，再使用有支撑的软试块，以低电流短行程核验接触和回退。将软试块固定在预定接触位置，保持基准姿态可达。每份带载日志同时记下材料、摆位和预载条件。

```sh
.venv/bin/python scripts/calibrate_gmh15_kinematics.py --side right --mode loaded \
  --motors 1 --max-count 2500 --step 100 --current-limit 350 --out "$CAL/loaded_m1.jsonl"
```

检查 `finger_forces_n`、`motor_current`、`motor_target_counts` 和 `motor_positions` 是否同步反映接触。超过客户端电流上限的第一帧会中止本轮扫程。若试块顶住导致步进超时，脚本记录该步并尝试回退。返回失败、控制丢失或反馈失效时立即请求失能，先按现场流程检查再重新启用。

## 6. 消费标定文件与更新 MuJoCo XML

触觉 JSON 可直接交给适配器。原始 JSONL 逐行用 `UnifiedFrame.from_json` 读取。

```sh
.venv/bin/python - "$TC" "$CAL/tactile_record.jsonl" <<'PY'
from pathlib import Path
import sys
from gmh15_unified.schema import UnifiedFrame
from gmh15_unified.adapter import GMH15TactileAdapter

adapter = GMH15TactileAdapter(sys.argv[1])
with Path(sys.argv[2]).open() as stream:
    frame = UnifiedFrame.from_json(next(stream))
print(adapter.to_touchwam_point_tensor(frame)["values"].shape)
print(adapter.to_touchwam_region_forces(frame)["force_n"].shape)
PY
```

`fit_coupling_from_jsonl(path)` 接受统一 JSONL 和旧版电机扫程日志。脚本自动拟合时只选 `phase=sweep`、`step_result=settled` 的帧，结果在 `*.summary.json` 的 `coupling_fit` 中。也可按下例从原始日志重新拟合，并将右食指 DIP/PIP 比例写入一份新的 `tendon7` XML。拟合前检查样本来自真机且覆盖 MCP 平台与 PIP 弯曲段，再对照各计数节点的残差决定比例约束是否适用。空载和带载文件分别拟合。

```sh
.venv/bin/python - "$CAL/unloaded.jsonl" "$CAL/tendon7_index_calibrated.xml" <<'PY'
from pathlib import Path
from tempfile import NamedTemporaryFile
import sys
import xml.etree.ElementTree as ET
import mujoco
from cube_rl.scene import SceneConfig, build_spec
from gmh15_unified.schema import UnifiedFrame
from gmh15_unified.adapter import fit_coupling_from_jsonl

cfg = SceneConfig(control="tendon7")
with Path(sys.argv[1]).open() as raw, NamedTemporaryFile(mode="w", suffix=".jsonl") as stable:
    for line in raw:
        f = UnifiedFrame.from_json(line)
        if (f.source == "real" and f.side == "right" and f.joints_valid
            and f.meta["sweep_motor"] == 1 and f.meta["phase"] == "sweep"
            and f.meta["step_result"] == "settled"):
            stable.write(line)
    stable.flush()
    fit = fit_coupling_from_jsonl(stable.name, xml_dip_pip_ratio=cfg.dip_ratio)
index = fit["fingers"]["index"]
ratio = index["measured_dip_pip_ratio"]
assert index["mcp_saturation_counts"] is not None and ratio is not None and ratio > 0
print(index["mcp_saturation_counts"], ratio, index["dip_error_at_pip80_deg"])

root = ET.fromstring(build_spec(cfg).to_xml())
joint = root.find("./equality/joint[@joint1='right_index_joint_2']")
assert joint is not None and joint.get("joint2") == "right_index_joint_1"
joint.set("polycoef", f"0 {ratio:.8f} 0 0 0")
xml = ET.tostring(root, encoding="unicode")
mujoco.MjModel.from_xml_string(xml)
with Path(sys.argv[2]).open("x") as output:
    output.write(xml)
PY
```

用新 XML 回放低段、高段和接触样本，核对 MCP、PIP、DIP 角度及指尖轨迹。对于 `measured7`，在仿真控制路径中按 `counts / 10000` 插值拟合报告的 `angles_deg`，将 SDK 关节顺序转成模型顺序后再转换为弧度下发。CMC 模型轴和符号用第 4 节的观察结果确认。
