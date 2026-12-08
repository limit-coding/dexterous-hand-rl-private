# FlashDexRetarget 原版复现运行记录（3090）

开始时间：2026-11-15（UTC）。机器 `3090`（capricornus），目录 `~/flashdexretarget-repro-20261114`（`/mnt/sdg/lc/home/...`）。

## 环境

- 上游 `Holiday-Robot/FlashDexRetarget` @ `6f95e133`，子模块 `rsl_rl_flashsac` @ `9822b1b7`，上游代码无本地修改（`evidence/upstream_status.txt` 为空）。
- 这台机器没有 conda，用 uv 建了 Python 3.11 venv（`.venv`），按官方 `setup.sh` 第 2–3 步同样的冻结清单、`--no-deps` 方式安装（`scripts/setup_uv.sh`）。版本：torch 2.7.0+cu128、isaacsim 5.1.0.0、isaaclab 2.3.0、rsl-rl-lib 5.5.1、tensordict 0.13.0。
- `upstream/scripts/env.sh` 改成激活 uv venv，导出的变量与官方模板一致。
- XHand 双手 USD 由官方 `convert_assets.py` 转换（47 个刚体、36 个碰撞体）。Isaac Sim 在驱动 595.99 下能无界面启动。

## 数据：官方 50 动作清单中的 15 条 OakInk2

- 原始数据来自 `~/maniptrans-repro-20261028/ManipTrans/data/OakInk-v2`：`anno_preview/`、`program/` 用软链接，`object_repair.tar`（之前核查时漏看了，已经在目录里）解压到 `data/oakink2_raw/object_repair/`（106 个 align_ds 网格）。
- MANO：原版 pkl 内嵌 chumpy 对象，环境里没有 chumpy。`scripts/mano_strip_chumpy.py` 把 chumpy 叶子节点和 Select 节点解成纯 numpy（数值不变），存到 `data/mano/`，再链接到 `upstream/assets/mano/`。smplx 能加载，左右手关节镜像对称。
- `scripts/oakink2_15_benchmark.sh` 由官方 `50_motion_benchmark.sh` 生成，只删掉 TACO/HOT3D 的行；片段名、帧数校验、`filters.wrist_acc_spike.max_acc=200` 都与官方一致。
- 结果：15/15 条导入成功，帧数校验通过；预处理保留 15/15；CoACD 处理 20 个物体（约 50 分钟）；IK 15/15 成功，指尖平均误差 6.8–14.5 mm，**0 错误、0 标记**；`motion.pt` 含 15/15 条片段（md5 见 `evidence/motion_md5.txt`，报告见 `evidence/oakink2_15_report.csv`）。

## 短训练（功能检查）

`scripts/smoke_train.sh`：GPU 1，2048 个环境，CPU 回放 4M 行，800 万步，每 400 万步评测/存 checkpoint，wandb 离线。

- 环境步进、FlashSAC 更新（启用 torch.compile 与 AMP）、CPU 锁页回放的 GPU 直读、评测、checkpoint 保存、final 保存全部跑通。
- 吞吐：单独运行时约 1.05–1.12 迭代/秒，约 2150–2300 环境步/秒；显存约 12 GB。每次评测（从首帧回放 15 条）约 11 分钟。
- 400 万步：SR@1 为 0/15。800 万步：SR@1 为 0/15，`success_rate_obj_10cm_30deg` 为 1/15，SPIDER 累计 3/15，物体辅助课程 kp 81→64.8。
- `final/flashsac.pt` 能读取（actor/critic/优化器/调度器/归一化器状态都在）。**还没有在仿真里测过从 checkpoint 恢复训练。**

## 正式运行（论文配置，15 条 OakInk2）

`scripts/main_oakink2_15.sh`，GPU 2，2026-11-15 约 04:48 UTC 启动。

- 相对上游默认值的改动：`num_env_steps=300000000`（论文主表；代码默认 500M）、`runner.agent.buffer_device_type=cpu`（作者文档给出的选项）、wandb 离线。其余全部是上游默认值：50M 回放、2048 个环境、每 20M 步评测、`stop_when_all_solved=true`、`success_criterion=obj`。
- 146,484 次迭代，约 1.08 迭代/秒。算上 15 次评测，预计总耗时约 **40 小时**（作者报告 50 条动作约 29 GPU 小时）。如果 15 条全部通过会提前结束。
- 主机内存：88 GB 锁页回放分配后，主机剩余可用约 70–77 GB。这台机器是共享的，其他用户的大内存任务可能挤压可用量。
- 输出：`upstream/logs/flashsac/main-oakink2_15-xhand-300M-<时间戳>/`（`success/`、`step<N>/`、`final/`），日志 `logs/main_oakink2_15.log`。
- 查看进度：`grep -a "^\[eval\]" logs/main_oakink2_15.log`。

**注意：** 这是 50 条基准里 OakInk2 的 15 条子集，结果不能直接和论文 XHand 主表（50 条，SR_SPIDER 90%）对比。论文表格应该没有按数据源拆分的数字，这一点需要回到论文核对。

## 正式运行结果（2026-11-16 22:20 UTC 跑完 300M 步）

训练没有提前停止（15 条没有全部通过），跑满 300M 步，用时约 41.5 小时。输出在 `upstream/logs/flashsac/main-oakink2_15-xhand-300M-1115-050212/`（`final/`、`step299980800/`、`success/`）。

训练中每 20M 步的官方评测（每条 1 次确定性回放，物体 3 cm / 30°）：

| 步数 | 当次 obj SR@1 | 累计通过（ever-success） |
|---|---|---|
| 20M | 0.0% | 0/15 |
| 40M | 6.7% | 1/15 |
| 60M | 13.3% | 3/15 |
| 80M | 46.7% | 8/15 |
| 100M | 66.7% | 11/15 |
| 140M–200M | 73.3% | 11/15 |
| 220M–260M | 80.0% | 12→13/15 |
| 280M | 86.7% | 13/15 |
| 300M（final） | 80.0% | 13/15 |

### 最终策略的重复评测

`scripts/eval_final.sh`（`scripts/eval_final.py`）只做评测，不训练。官方 `_rollout` / `reduce_metrics` / TrackingPerformance 原样复用。每条片段 8 个环境 × 3 轮，共 360 条回放，GPU 3。结果在 `eval/final_300M/summary.json`，日志 `logs/eval_final_300M.log`。

- 每条回放的 obj SR@1：**80.0%**（3 轮分别是 84.2% / 75.0% / 80.8%）；SPIDER：**84.2%**（88.3% / 80.8% / 83.3%）。
- 按片段计（24 次全部通过）：每轮 8–12/15，至少一次通过 12–13/15。同一个确定性策略多次回放结果不同，原因是 PhysX GPU 仿真的不确定性。所以"训练中只评 1 次"的数字有明显噪声，一次跑出 86.7% 不代表稳定水平。
- 逐片段：
  - 0、4、5、8、9、10、11、13 稳定通过（24/24）；6 为 96%，14 为 88%。
  - 1 为 79%、7 为 79%、2 为 58%，属于不稳定：大多数回放误差 < 1 cm，偶尔物体掉落，误差到 15–37 cm。
  - **3 为 0%**（`scene_01__A003...19-08-48`，杯子 + 勺子）：物体中位误差 27.5 cm，旋转约 107°。视频里开局几秒双手就没抓住，杯子和勺子都掉到地上，之后一直没有捡起来。
  - **12 为 0%**（`scene_03__A004...20-25-48`，筷子 + 量杯）：位置跟得很好（中位 1.1 cm），但旋转中位误差约 63°，超过 30° 的阈值，SPIDER 也只有 29%。筷子是细长且近似轴对称的物体，所以误差里可能有一部分是绕长轴的滚转（几何上看不出来），这一点还没有核实。

### 视频（MuJoCo 离线渲染：实色 = 仿真回放，半透明 = 参考物体）

- 成功例子：`videos/fdr_xhand_oakink2_clip4_cap_bottle.mp4`（100M checkpoint，片段 4）。
- 失败例子（final 300M，第 0 轮第 0 个环境）：`videos/fdr_final300M_fail_clip3.mp4`、`videos/fdr_final300M_fail_clip12.mp4`，以及对应的 `fail_clip*_strip.png`。
- 本地副本在 `/Users/limit/superminic/reports/`。

### 结论

官方代码、官方配置在 3090 上完整跑通。在 OakInk2 的 15 条子集上，最终策略的 obj SR@1 约 80%，SPIDER 约 84%（360 次回放平均）；训练中累计通过 13/15。论文 XHand 主表是 50 条、SR_SPIDER 90%，两者**不能直接比较**：样本只有 15 条，并且没有 TACO/HOT3D。这个结果只能说明"复现到了同一量级"。

## 50 条完整基准（论文主表配置）

数据：TACO 和 HOT3D 由用户另行下载，校验后迁移到 3090。交接说明见 `HANDOFF_DATASETS_FOR_CLAUDE.txt`，校验记录见 `evidence/dataset-access/`。
- 原始数据放在 `data/taco_raw/`（10 条）和 `data/hot3d_raw/`（23 段录制，其中 10 段 Aria、13 段 Quest，以及 33 个物体模型）。`verify_downloads.py` 离线复查结果为 errors=[]。
- 构建：`evidence/dataset-access/prepare_benchmark50.sh`，内部调用官方 `50_motion_benchmark.sh`（与上游逐字节一致），`ROBOTS=xhand`，workers=16，2026-11-17 03:24–05:36 UTC，日志 `logs/bench50_data.log`。
- 结果：`data/bench50/xhand/motion.pt` 包含 **50/50** 条片段，帧数校验通过。全部走 IK 路线，0 条被拒绝，0 次 IK 重启。
- 有 5 条带警告标记（只是警告，不是拒绝），都在 HOT3D：
  - `hand_far_below_desk`：P0003_414fb0e3_seg004、P0003_ebdc6ff7_seg001、P0018_15ad9743_seg009
  - `palm_acc_spike`：P0002_c3aec89e_seg013、P0010_1c9fe708_seg001
- md5 在 `evidence/bench50_motion_md5.txt`，报告在 `evidence/bench50_report.csv`。

训练：`GPU=2 bash evidence/dataset-access/train_benchmark50.sh`，2026-11-17 约 15:35 UTC 启动，日志 `logs/main_bench50.log`，run 名为 `main-bench50-xhand-300M`。配置与 15 条子集那次完全相同：300M 步、CPU 50M 回放、2048 个环境、每 20M 步评测、wandb 离线。启动后速度约 1 迭代/秒，显存约 10 GB，加载回放后主机可用内存约 117 GB。预计约 40 小时以上完成，即 11-19 上午（UTC）前后。

## 未完成

- 50 条主表训练跑完后，对最终策略做同样的重复评测（`scripts/eval_final.sh`，MOTION 换成 bench50），再与论文 XHand 主表（SR_SPIDER 90%）对比。
- 片段 12 的旋转误差是否来自对称轴滚转，需要核实；从 checkpoint 恢复训练也还没有测试。
