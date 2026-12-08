# FlashDexRetarget 复现可行性核查

核查日期为 2026 年 11 月 14 日，使用美东日期。

## 判断

官方原版现在具备启动复现的代码条件。训练程序、FlashSAC 子模块、机器人模型、数据处理、固定 50 动作清单、评测与成功轨迹导出均已公开。当前主要准备工作是补齐数据、建立隔离的 Isaac Sim 环境并做短训练验证。论文成功率和计算成本仍需实测。

本次完成代码、论文、数据目录和服务器资源核查，尚未安装官方环境或启动官方训练。本地保存的早期说明仍写着代码待发布，该状态已经过时。

## 官方实现

仓库为 `Holiday-Robot/FlashDexRetarget`，本次核对提交为 `6f95e133aa4b7ca6a784eac93725df3de4d41509`。依赖为 Python 3.11、Isaac Sim 5.1、Isaac Lab 2.3、PyTorch 2.7.0+cu128 和 Warp 1.10.1，另有固定的 FlashSAC 子模块。官方安装脚本提供独立环境名称参数，可使用项目专属名称安装。[代码与安装](https://github.com/Holiday-Robot/FlashDexRetarget)

已核对到每手独立 actor/critic、1024 宽 critic、10 帧未来参考编码、50M 回放、物体几何与交互奖励、从轨迹首帧评测和首次成功轨迹存档。主支持手型为 XHand、Sharpa Wave，XHand 配置还含每手六维腕部运动。GMH15 固定手掌适配需要另行验证。[训练配置](https://github.com/Holiday-Robot/FlashDexRetarget/blob/main/config/runner/flashsac.yaml) [机器人配置](https://github.com/Holiday-Robot/FlashDexRetarget/blob/main/config/envs/robot/xhand_bimanual.yaml)

仓库 Releases 接口本次返回空列表，README 未给预训练策略下载入口。当前应按从头训练及成功轨迹导出的路径安排复现。

## 资源选择

| 机器 | 实测主机内存 | 相关 GPU 状态 | 适配判断 |
| --- | --- | --- | --- |
| 3090 | 总计 236 GiB，可用约 195 GiB | 多张卡约有 23.4 GiB 空闲，驱动 595.99.02 | 首选，CPU 回放模式有资源空间，尚需实测 Isaac Sim 启动与吞吐 |
| 5090 | 总计 62 GiB，可用约 42 GiB | 三张 32 GB 卡，其中有现有训练 | 完整 CPU 回放配置超出主机总内存，小回放验证可另行安排 |
| A800 | 总计 703 GiB，可用约 480 GiB | 80 GB 卡，驱动 525.60.13 | 主机内存充足，原版 Isaac Sim 5.1 的驱动及图形运行支持需要额外处理 |

作者文档估计默认 GPU 回放模式需约 110 GB 显存，50M 回放占约 88 GB。将回放设为 CPU 后，作者估计需约 16 GB 显存和 100 GB 主机内存。以上为作者给出的资源估算，尚未在本项目机器验证。[内存与运行指南](https://github.com/Holiday-Robot/FlashDexRetarget/blob/main/docs/guide/flashdexretarget.md)

3090 项目盘本次可用约 271 GB，适合先按 50 动作清单准备必要记录与对象，安装前需测算依赖、缓存和输出空间。

## 数据核对

官方固定基准由 TACO 10 条、OakInk2 15 条、HOT3D 25 条组成，脚本提供具体名称及导入后帧数校验。TACO 与 OakInk2 对应论文的双物体部分，HOT3D 对应单物体部分。[50 动作脚本](https://github.com/Holiday-Robot/FlashDexRetarget/blob/main/scripts/retarget/50_motion_benchmark.sh)

3090 已检查目录为 `/mnt/sdg/lc/home/maniptrans-repro-20261028/ManipTrans/data`。

- `mano_v1_2/models/` 下左右 MANO 文件均存在。
- `OakInk-v2/anno_preview/` 下，清单所需的 15 条录制均有对应标注。
- `OakInk-v2/program/program_info/` 存在。
- 该 OakInk-v2 目录没有官方导入器要求的 `object_repair/`。已有 `object_raw` 和凸分解对象，是否对应所需修复网格及尺度仍需逐对象核对。
- 此已检查目录未发现 TACO、HOT3D 数据。其完整机器范围库存尚未核完。

已有 Inspire 跟踪实验使用的数据格式与官方 `motion.pt` 有差异。官方流程还需要对象网格、凸分解、SDF、机器人重定向和 USD 转换。[数据流程](https://github.com/Holiday-Robot/FlashDexRetarget/blob/main/docs/guide/kinematic_retargeting.md)

## 对齐论文时需要显式设置的项目

论文主表使用 300M 环境步，当前代码默认 500M。主表复现应显式设置 `num_env_steps=300000000`。论文报告 XHand 的 SRSPIDER 为 90%、SRMT-Obj 与 SRMT 均为 86%，计算成本为 29 GPU 小时。它们是作者报告结果。[论文](https://arxiv.org/abs/2610.01849) [当前预算配置](https://github.com/Holiday-Robot/FlashDexRetarget/blob/main/config/runner/base.yaml)

成功率应同时保留训练期间累计转化成功和最终固定策略的独立回放。官方每 20M 步评测并归档首次成功轨迹。SRMT-Obj 使用 3 cm、30° 物体误差，SRMT 还包含手指条件。SRSPIDER 采用另外的误差处理和聚合，应使用对应官方实现，不能把这些数值合并。[评测实现](https://github.com/Holiday-Robot/FlashDexRetarget/blob/main/src/evaluation/callbacks/tracking_performance.py)

默认评测关闭物体辅助固定，关闭观测噪声，从轨迹首帧运行。应保存原配置、版本、成功归档和完整回放证据，并核查这些设置确实生效。[评测配置](https://github.com/Holiday-Robot/FlashDexRetarget/blob/main/config/eval/motion_tracking.yaml)

## 推荐执行顺序

1. 在 3090 的独立目录固定官方提交、FlashSAC 子模块和依赖，验证机器人资产转换及无界面仿真。
2. 先用现有 OakInk2 记录补齐对象网格，按官方流程准备少量 XHand 动作。跑通环境步进、实际参数更新、保存加载、评测及视频。
3. 使用官方 50 条清单补齐其余数据，核对每条长度、对象和重定向报告。
4. 采用完整 50M CPU 回放，显式设置 300M 步预算，进行 XHand 主表实验。记录真实运行时间、步数和全部失败成本。
5. 官方原设定结果稳定后，再比较 SuperMimic 或适配 GMH15，分别报告新增设置的成绩。

5090 上现有 `/data/lc/flashdex-supermimic-20261114` 是 Inspire／MuJoCo Warp 的相关预实验，包含 FlashSAC 与 SuperMimic 等算法。它使用的机器人、仿真器、数据与官方原版不同，现有成绩不能直接作为 FlashDexRetarget 主表复现结果。[已有预实验说明](/Users/limit/superminic/reports/flashdex-supermimic-plan.md)
