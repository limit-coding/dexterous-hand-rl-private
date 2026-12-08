# 灵巧手转方块与解魔方的公开项目调研

检索日期：2026 年 11 月 14 日。面向 GMH15 的七路驱动结构，比较公开论文、作者项目页、GitHub 社区实现及实机部署资料。

## 摘要

**确有七路驱动五指手在真实硬件上转动方块的公开案例：Aero Hand Open。** 它的四根长指各用一个电机，拇指用三个电机，与 GMH15 的执行器分配非常接近。公开验证的任务是整块立方体绕单轴旋转；它没有验证七路驱动手完成任意目标姿态停稳、魔方拧层或完整解魔方。目标姿态控制已有 Allegro、LEAP、Wuji 等实机成功案例，部分社区项目同时公开模型、权重与部署程序。真正解魔方的系统中，OpenAI Dactyl 使用高自由度 Shadow 手，FINGR 使用 22 关节 Sharpa 手和七轴机械臂，不能算作七自由度手的证据。

## 1 研究问题与检索范围

本次回答三个问题：哪些工作已经在实物上转动方块或解魔方；它们如何实现、公开到什么程度；七路驱动是否已有可靠先例，以及能给 GMH15 提供哪些依据。

检索分别覆盖完整解魔方、刚体方块手内旋转、低驱动数欠驱动手，以及社区复现与部署。关键词包括 dexterous hand Rubik cube、in-hand cube rotation、cube reorientation、7 DoF、underactuated、tendon driven，以及中文“灵巧手 魔方”。通过公开网页、arXiv 全文、作者项目页与 GitHub 搜索和文件核对交叉检索。通用搜索引擎部分请求受自动访问限制，结论主要依据直接可读的一手全文和仓库；不把本次未检出写成不存在。

仅有仿真结果的项目保留为方法参考；仅有任务代码、缺少成功记录的项目不计入实机成功案例。这里的成功证据是作者公开的实验与演示，本次没有重新运行这些外部项目或复现其硬件实验。

## 2 必须区分的任务和自由度

| 任务 | 实际要完成什么 | 对照时应检查什么 |
|---|---|---|
| 单轴持续旋转 | 整块刚体沿一个指定轴持续转动 | 是否实物、轴是否固定、能转多久、是否掉落 |
| 目标姿态控制 | 把整块刚体转到给定朝向，再切换下一目标 | 目标范围、角误差、停稳要求、连续目标数 |
| 魔方拧层 | 固定主体，同时使某一层相对其他层转动 | 是否真正层间相对运动，是否能复位手指继续转 |
| 完整解魔方 | 识别状态、规划解法、执行多次拧层及换抓 | 二阶或三阶、完整成功率、桌面辅助、传感改装 |

“7 DoF”可能表示手有七个独立驱动、机械臂有七个关节，或策略只输出七个量。这些不能混用。GMH15 的相关对照是四根长指各一路加拇指三路，共七路驱动；15 个模型关节不等于 15 路独立输入。Shadow 文献的 24 自由度包含腕部且只有 20 个执行器；FINGR 的 xArm7 是手臂，手本身有 22 个关节。

## 3 实机转方块项目的比较

下表的共同点是已经公开实机旋转或姿态控制证据；任务难度及证据形式并不相同。

| 项目 | 手部配置 | 已公开的实机能力 | 实现方法 | 公开内容与限制 |
|---|---|---|---|---|
| Aero Hand Open [1] | 五指、16 关节、7 电机 | 整块立方体绕竖直轴旋转 | MuJoCo 腱模型、执行器辨识、PPO、部分物理参数随机化 | 模型、训练、权重、ROS2 部署；没有目标姿态停稳验证 |
| LEAP Hand [2] | 四指、16 路独立控制 | 手内方块单轴旋转，作者部署示例使用 7.5 cm 方块 | PPO、循环网络、关节本体反馈、仿真训练 | 仿真代码、预训练权重、部署示例；原始旋转示例不是完整解魔方 |
| HORA [3] | Allegro、16 路驱动 | 指尖持续旋转物体，包括方块实验 | 稳定抓姿库、特权教师、历史信息适配 | 训练与部署代码；主要是旋转任务，不等于任意朝向停稳 |
| DeXtreme [4] | Allegro、16 路驱动，腕固定 | 连续目标姿态控制 | Isaac Gym、PPO、LSTM、自动域随机化，三相机 RGB 测姿 | 论文和公开训练环境；完整系统复现还涉及视觉和硬件配置 |
| Wuji MJLab [5] | Wuji Hand 1/2，20 路控制 | 整块立方体目标姿态控制 | mjlab、PPO、外部标记视觉测姿、闭环部署 | 实机视频、训练任务、模型、ONNX 权重、打印物体、部署文档 |
| Msornerrrr/in-hand-rotation-mjlab [6] | LEAP、16 路控制 | 单轴旋转和目标姿态控制；展示 6 cm 方块 18 秒完成 4 个目标 | 电机辨识、PPO、视觉目标姿态控制、分阶段课程 | 发布权重、模型、视频；v1 有单轴实机部署，主分支没有完整 SO(3) 部署包 |
| Chen-WH/dexrobot021-mjlab [7] | DexHand021、12 电机 | 7 cm、142.7 g 方块单轴旋转；作者报告实机净转速 15–26°/s | PPO、实测电机模型、DIP/PIP 耦合、AprilTag 视觉、延迟随机化 | 权重、ONNX、运行配置、校准与部署代码；不是七驱动，也不是任意姿态控制 |
| DLR，Learning Purely Tactile In-Hand Manipulation [14] | 12 主动自由度、16 物理关节 | 立方体持续旋转；论文报告 8/10 试验成功，最长展示约 16 分钟、46 圈后主动结束 | 离策略 RL、关节角和输出端力矩反馈、系统辨识与课程 | 有论文及实机结果；本次未核实完整可用的训练部署代码 |

Aero 与 HORA 都把持续旋转作为目标，但 Aero 更接近 GMH15 的欠驱动机构，HORA 更适合参考稳定抓姿和接触切换。DeXtreme 与 Wuji 则直接面向目标姿态：物体朝向进入闭环，能根据目标误差修正动作。对 GMH15 而言，“驱动机构接近”与“任务目标接近”分别由不同项目提供，不能用一个项目同时代替两种证据。

DeXtreme 更新版论文报告最佳一次实机视觉控制达到 112 个连续目标；这是一次运行的连续目标数，不能写成 112% 或总体成功率。Msornerrrr 的 4 目标/18 秒是实机演示；README 中每分钟目标数以及世界模型的训练加速等表格是仿真评估。Chen-WH 同样把仿真中位转速 1.7 rad/s 与实机 15–26°/s 分开报告，不能混为同一结果。

感知也有不同路线：DeXtreme/Wuji 依靠外部视觉测姿，HORA/Aero 的部署策略主要依靠本体反馈；DLR 则利用输出端力矩感知接触，不能因其无需外部相机，就假定只有电机位置反馈的手能够直接采用同一方法。AnyRotate 进一步使用密集触觉实现实机多轴旋转，但公开 GitHub 仓库主要是项目网页与媒体，没有可直接采用的策略训练实现。[1][3][4][5][14][15]

## 4 七路驱动案例如何实现

### 4.1 Aero 与 GMH15 最相关的结构

Aero 的四根长指分别由一根主腱驱动，关节依靠传动、回位弹簧和物体接触分配运动，不能独立给每个指节下目标。拇指有三个驱动通道，承担对掌与弯曲。它的 16 个物理关节比 GMH15 多一个，因此执行器分配接近也不意味着几何或腱路完全一致。[1]

与把每个关节设成独立位置伺服的模型相比，Aero 在 MuJoCo 中显式表示腱路、绕行几何、回位弹簧与耦合，并建立仿真腱量、实机电机量之间的映射。七维输入对应真实七个电机；受载时关节可以依据机械与接触条件重新分配。这是它最值得移植的方法，而不是把 16 维策略输出压缩成七维。[1]

### 4.2 控制和训练

- **任务先限定为单轴旋转。** 奖励竖直轴角速度，惩罚掉落和动作变化，不要求转到随机目标后停稳。
- **在名义抓姿附近输出有界动作。** 七维动作修改固定抓姿附近的执行器目标，通道尺度按行程分别设置。这个设计让探索主要发生在可抓住物体的区域。
- **部署观测只有 14 维。** 七个执行器反馈加上一次七维动作。物体姿态和接触等仿真状态供价值网络训练使用，不送入实机策略。
- **使用 PPO。** 论文报告 8,192 个并行环境和 3 亿环境步，策略 20 Hz。随机化包括指垫摩擦、惯量、关节与执行器参数；v2 特别说明物体质量与物体摩擦在实际训练中被固定，不能描述成全部随机化。
- **实机仍然做了标定。** 策略权重没有微调，但部署侧四指动作尺度增加约 20–30%，名义抓姿收紧约 4–8 mm。“无需策略微调”不等于无需硬件调试。[1]

这与 Wuji/LEAP 的目标姿态策略存在实质差别：Aero 的策略既没有目标朝向输入，也没有物体姿态观测，不能原样承担任意目标姿态控制。[5][6]

### 4.3 成功证据的边界

作者实机视频展示固定腕手内整块立方体转动，论文根据录像粗估约 55 秒一圈；实机没有记录物体位姿，因此没有正式测得的角速度或统计成功率。公开片段约 16 秒，本身没有展示完整一圈。仿真中另有 15 秒转过 7.64 rad、平均 0.51 rad/s 的评估，不能当成实机指标。[1]

论文训练物体为 50 mm、69.2 g；当前部署 README 则指定 60 mm、约 117 g 的打印方块。复现必须固定模型、权重、部署参数与物体版本，不能把两组规格混用。[1]

**这一案例支持“七路驱动能转动方块”，尚不支持“七路驱动已解决全部手内操纵任务”。**

## 5 真正拧层和解魔方的实现

| 项目 | 已验证任务 | 实现方法 | 需要注意的条件 |
|---|---|---|---|
| OpenAI Dactyl，2019 [8] | 实机单手三阶魔方操作与解法执行 | Kociemba 计算解法序列；循环 PPO 策略执行翻转与拧层；自动域随机化支持迁移 | Shadow 24 机械自由度/20 执行器，含腕；最佳表格配置采用视觉位姿和改装 Giiker 魔方面角反馈 |
| FINGR，2026 [9] | 实机单手二阶魔方，10 次打乱全部完成 | 遥操作示范训练 flow 模仿策略，加入指尖相对几何及未来接触/运动预测；符号规划和桌面换抓 | 22 关节 Sharpa 手加七轴 xArm；52 mm 标记魔方；并非固定掌心连续空中换向 |
| Higo 等，2018 [10] | 实机连续换抓与转层，10 秒完成 30 个操作 | 三指高速手、500 fps 视觉反馈，组合两种换抓和一种转层原语 | 实验页面证明连续转层，未给出随机打乱到完整还原的统计；页面未明确手部自由度 |
| Li 等，2019 [11] | 仿真二阶魔方求解 | 符号求解器加分层 RL，将整块旋转与拧层拆为子任务 | 模拟 Shadow 手，提供权重与求解 demo；不是实机成功案例 |

OpenAI 和 FINGR 都把符号解法与物理控制分开：求解器回答“下一步转哪一层”，学习策略回答“手指怎样接触、推动和复位”。区别在于 OpenAI 主要通过仿真强化学习和自动域随机化获取能力，FINGR 则通过真实遥操作示范进行模仿学习；因此解魔方并不必然要求从头强化学习整个任务。[8][9]

OpenAI 论文表 6 的最佳策略在固定 fair-scramble 操作序列的 10 次实机试验中，完整序列成功率为 20%，半程为 60%；该设置用视觉估计整体位姿、Giiker 提供面角。相同表格中的全视觉版本完整成功率为 0%。作者为了标准化测试从已还原状态执行固定打乱序列；不能把这组数字概括成普通未改装魔方的任意打乱、纯视觉稳定求解成功率。[8]

FINGR 报告 300 次转层尝试约 99.0% 成功，以及十个二阶魔方平均约 137 秒完成全流程。转层与完整求解的统计单位不同。它只学习部分手指的 13 个关节动作，拇指与中指负责固定；换抓由机械臂和桌面辅助完成。七轴机械臂不能作为“七自由度灵巧手解魔方”的证据。[9]

## 6 社区代码该如何选

**要参考七路驱动机构与实机迁移，优先 Aero；要参考任意目标姿态与视觉闭环，优先 Wuji MJLab。** 两者都提供从模型到部署的具体材料，但使用不同手型，权重不能直接互换。[1][5]

LEAP 社区的 Msornerrrr 项目同时提供单轴旋转、目标姿态控制和世界模型训练，适合比较 PPO 与世界模型。它公开的实机成功演示对应 PPO；不能把仅在仿真中评估的世界模型或掌心向下指尖旋转描述成已完成实机迁移。v1 的单轴部署较完整，主分支 SO(3) 训练还提到未注册的中间微调，指尖任务的 DAgger 脚本也未全部公开，因而不能承诺逐步骤完全复现全部结果。[6]

DexHand021 社区项目的 12 电机、耦合指节、实测电机模型和相机延迟处理，补充了 Aero 与 16/20 路独立控制手之间的参考。它提供较完整的打印物体、相机校准、部署一致性检查和权重包，适合学习如何把训练环境与实际控制接口对齐。[7]

另有两个应该保留、但不能计为相同硬件成功的项目：

- **Dex-SuperMimic** 将世界模型方法用于 Wuji 手的仿真方块姿态控制，发布 Hand 1/2 权重。仓库中的 real-simulator rollout 指真实物理模拟器相对于学习的世界模型，并不表示真实机械手；公开示例不是七路驱动实机成功。[12]
- **Luwu SpiDexHand RL** 有魔方任务、视觉、求解器和部署集成目录，但 README 明确排除训练输出并要求另行提供权重。仅凭这些目录无法确认完整实机解魔方已经成功。[13]

## 7 针对 GMH15 的判断与实施顺序

GMH15 当前七输入模型把空载实测闭合曲线转换为 15 路理想关节伺服目标。Aero 的先例提示应认真检验受载传动：手指碰到方块后，腱张力、弹簧、摩擦和关节负载共同决定哪个指节继续运动。空载曲线可以作为近似，是否足以表达操纵过程需要通过受载运动验证，不能只凭模型形式断定其一定失效。

建议按以下能力递进验收：

1. **匹配 Aero 的简单任务。** 固定腕、固定方块规格、稳定起始抓姿，先得到单轴可重复转动，并分别测量正转、回转、接触切换与掉落。
2. **建立正确的七路驱动控制接口。** 明确电机指令、可读编码器与仿真执行器的对应关系；测量带载耦合和控制延迟，再决定是否需要更细的腱模型。
3. **保留抓姿附近的有效探索。** 比较名义抓姿附近有界动作与当前全范围增量动作，用真实旋转量、连续时长和掉落率验收，避免只用训练奖励评判。
4. **加入目标姿态与视觉反馈。** 参考 Wuji/LEAP，先做一个轴的转到角度和停稳，再逐步扩大目标范围；每次记录角误差、角速度和连续达标数。
5. **单独验证魔方层间操作。** 需要先找到“固定主体且某根手指能独立推层并复位”的接触构型。整块转动成功不自动保证这类机构能力；允许另一只手、机械臂或桌面辅助时，应明确改变后的系统边界。

Aero 的单轴任务与本工作区随机目标姿态停稳任务不同，七驱动先例不能直接代替 GMH15 的任务验证。已有 GMH15 和虚拟 15 独立输入对照在有限训练预算下均未取得可靠连续目标控制，也不能据此证明七路驱动在机械上不可能。应分别核查可行抓姿、受载传动、任务设计与学习收敛。

## 8 研究问题的回答

**哪些已经成功：** 公开实机案例覆盖单轴旋转、目标姿态控制、连续魔方转层和二阶/三阶解法执行；社区中已有权重和部署资料较完整的实现。

**怎样实现：** 持续旋转通常依靠仿真 RL、稳定抓姿、硬件相符的控制与参数随机化；目标姿态控制加入物体测姿和目标条件；解魔方进一步拆分为离散求解、物理转层、手指复位和换抓，既有 RL 也有模仿学习路线。

**有没有七路驱动：** 有，Aero Hand Open 提供真实方块单轴旋转的明确先例，机构分配很接近 GMH15。本次没有核实到相同七驱动结构完成实机任意姿态停稳或完整解魔方的公开案例；这仍需要针对具体手型和辅助条件验证。

## 来源

[1] Wang, N. 等，2026，Aero Hand Open: A Simulation-Ready Tendon-Driven Hand for Dexterous Manipulation Learning。核对版本 v2。[论文](https://arxiv.org/html/2608.28578v2) · [项目与演示](https://chestnut-robotics.github.io/aero-hand-open/) · [代码](https://github.com/chestnut-robotics/aero-hand-open) · [部署与权重目录](https://github.com/chestnut-robotics/aero-hand-open/tree/main/ros2/src/aero_hand_open_rl) · [实机视频](https://chestnut-robotics.github.io/aero-hand-open/static/videos/rollout-in-real.mp4)

[2] Shaw, K., Agarwal, A., Pathak, D.，2023，LEAP Hand: Low-Cost, Efficient, and Anthropomorphic Hand for Robot Learning。[项目](https://leaphand.com/) · [仿真和部署代码](https://github.com/leap-hand/LEAP_Hand_Sim)

[3] Qi, H. 等，2022，In-Hand Object Rotation via Rapid Motor Adaptation。[论文](https://arxiv.org/abs/2210.04887) · [代码](https://github.com/HaozhiQi/hora)

[4] Allshire, A. 等，2022/2023，DeXtreme: Transfer of Agile In-hand Manipulation from Simulation to Reality。[论文](https://arxiv.org/abs/2210.13702) · [项目](https://dextreme.org/)

[5] Wuji Technology，2026，Wuji-MJLab: RL Training for Wuji Hand Dexterous Manipulation。[代码与实机演示](https://github.com/wuji-technology/wuji-mjlab) · [2026-10-22 权重与物体发布包](https://github.com/wuji-technology/wuji-mjlab/releases/tag/v2026.10.22) · [方块部署文档](https://github.com/wuji-technology/wuji-mjlab/blob/main/src/wuji_mjlab/tasks/reorient/docs/deploy.md)

[6] Msornerrrr，2026，In-Hand Rotation with the LEAP Hand in mjlab: PPO and World-Model RL。[代码、权重与演示](https://github.com/Msornerrrr/in-hand-rotation-mjlab) · [v1 单轴部署分支](https://github.com/Msornerrrr/in-hand-rotation-mjlab/tree/v1)

[7] Chen, W.，2026，dexrobot021-mjlab: In-Hand Spinning with the DexHand021 in mjlab。[代码、权重与实机演示](https://github.com/Chen-WH/dexrobot021-mjlab)

[8] OpenAI 等，2019，Solving Rubik’s Cube with a Robot Hand。[论文](https://arxiv.org/abs/1910.07113) · [环境代码](https://github.com/openai/robogym)；自由度另核对 2018 年 [Learning Dexterous In-Hand Manipulation](https://arxiv.org/abs/1808.00177)。

[9] FINGR，2026，核对 arXiv 2609.33973v3。[论文](https://arxiv.org/html/2609.33973v3) · [项目与演示](https://www.lyt0112.com/projects/FINGR) · [训练代码](https://github.com/EmptyBlueBox/FINGR) · [数据](https://huggingface.co/datasets/EmptyBlue/FINGR)

[10] Higo, Yamakawa, Senoo, Ishikawa，2018，Rubik’s Cube Manipulation。[实验室项目与实机视频](https://www.ishikawa-vision.org/fusion/RubikManipulation/index-e.html)

[11] Li, T. 等，2019，Learning to Solve a Rubik’s Cube with a Dexterous Hand。[论文](https://arxiv.org/abs/1907.11388) · [环境、权重和求解演示](https://github.com/TeaganLi/RubikCube-InHandManipulation)

[12] CumulusAlpha，2026，Dex SuperMimic。[仿真代码与权重](https://github.com/CumulusAlpha/Dex-Supermimic)

[13] BenmaoNeko，2026，Luwu SpiDexHand RL。[代码](https://github.com/BenmaoNeko/Luwu_SpiDexHand_RL)

[14] DLR，2022，Learning Purely Tactile In-Hand Manipulation With a Torque-Controlled Hand。[论文与实机实验](https://arxiv.org/abs/2204.03698)

[15] AnyRotate，2024，实机多轴手内旋转项目。[论文](https://arxiv.org/abs/2405.07391) · [项目与演示](https://maxyang27896.github.io/anyrotate/) · [网页仓库](https://github.com/maxyang27896/anyrotate)
