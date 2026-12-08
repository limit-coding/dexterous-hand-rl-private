# GMH15 立方体任务

适配包包含 GMH15 任务源码、三套任务配置和任务注册补丁。安装前，在仓库根目录准备 SimToolReal 的 `313d5aea1f507c6cfe097b672b62945d7b0bbff5` 干净检出，并配置其 Isaac Gym 运行环境。

```sh
git clone https://github.com/tylerlum/simtoolreal.git simtoolreal
git -C simtoolreal checkout 313d5aea1f507c6cfe097b672b62945d7b0bbff5
git -C simtoolreal apply --check "$PWD/patches/simtoolreal_gmh15/register-task.patch"
cp patches/simtoolreal_gmh15/isaacgymenvs/tasks/*.py simtoolreal/isaacgymenvs/tasks/
cp patches/simtoolreal_gmh15/isaacgymenvs/cfg/task/*.yaml simtoolreal/isaacgymenvs/cfg/task/
git -C simtoolreal apply "$PWD/patches/simtoolreal_gmh15/register-task.patch"
PYTHONPATH="$PWD" python simtoolreal_runs/prepare_gmh15.py
```

`prepare_gmh15.py` 使用仓库已有的厂商模型生成本地 URDF、网格和控制映射。[SimToolReal 实验记录](../../docs/SIMTOOLREAL_GMH15.md) 提供训练与评测背景。
