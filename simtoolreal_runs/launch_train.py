"""Launch the upstream SAPG trainer with recorded, resource-sized overrides."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="GMH15Cube")
parser.add_argument("--control", default="measured7")
parser.add_argument("--num-envs", type=int, default=768)
parser.add_argument("--epochs", type=int, default=1000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--initial-tolerance", type=float, default=None,
                    help="GMH15Cube legacy default 10; GMH15CubeV2 uses its yaml value")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--checkpoint", type=Path, default=None,
                    help="Resume from an rl_games checkpoint; --epochs is the total, epoch count is restored")
parser.add_argument("--override", action="append", default=[],
                    help="Extra hydra override, e.g. task.env.actionMode=residual")
args = parser.parse_args()
if args.num_envs % 6:
    raise ValueError("SAPG requires six equal exploration groups")
args.output.mkdir(parents=True, exist_ok=True)
minibatch = args.num_envs * 4
command = [
    sys.executable, "-m", "isaacgymenvs.train",
    f"task={args.task}", "train=SimToolRealLSTMAsymmetricPPO",
    "headless=true", "force_render=false", "capture_video=false", "wandb_activate=false",
    f"seed={args.seed}", f"task.env.numEnvs={args.num_envs}",
    f"train.params.config.minibatch_size={minibatch}",
    f"train.params.config.central_value_config.minibatch_size={minibatch}",
    f"train.params.config.max_epochs={args.epochs}",
    "train.params.config.save_frequency=100", "train.params.config.save_best_after=10",
    "train.params.config.good_reset_boundary=0", "task.env.goodResetBoundary=0",
    "train.params.config.use_others_experience=lf",
    "train.params.config.off_policy_ratio=1.0",
    "train.params.config.expl_type=mixed_expl_learn_param",
    "train.params.config.expl_reward_type=entropy",
    f"train.params.config.expl_coef_block_size={args.num_envs//6}",
    "train.params.config.expl_reward_coef_scale=0.002",
    "train.params.network.space.continuous.fixed_sigma=coef_cond",
    f"experiment=00_{args.task}_{args.control}_s{args.seed}",
    f"hydra.run.dir={args.output.resolve()}", "hydra.job.chdir=true",
]
if args.checkpoint is not None:
    command.append(f"checkpoint={args.checkpoint.resolve()}")
if args.task == "GMH15Cube":
    command.append(f"task.env.control={args.control}")
    tolerance = 10 if args.initial_tolerance is None else args.initial_tolerance
    command.append(f"+task.env.initialToleranceDegrees={tolerance}")
    command.append("+task.env.toleranceCurriculumInterval=500")
elif args.task in ("GMH15CubeV2", "GMH15CubeSpin"):
    command.append(f"task.env.control={args.control}")
    if args.initial_tolerance is not None:
        command.append(f"task.env.initialToleranceDegrees={args.initial_tolerance}")
    command.extend(args.override)
else:
    command.extend([
        "task.env.enableCameraSensors=false", "task.env.capture_video=false",
        "task.env.objectScaleNoiseMultiplierRange=[0.9,1.1]",
        "task.env.forceConsecutiveNearGoalSteps=true",
        "task.env.forceScale=20", "task.env.torqueScale=2.0",
    ])
(args.output / "launch.json").write_text(json.dumps({
    "command": command,
    "upstream_commit": "313d5aea1f507c6cfe097b672b62945d7b0bbff5",
    "planned_transitions": args.num_envs * 16 * args.epochs,
    "changes": "Six SAPG groups and full LSTM/critic retained. Batch and run length sized for available GPU. GMH15 uses a separate fixed-palm cube task.",
}, indent=2))
subprocess.run(command, check=True)
(args.output / "DONE").write_text("trainer exited successfully\n")
