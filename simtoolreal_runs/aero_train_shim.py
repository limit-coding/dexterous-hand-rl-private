"""Run playground's train_jax_ppo.py on JAX 0.12, which removed jax.device_put_replicated.

brax 0.14 still calls it once to put the training state on the pmap devices. A
stack along a leading device axis is what pmap expects for its inputs.
"""
import importlib.util
import runpy
import sys
from types import ModuleType

import jax
import jax.numpy as jnp


def device_put_replicated(x, devices):
    n = len(devices)
    return jax.tree.map(lambda a: jax.device_put(jnp.stack([jnp.asarray(a)] * n), devices[0]), x)


jax.device_put_replicated = device_put_replicated
# The pinned entry point imports this optional logger even with TensorBoard
# selected. Leave the import error in place if W&B was explicitly requested.
if importlib.util.find_spec("wandb") is None and not any(
    arg == "--use_wandb" or arg.startswith("--use_wandb=") for arg in sys.argv[1:]
):
    sys.modules["wandb"] = ModuleType("wandb")
sys.argv = ["train_jax_ppo.py", *sys.argv[1:]]
runpy.run_path("learning/train_jax_ppo.py", run_name="__main__")
