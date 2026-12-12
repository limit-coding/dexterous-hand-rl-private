import runpy
from task import SymmetricCycle
from isaacgymenvs.tasks import isaacgym_task_map
isaacgym_task_map['GMH15Cube'] = SymmetricCycle
runpy.run_module('isaacgymenvs.train',run_name='__main__')
