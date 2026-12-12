import runpy
from task import ContinuousPose
from isaacgymenvs.tasks import isaacgym_task_map
isaacgym_task_map['GMH15Cube'] = ContinuousPose
runpy.run_module('isaacgymenvs.train',run_name='__main__')
