import runpy
from axis_task import EpisodeAxis
from isaacgymenvs.tasks import isaacgym_task_map

isaacgym_task_map['GMH15Cube'] = EpisodeAxis
runpy.run_module('isaacgymenvs.train', run_name='__main__')
