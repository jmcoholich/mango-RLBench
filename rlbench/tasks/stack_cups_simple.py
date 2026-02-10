"""
Check out RLBench/rlbench/sim2real/domain_randomization_scene.py
"""

from typing import List
from pyrep.objects.shape import Shape
from pyrep.objects.proximity_sensor import ProximitySensor
from rlbench.backend.task import Task
from rlbench.backend.conditions import DetectedCondition, NothingGrasped
from rlbench.backend.spawn_boundary import SpawnBoundary
from numpy.linalg import norm

WALLS = ['Roof', 'Wall1', 'Wall2', 'Wall3', 'Wall4', "Floor", "ResizableFloor_5_25_visibleElement", "diningTable_visible", "diningTable"]

class StackCupsSimple(Task):

    def init_task(self) -> None:
        self.boundary = SpawnBoundary([Shape('boundary')])
        self.pick_cup = Shape('cup1')
        self.stack_cup = Shape('cup2')
        self.pick_cup_visual = Shape('cup1_visual')
        self.stack_cup_visual = Shape('cup2_visual')

        self.register_graspable_objects([self.pick_cup])

        self.success_sensor = ProximitySensor('success_sensor')
        self.register_success_conditions([
            DetectedCondition(self.pick_cup, self.success_sensor),
            NothingGrasped(self.robot.gripper),
        ])


        # set the visual properties of the scene
        self._walls = [Shape(name) for name in WALLS]
        for obj in self._walls:
            obj.set_renderable(False)

    def init_episode(self, index: int) -> List[str]:
        self._variation_index = index
        self.boundary.clear()
        self.boundary.sample(self.pick_cup, min_rotation=(0, 0, 0), max_rotation=(0, 0, 0), min_distance=0.1)
        self.boundary.sample(self.stack_cup, min_rotation=(0, 0, 0), max_rotation=(0, 0, 0), min_distance=0.1)

        # verify the pick block is not too close to the stack block
        pick_pos = self.pick_cup.get_position()
        stack_pos = self.stack_cup.get_position()
        while norm(pick_pos - stack_pos) < 0.1:
            self.boundary.sample(self.pick_cup, min_rotation=(0, 0, 0), max_rotation=(0, 0, 0))
            pick_pos = self.pick_cup.get_position()

        return ['stack the orange cup inside the green cup']

    def variation_count(self) -> int:
        return 1

    def base_rotation_bounds(self):
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

    def is_static_workspace(self):
        return True
