"""
Check out RLBench/rlbench/sim2real/domain_randomization_scene.py
"""

from typing import List
from pyrep.objects.shape import Shape
from pyrep.objects.proximity_sensor import ProximitySensor
from rlbench.const import colors
from rlbench.backend.task import Task
from rlbench.backend.conditions import DetectedCondition, GraspedCondition
from rlbench.backend.spawn_boundary import SpawnBoundary
from pyrep.backend import sim
import random

WALLS = ['Roof', 'Wall1', 'Wall2', 'Wall3', 'Wall4', "Floor", "ResizableFloor_5_25_visibleElement", "diningTable_visible", "diningTable"]

class PickUpCoke(Task):

    def init_task(self) -> None:
        self.coke = Shape('coke')
        self.coke_visual = Shape('coke_visual')
        self.success_detector = ProximitySensor('success')
        self.boundary = SpawnBoundary([Shape('boundary')])
        self.register_graspable_objects([self.coke])
        self.register_success_conditions([
            DetectedCondition(self.coke, self.success_detector),
            GraspedCondition(self.robot.gripper, self.coke),
        ])

        # set the visual properties of the scene
        self._walls = [Shape(name) for name in WALLS]
        for obj in self._walls:
            obj.set_renderable(False)

    def init_episode(self, index: int) -> List[str]:
        self._variation_index = index
        self.boundary.clear()
        self.boundary.sample(self.coke, min_rotation=(0, 0, 0), max_rotation=(0, 0, 0))

        # I want the goal to be directly above the coke can
        # I can't just make the goal a child of the coke can because then the goal will move with the coke can
        pos = self.coke.get_position()
        pos[2] += 0.25
        self.success_detector.set_position(pos)
        self.coke_visual.set_orientation([0, 0, random.uniform(0, 2 * 3.14159)])
        return ['pick up the coke can']

    def variation_count(self) -> int:
        return 1

    def base_rotation_bounds(self):
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

    def is_static_workspace(self):
        return True
