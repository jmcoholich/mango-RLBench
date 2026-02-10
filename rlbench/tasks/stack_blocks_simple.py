"""
Check out RLBench/rlbench/sim2real/domain_randomization_scene.py
"""

from typing import List
from pyrep.objects.shape import Shape
from pyrep.objects.proximity_sensor import ProximitySensor
from rlbench.backend.task import Task
from rlbench.backend.conditions import DetectedCondition, NothingGrasped
from rlbench.backend.spawn_boundary import SpawnBoundary
from numpy import pi as PI
from numpy.linalg import norm

WALLS = ['Roof', 'Wall1', 'Wall2', 'Wall3', 'Wall4', "Floor", "ResizableFloor_5_25_visibleElement", "diningTable_visible", "diningTable"]

class StackBlocksSimple(Task):

    def init_task(self) -> None:
        self.boundary = SpawnBoundary([Shape('boundary')])
        self.pick_block = Shape('pick_block')
        self.stack_block = Shape('stack_block')
        self.register_graspable_objects([self.pick_block])

        self.success_sensor = ProximitySensor('stack_success')
        self.register_success_conditions([
            DetectedCondition(self.pick_block, self.success_sensor),
            NothingGrasped(self.robot.gripper),
        ])

        # set the visual properties of the scene
        self._walls = [Shape(name) for name in WALLS]
        for obj in self._walls:
            obj.set_renderable(False)

    def init_episode(self, index: int) -> List[str]:
        self._variation_index = index
        self.boundary.clear()
        self.boundary.sample(self.pick_block, min_rotation=(0, 0, -PI/4), max_rotation=(0, 0, PI/4), min_distance=0.1)
        self.boundary.sample(self.stack_block, min_rotation=(0, 0, -PI/4), max_rotation=(0, 0, PI/4), min_distance=0.1)

        # verify the pick block is not too close to the stack block
        pick_pos = self.pick_block.get_position()
        stack_pos = self.stack_block.get_position()
        while norm(pick_pos - stack_pos) < 0.1:
            self.pick_block.set_orientation([0, 0, 0])  # reset so it doesn't get rotated further. Might not need to do this idk?
            self.boundary.sample(self.pick_block, min_rotation=(0, 0, -PI/4), max_rotation=(0, 0, PI/4))
            pick_pos = self.pick_block.get_position()

        return ['stack the blue block on the pink block']

    def variation_count(self) -> int:
        return 1

    def base_rotation_bounds(self):
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

    def is_static_workspace(self):
        return True
