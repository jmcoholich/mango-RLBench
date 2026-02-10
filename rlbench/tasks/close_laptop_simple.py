"""
Check out RLBench/rlbench/sim2real/domain_randomization_scene.py
"""

from typing import List
from pyrep.objects.shape import Shape
from pyrep.objects.joint import Joint
from pyrep.objects.dummy import Dummy
from rlbench.backend.task import Task
from rlbench.backend.conditions import JointCondition
from rlbench.backend.spawn_boundary import SpawnBoundary
from numpy import pi as PI
from numpy import random

WALLS = ['Roof', 'Wall1', 'Wall2', 'Wall3', 'Wall4', "Floor", "ResizableFloor_5_25_visibleElement", "diningTable_visible", "diningTable"]

class CloseLaptopSimple(Task):

    def init_task(self) -> None:
        self.boundary = SpawnBoundary([Shape('boundary')])
        self.joint = Joint('joint')
        self.laptop = Shape('base')
        self.waypoints = [Dummy(f'waypoint{i}') for i in range(5)]

        # need to close from -30 to 103 degrees which is how many total degrees? 133
        self.register_success_conditions([JointCondition(Joint('joint'), 133*(PI/180))])

        # set the visual properties of the scene
        self._walls = [Shape(name) for name in WALLS]
        for obj in self._walls:
            obj.set_renderable(False)

    def init_episode(self, index: int) -> List[str]:
        self._variation_index = index
        self.boundary.clear()
        self.boundary.sample(self.laptop, min_rotation=(0, 0, 0), max_rotation=(0, 0, PI*2))
        current_joint = self.joint.get_joint_position()
        # max and min should be 0 to 20 deg
        # delta = random.uniform(0.1, 0.5) * 0  # start or max -0.523, change up to min ~1.396 rad by adding delta
        self.joint.set_joint_position(random.uniform(0, 20) * (PI/180))

        # # if laptop.orientation is positive, we should flip waypoints 180 about z
        # if self.laptop.get_orientation()[2] > 0:
        #     for wp in self.waypoints:
        #         x, y, z  = wp.get_orientation()
        #         wp.set_orientation([x, y, z + PI])
        for wp in self.waypoints[1:]:  # don't rotate waypoint 0, which is just used to close gripper
            # don't rotate the last waypoint since this just causes extra motion
            x, y, z  = wp.get_orientation()
            wp.set_orientation([x, y, z + PI])

        return ['close the laptop']

    def step(self) -> None:
        # check if laptop is close to being closed and snap it shut
        if self.joint.get_joint_position() >= 90*(PI/180) and self.joint.get_joint_position() < 102*(PI/180):
            self.joint.set_joint_position(104*(PI/180), disable_dynamics=True)

    def variation_count(self) -> int:
        return 1

    def base_rotation_bounds(self):
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)

    def is_static_workspace(self):
        return True
