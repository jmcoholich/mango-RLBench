"""
python convert_to_real_demo_format.py --raw_demos_path $SAVE_PATH --output_path $TRANSLATED_DEMOS_PATH

Our real demos file pkl keys are:
cartesian_pose_cmd
arm_action
gripper_action
gripper_state
eef_quat
eef_pos
eef_pose
joint_pos
rgb_frames
depth_frames
timestamp
controller_type
controller_cfg

The low dim obs from the rlbench keys are:
        (Nones) self.left_shoulder_rgb = left_shoulder_rgb
                self.left_shoulder_depth = left_shoulder_depth
                self.left_shoulder_mask = left_shoulder_mask
                self.left_shoulder_point_cloud = left_shoulder_point_cloud
                self.right_shoulder_rgb = right_shoulder_rgb
                self.right_shoulder_depth = right_shoulder_depth
                self.right_shoulder_mask = right_shoulder_mask
                self.right_shoulder_point_cloud = right_shoulder_point_cloud
                self.overhead_rgb = overhead_rgb
                self.overhead_depth = overhead_depth
                self.overhead_mask = overhead_mask
                self.overhead_point_cloud = overhead_point_cloud
                self.wrist_rgb = wrist_rgb
                self.wrist_depth = wrist_depth
                self.wrist_mask = wrist_mask
                self.wrist_point_cloud = wrist_point_cloud
                self.front_rgb = front_rgb
                self.front_depth = front_depth
                self.front_mask = front_mask
                self.front_point_cloud = front_point_cloud

        self.joint_velocities = joint_velocities
        self.joint_positions = joint_positions
        self.joint_forces = joint_forces
        self.gripper_open = gripper_open  # 1 or 0
        self.gripper_pose = gripper_pose  # size 7 vector
        self.gripper_matrix = gripper_matrix  # 4x4 matrix
        self.gripper_joint_positions = gripper_joint_positions  # vector is size 2 (two gripper motors)
        self.gripper_touch_forces = gripper_touch_forces
        self.task_low_dim_state = task_low_dim_state  # this is just a concatenation of states for use in RL
        self.misc = misc

Where misc contains
        (camera info)
            left_shoulder_camera_extrinsics
            left_shoulder_camera_intrinsics
            left_shoulder_camera_near
            left_shoulder_camera_far
            right_shoulder_camera_extrinsics
            right_shoulder_camera_intrinsics
            right_shoulder_camera_near
            right_shoulder_camera_far
            overhead_camera_extrinsics
            overhead_camera_intrinsics
            overhead_camera_near
            overhead_camera_far
            front_camera_extrinsics
            front_camera_intrinsics
            front_camera_near
            front_camera_far
            wrist_camera_extrinsics
            wrist_camera_intrinsics
            wrist_camera_near
            wrist_camera_far
        variation_index
        joint_position_action*********


"""

import argparse
import pickle as pkl
from pyrep.robots.arms.panda import Panda
from franka_fk import franka_fk
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
import deoxys_transform_utils as transform_utils

ROTATION_VELOCITY_LIMIT = 0.5
TRANSLATION_VELOCITY_LIMIT = 0.1


def main(real_path, sim_path):
    with open(real_path, 'rb') as f:
        real_demo = pkl.load(f)
    real_eef_rot = np.array([R.from_matrix(x[:3, :3]).as_rotvec() for x in real_demo['eef_pose'][1:]])
    real_eef_pose = np.concatenate([real_demo['eef_pos'].squeeze()[1:], real_eef_rot], axis=1)

    # this has no clipping applied.
    real_eef_rot_cmd_unclipped = np.array([R.from_quat(x[3:]).as_rotvec() for x in real_demo['cartesian_pose_cmd'][:-1]])
    real_eef_pose_cmd_unclipped = np.concatenate([real_demo['cartesian_pose_cmd'][:-1, :3], real_eef_rot_cmd_unclipped], axis=1)

    # The actual actions are deltas with clipping applied. I can add them back to the initial position to get the commanded position.
    real_eef_pos_cmd = (real_demo['eef_pos'].squeeze() + real_demo['arm_action'][:, :3])[:-1]
    # For the angles, I need to convert them back into matrices then multiply them, then back to axis angle
    cmd_delta_mat = [R.from_rotvec(x).as_matrix() for x in real_demo['arm_action'][:, 3:6]]
    # real_eef_rot_cmd = (cmd_delta_mat @ real_demo['eef_pose'][:, :3, :3])[:-1]
    real_eef_rot_cmd = (cmd_delta_mat @ real_demo['eef_pose'][:, :3, :3])[:-1]
    real_eef_rot_cmd = np.array([R.from_matrix(x).as_rotvec() for x in real_eef_rot_cmd])
    real_eef_pose_cmd = np.concatenate([real_eef_pos_cmd, real_eef_rot_cmd], axis=1)

    with open(sim_path, 'rb') as f:
        sim_demo = pkl.load(f)
    sim_joint_pos_actions = np.array([sim_demo[i].misc['joint_position_action'][:-1] for i in range(1, len(sim_demo))])
    sim_gripper_actions = np.array([sim_demo[i].misc['joint_position_action'][-1:] for i in range(1, len(sim_demo))])
    sim_joint_pos = np.array([sim_demo[i].joint_positions for i in range(1, len(sim_demo))])

    sim_eef_mat_actions = np.array([franka_fk(x) for x in sim_joint_pos_actions])
    sim_eef_mat_actual = np.array([franka_fk(x) for x in sim_joint_pos])
    sim_eef_rot = np.array([R.from_matrix(x[:3, :3]).as_rotvec() for x in sim_eef_mat_actual])
    sim_eef_rot_cmd = np.array([R.from_matrix(x[:3, :3]).as_rotvec() for x in sim_eef_mat_actions])
    sim_eef_pos = sim_eef_mat_actual[:, :3, 3]
    sim_eef_pos_cmd = sim_eef_mat_actions[:, :3, 3]

    sim_eef_pose = np.concatenate([sim_eef_pos, sim_eef_rot], axis=1)
    sim_eef_pose_cmd = np.concatenate([sim_eef_pos_cmd, sim_eef_rot_cmd], axis=1)

    # plot pose vs cmd pose in 3 x 2 subplots
    labels = ['x', 'y', 'z', 'rx', 'ry', 'rz']
    fig, axs = plt.subplots(3, 2)
    # first column will be positions
    for i in range(3):
        axs[i, 0].plot(real_eef_pose[:, i], label='real_actual')
        axs[i, 0].plot(real_eef_pose_cmd[:, i], ':', label='real_cmd')
        axs[i, 0].plot(real_eef_pose_cmd_unclipped[:, i], ':', label='real_cmd_unclipped')
        axs[i, 0].plot(sim_eef_pose[:, i], label='sim_actual')
        axs[i, 0].plot(sim_eef_pose_cmd[:, i], ':', label='sim_cmd')
        axs[i, 0].set_title(f'{labels[i]}')
        # axs[i, 0].xlabel('Steps')
        # axs[i, 0].ylabel('Meters')
        axs[i, 0].grid()
        axs[i, 0].legend()
        # y label should "Meters"
        axs[i, 0].set_ylabel('Meters')
        if i == 2:
            axs[i, 0].set_xlabel('Timesteps')

    # second column will be rotations
    for i in range(3, 6):
        axs[i-3, 1].plot(real_eef_pose[:, i], label='real_actual')
        axs[i-3, 1].plot(real_eef_pose_cmd[:, i], ':', label='real_cmd')
        axs[i-3, 1].plot(real_eef_pose_cmd_unclipped[:, i], ':', label='real_cmd_unclipped')
        axs[i-3, 1].plot(sim_eef_pose[:, i], label='sim_actual')
        axs[i-3, 1].plot(sim_eef_pose_cmd[:, i], ':', label='sim_cmd')
        axs[i-3, 1].set_title(f'{labels[i]}')
        # axs[i-3, 1].xlabel('Steps')
        # axs[i-3, 1].ylabel('Radians')
        axs[i-3, 1].grid()
        axs[i-3, 1].legend()
        # y label should "Radians"
        axs[i-3, 1].set_ylabel('Axis-Angle Vector Component')
        if i == 5:
            axs[i-3, 1].set_xlabel('Timesteps')

    fig.suptitle("Real and Sim Commanded/Actual EEF Pose (5 Hz)")
    # fig.legend()
    fig.show()

    # now compute sim actions
    target_mats = sim_eef_mat_actions
    current_mats = np.array([franka_fk(sim_demo[i].joint_positions) for i in range(len(sim_demo) - 1)])
    sim_actions, _, _ = convert_sim_actions(target_mats, current_mats)

    # plot sim actions vs real actions
    fig, axs = plt.subplots(3, 2)
    labels = ['x', 'y', 'z', 'rx', 'ry', 'rz']
    for i in range(6):
        axs[i%3, i//3].plot(sim_actions[:, i], label='sim')
        axs[i%3, i//3].plot(real_demo['arm_action'][:-1, i], label='real')
        axs[i%3, i//3].set_title(f'{labels[i]}')
        axs[i%3, i//3].grid()
        axs[i%3, i//3].legend()
        if i in {2, 5}:
            axs[i%3, i//3].set_xlabel('Timesteps')
        if i < 3:
            axs[i%3, i//3].set_ylabel('Delta Position (Meters)')
        else:
            axs[i%3, i//3].set_ylabel('Axis-Angle Delta')
    fig.suptitle("Real and Sim Clipped Delta Actions (5 Hz)")
    fig.show()

    # plot gripper state/actions
    fig, axs = plt.subplots(2, 1)
    fig.suptitle("Gripper State and Action")
    axs[0].plot(real_demo['gripper_action'][:-1], label='Real')
    axs[0].plot([sim_demo[i].misc['joint_position_action'][7] for i in range(1, len(sim_demo))], label='Sim')
    axs[0].set_title('Gripper Action')
    axs[0].set_ylabel('Gripper Action (no units)')
    axs[0].legend()
    axs[0].grid()
    axs[1].plot(real_demo['gripper_state'][1:], label='Real')
    axs[1].plot([sim_demo[i].gripper_open * 0.1 for i in range(1, len(sim_demo))], label='Sim "Gripper Open" variable / 10')
    axs[1].plot([sim_demo[i].gripper_joint_positions[0] for i in range(1, len(sim_demo))], label='Sim Gripper Joint Pos 0')
    axs[1].plot([sim_demo[i].gripper_joint_positions[1] for i in range(1, len(sim_demo))], label='Sim Gripper Joint Pos 1')
    axs[1].set_title('Gripper State')
    axs[1].set_ylabel('Gripper State (m)')
    axs[1].legend()
    axs[1].set_xlabel('Timesteps')
    axs[1].grid()
    fig.show()
    breakpoint()

def convert_sim_actions(target_mats, current_mats):
    actions = []
    actions_no_clip = []
    current_quats = []
    for target_mat, current_mat in zip(target_mats, current_mats):
        target_pos, target_quat = transform_utils.mat2pose(target_mat)
        # target_pos, target_quat = target_pose[:3], target_pose[3:]

        current_pos, current_quat = transform_utils.mat2pose(current_mat)
        # current_pos, current_quat = current_pose[:3], current_pose[3:]

        # below is copied exactly from /home/jcoholich/openteach/openteach/components/operators/franka.py
        ########################################
        pose_error = transform_utils.get_pose_error(target_pose=target_mat, current_pose=current_mat)

        if np.dot(target_quat, current_quat) < 0.0:
            current_quat = -current_quat
        quat_diff = transform_utils.quat_distance(target_quat, current_quat)
        axis_angle_diff = transform_utils.quat2axisangle(quat_diff)

        action_pos = pose_error[:3]
        action_axis_angle = axis_angle_diff.flatten()

        action_pos_no_clip = action_pos.copy()  # except this
        action_axis_angle_no_clip = action_axis_angle.copy()  # except this
        action_no_clip = action_pos_no_clip.tolist() + action_axis_angle_no_clip.tolist()  # except this
        actions_no_clip.append(action_no_clip)  # except this

        action_pos, _ = transform_utils.clip_translation(action_pos, TRANSLATION_VELOCITY_LIMIT)
        action_axis_angle = np.clip(action_axis_angle, -ROTATION_VELOCITY_LIMIT, ROTATION_VELOCITY_LIMIT)
        action = action_pos.tolist() + action_axis_angle.tolist()
        actions.append(action) # except this
        current_quats.append(current_quat)  # except this
        if not actions_no_clip == actions:
            raise ValueError("Sim actions above the clipping threshold")
            breakpoint()
        ########################################
    actions = np.array(actions)
    actions_no_clip = np.array(actions_no_clip)
    return actions, actions_no_clip, current_quats


if __name__ == '__main__':
    real_path = '/data3/raw_robot_data/coke_demos/demonstration_4/demo_4.pkl'
    sim_path = '/data3/rlbench_demos/coke_syn_demos/pick_up_coke/variation0/episodes/episode0/low_dim_obs.pkl'
    main(real_path, sim_path)
