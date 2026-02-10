import argparse
import pickle as pkl
from franka_fk import franka_fk
import numpy as np
import matplotlib.pyplot as plt
import os
from analyze_sim_and_real_demos import convert_sim_actions
from deoxys_transform_utils import mat2pose
from visualize_generated_demos import create_video
from tqdm import tqdm
from process_demos import process_seg


# ROTATION_VELOCITY_LIMIT = 0.5
# TRANSLATION_VELOCITY_LIMIT = 0.1


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw_demos_path', type=str, required=True, help='Path to raw demos')
    parser.add_argument('--output_path', type=str, required=True, help='Path to save translated demos')
    parser.add_argument('--make_videos', action='store_true', help='Generate a video of the demo and save it in the same folder')
    parser.add_argument('--max', type=int, default=None, help='Max number of demos to convert (for checking huge datasets)')
    return parser.parse_args()


def main():
    args = get_args()
    demo_args = []
    video_args = []

    task_name =  os.path.basename(os.path.normpath(args.raw_demos_path))

    if not os.path.exists(args.output_path):
        os.makedirs(args.output_path)
    print(f"\nConverting demos saved in: '{args.raw_demos_path}'\nSaving to: '{args.output_path}'\n")
    demo_number = 0

    epis_dir = os.path.join(args.raw_demos_path, 'variation0', "episodes")
    episode_folders = [os.path.join(epis_dir, f) for f in os.listdir(epis_dir) \
        if os.path.isdir(os.path.join(epis_dir, f))]

    print(f"\t\tFound {len(episode_folders)} episodes.")

    for episode_folder in episode_folders:
        demo_args.append((episode_folder, os.path.join(args.output_path, f"demo_{task_name}_SIM_{demo_number:03d}.pkl")))
        # process_demo(episode_folder, os.path.join(args.output_path, f"demo_{demo_number}.pkl"))
        if args.make_videos:
            video_args.append((episode_folder, os.path.join(args.output_path, f"demo_{task_name}_{demo_number:03d}.mp4")))
            # create_video(episode_folder, os.path.join(args.output_path, f"demo_{demo_number}.mp4"), frame_rate=10)
        demo_number += 1


    print()
    for i in tqdm(range(len(demo_args)), desc="Processing demos"):  # TODO add multiprocessing
        if os.path.exists(demo_args[i][1]):
            # breakpoint()
            print(f"Demo {i} already exists. Skipping.")
            continue
        process_demo(demo_args[i][0], demo_args[i][1])
        if args.make_videos:
            create_video(video_args[i][0], video_args[i][1], frame_rate=10)
        if args.max is not None and i >= args.max:
            break
    print()


def process_demo(path, output_path):
    """
    Our real demos file pkl keys are:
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
    """
    output = {}
    with open(os.path.join(path, 'low_dim_obs.pkl'), 'rb') as f:
        sim_demo = pkl.load(f)
    n = len(sim_demo)
    joint_pos_action = [  # last value is gripper action
        sim_demo[i].misc['joint_position_action'][:-1] for i in range(1, n)
        ]
    output['cartesian_pose_cmd'] = np.array([franka_fk(x) for x in joint_pos_action]).astype(np.float32)
    output['joint_pos'] = [sim_demo[i].joint_positions for i in range(n - 1)]
    current_mats = [franka_fk(output['joint_pos'][i]) for i in range(n - 1)]
    actions, _, current_quats = convert_sim_actions(output['cartesian_pose_cmd'], current_mats)


    output['arm_action'] = actions
    output['gripper_action'] = np.array([  # map from 1, 0 to -1, 1
        (-sim_demo[i].misc['joint_position_action'][7] + 0.5) * 2 for i in range(1, n)
        ]).astype(np.int64)
    output['gripper_state'] = np.array([  # map from 1, 0 to -1, 1
        np.mean(sim_demo[i].gripper_joint_positions) for i in range(len(sim_demo) - 1)
        ])

    # convert current_mats to eef_quat, eef_pos, eef_pose
    output['eef_quat'] = []
    output['eef_pos'] = []
    for mat in current_mats:
        pos, _ = mat2pose(mat)
        output['eef_pos'].append(pos)
    output['eef_quat'] = np.array(current_quats).astype(np.float32)
    output['eef_pos'] = np.array(output['eef_pos'])
    output['eef_pose'] = np.array(current_mats).astype(np.float32)
    output['timestamp'] = None
    output['controller_type'] = "RLBench"
    output['controller_cfg'] = "RLBench"

    # now load rgb frames and depth frames
    # skip depth frames for now. I'm not using them and the sim depth frames are in a different format
    # (they are in rgb in sim but single channel from real data)
    rgb_frames = []
    masks = []
    # depth_frames = []
    cams = ["wrist", "left_shoulder"]
    # cams = [
    #     "wrist", "left_shoulder", "right_shoulder", "overhead", "front", "wrist"
    # ]
    cam_paths = [os.path.join(path, f"{cam}_rgb") for cam in cams]
    # if the cam folder doesn't exist, remove it
    # cam_paths = [cam_path for cam_path in cam_paths if os.path.exists(cam_path)]
    for i in range(n - 1):
        rgb_frames.append([
            plt.imread(os.path.join(cam_path, f"{i}.png")) for cam_path in cam_paths
        ])
        masks.append([process_seg(
            os.path.join(cam_path[:-4] + '_mask', f"{i}.png"),
            rgb_path=os.path.join(cam_path, f"{i}.png"),
            ) for cam_path in cam_paths])

    # convert to BGR and uint8
    output['rgb_frames'] = (np.array(rgb_frames)[..., ::-1] * 255).astype(np.uint8)
    output['masks'] = np.array(masks).astype(np.uint8)

    # prepend one dummy camera view to match real demos shape
    dummy_rgb = np.zeros_like(output['rgb_frames'][:, 0])
    dummy_mask = np.zeros_like(output['masks'][:, 0])

    output['rgb_frames'] = np.concatenate([dummy_rgb[:, None], output['rgb_frames']], axis=1)
    output['masks'] = np.concatenate([dummy_mask[:, None], output['masks']], axis=1)

    # save the output
    with open(output_path, 'wb') as f:
        pkl.dump(output, f)


if __name__ == '__main__':
    main()
