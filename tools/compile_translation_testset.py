"""
Compiles test set from the samples collected in CUT_testset_generation/dataset with structure

testA will be all the sim_img.png + processed segmentations and testB will be all the real_img_0.png (resized).

python compile_CUT_testset.py --output_path /home/jcoholich/demo_translate/datasets/with_wrist_coke

"""
import argparse
import os
import shutil
import numpy as np
from tqdm import tqdm
import cv2

from process_demos import process_seg
from vis_segs import vis_seg

IMG_SIZE = 256


def process_real_img(real_img_path, output_path):
    # load, center crop, and resize real image
    real_img = cv2.imread(real_img_path)
    # resize to 640 x 360
    real_img = cv2.resize(real_img, (640, 360))
    real_img = real_img[:, 140:500, :]
    real_img = cv2.resize(real_img, (IMG_SIZE, IMG_SIZE))
    cv2.imwrite(output_path, real_img)


def main():
    parser = argparse.ArgumentParser(description="Compile test set for CUT")
    parser.add_argument("--output_path", type=str, required=True)
    args = parser.parse_args()

    # get number of samples
    root_dir = '../CUT_testset_generation/dataset'
    samples = os.listdir(root_dir)
    exclude = [
        "sample_999",
        "sample_fix_start_pose",
    ]
    samples = [s for s in samples if s not in exclude]

    # make dirs
    test_wrist_A_path = os.path.join(args.output_path, 'test_wristA')
    test_wrist_B_path = os.path.join(args.output_path, 'test_wristB')
    test_front_rand_A_path = os.path.join(args.output_path, 'test_front_randA')
    test_front_rand_B_path = os.path.join(args.output_path, 'test_front_randB')
    test_front_fixed_A_path = os.path.join(args.output_path, 'test_front_fixedA')
    test_front_fixed_B_path = os.path.join(args.output_path, 'test_front_fixedB')

    if not os.path.exists(test_wrist_A_path):
        os.makedirs(test_wrist_A_path)
    if not os.path.exists(test_wrist_B_path):
        os.makedirs(test_wrist_B_path)
    if not os.path.exists(test_front_rand_A_path):
        os.makedirs(test_front_rand_A_path)
    if not os.path.exists(test_front_rand_B_path):
        os.makedirs(test_front_rand_B_path)
    if not os.path.exists(test_front_fixed_A_path):
        os.makedirs(test_front_fixed_A_path)
    if not os.path.exists(test_front_fixed_B_path):
        os.makedirs(test_front_fixed_B_path)

    # copy images
    for i in tqdm(range(0, 128), desc="Creating test set"):
        # if i < 25:
        #     testA_path = test_in_dist_A_path
        #     testB_path = test_in_dist_B_path
        #     output_idx = i
        # else:
        #     testA_path = test_out_dist_A_path
        #     testB_path = test_out_dist_B_path
        #     output_idx = i - 25
        sample_dir = os.path.join(root_dir, f"sample_{i}")
        if not os.path.exists(sample_dir):
            raise FileNotFoundError(f"{sample_dir} not found.")

        process_real_img(
            os.path.join(sample_dir, 'real_img_0.png'),
            os.path.join(test_front_rand_B_path, f"{i}.png"),
            )
        process_real_img(
            os.path.join(sample_dir, 'real_wrist_img.png'),
            os.path.join(test_wrist_B_path, f"{i}.png"),
            )

        shutil.copy(
            os.path.join(sample_dir, 'sim_front_cam.png'),
            os.path.join(test_front_rand_A_path, f"{i}.png"),
            )
        shutil.copy(
            os.path.join(sample_dir, 'sim_wrist_cam.png'),
            os.path.join(test_wrist_A_path, f"{i}.png"),
            )

        sim_front_mask_path = os.path.join(sample_dir, 'sim_front_mask.png')
        processed_sim_front_seg = process_seg(
            sim_front_mask_path,
            task_name="pick_up_coke",
            rgb_path=os.path.join(sample_dir, 'sim_front_cam.png'),
        )
        np.save(
            os.path.join(test_front_rand_A_path, f"{i}_seg.npy"),
            processed_sim_front_seg,
            )
        vis_seg(
            processed_sim_front_seg,
            os.path.join(test_front_rand_A_path, f"{i}_seg_vis.png"),
            )

        sim_wrist_mask_path = os.path.join(sample_dir, 'sim_wrist_mask.png')
        processed_sim_wrist_seg = process_seg(
            sim_wrist_mask_path,
            task_name="pick_up_coke",
            rgb_path=os.path.join(sample_dir, 'sim_wrist_cam.png'),
        )
        np.save(
            os.path.join(test_wrist_A_path, f"{i}_seg.npy"),
            processed_sim_wrist_seg,
            )
        vis_seg(
            processed_sim_wrist_seg,
            os.path.join(test_wrist_A_path, f"{i}_seg_vis.png"),
            )

    for output_idx, input_idx in tqdm(enumerate(range(200, 328))): # these are the fixed camera images
        sample_dir = os.path.join(root_dir, f"sample_{input_idx}")
        if not os.path.exists(sample_dir):
            raise FileNotFoundError(f"{sample_dir} not found.")

        process_real_img(
            os.path.join(sample_dir, 'real_img_0.png'),
            os.path.join(test_front_fixed_B_path, f"{output_idx}.png"),
            )
        temp = os.path.join(sample_dir, 'sim_front_cam.png')
        if not os.path.isfile(temp):
            temp = os.path.join(sample_dir, 'sim_img.png')
        shutil.copy(
            temp,
            os.path.join(test_front_fixed_A_path, f"{output_idx}.png"),
            )

        sim_front_mask_path = os.path.join(sample_dir, 'sim_front_mask.png')
        # check if exists
        if not os.path.isfile(sim_front_mask_path):
            sim_front_mask_path = os.path.join(sample_dir, 'sim_mask.png')

        processed_sim_front_seg = process_seg(
            sim_front_mask_path,
            task_name="pick_up_coke",
            rgb_path=os.path.join(sample_dir, 'sim_front_cam.png'),
        )
        np.save(
            os.path.join(test_front_fixed_A_path, f"{output_idx}_seg.npy"),
            processed_sim_front_seg,
            )
        vis_seg(
            processed_sim_front_seg,
            os.path.join(test_front_fixed_A_path, f"{output_idx}_seg_vis.png"),
            )


if __name__ == "__main__":
    main()