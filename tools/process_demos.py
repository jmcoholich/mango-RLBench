"""
Script for translating raw demos to a format for CUT

TODO add multithreading for saving images
Stack Block Variations: 20*3 = 60
Stack Cup Variations: 20
Slide Block Variations: 1
"""

import os
import numpy as np
import argparse
from tqdm import tqdm
import shutil
from PIL import Image
from vis_segs import vis_seg
from pathlib import Path

np.random.seed(0)

COMMON = {
    31: 4,  # robot
    34: 4,
    35: 4,
    39: 4,
    40: 4,
    41: 4,
    42: 4,
    43: 4,
    44: 4,
    45: 4,
    46: 4,
    80: 4, # this is the wrist cam mount
    81: 4, # this is the wrist camera
    82: 4, # this is the wrist camera
    83: 4, # this is the wrist camera
    87: 4,  # wrist cam

    48: 2,  # table
    52: 2, # table
    95: 2,  # visual table
    94: 2,  # workspace
    96: 2,
    86: 2,  # table
    85: 2,  # table
    98: 2,  # table
    104: 2, # workspace
    105: 2, # workspace
    65535: 3,  # background
    16777215: 3,  # background
}

SEG_MAPS = {
    "pick_up_coke": {
        100: 1,
        90: 1,
        99: 1,
        109: 1,
        **COMMON,
    },
    "stack_blocks_simple": {
        100: 2, # table
        # 102: 8, # blue block (?)
        # 97: 6, # green block (?)
        106: 6, # green block
        111: 8, # blue block
        99: 8, # blue block
        92: 2,
        93: 2,
        **COMMON,
    },
    "stack_cups_simple": {
        100: 2,
        # 109: 5,
        # 102: 7,
        111: 5, # blue cup
        118: 7, # orange cup
        102: 7, # orange cup
        109: 2, # table
        93: 2, # table
        **COMMON,
    },
    "close_laptop_simple": {
        # 106: 9,
        # 100: 9,
        110: 9,
        117: 9,
        102: 9,
        93: 2,
        118: 9,
        111: 9,
        109: 2,
        108:2, # table
        **COMMON,
    },
}


def get_args():
    parser = argparse.ArgumentParser(description="Process raw demos for CUT")
    parser.add_argument("--raw_demos_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    # parser.add_argument("--test_set_size", type=int, required=True)

    args = parser.parse_args()
    return args


def main():
    args = get_args()
    train_path = os.path.join(args.output_path, 'trainA')
    # test_path = os.path.join(args.output_path, 'testA')
    if not os.path.exists(train_path):
        os.makedirs(train_path)
    # if not os.path.exists(test_path):
    #     os.makedirs(test_path)

    img_paths = []
    task_counts = {}
    tasks = [x for x in os.listdir(args.raw_demos_path) if x != 'converted']
    for task in tasks:
        task_counts[task] = 0
        task_path = os.path.join(args.raw_demos_path, task)
        variations = [
                x
                for x in os.listdir(task_path)
                if x.startswith("variation")
            ]
        for var in variations:
            var_path = os.path.join(task_path, var, "episodes")
            episodes = os.listdir(var_path)
            for episode in episodes:
                episode_path = os.path.join(var_path, episode)
                # for cam in ["front", "left_shoulder", "overhead","right_shoulder", "wrist"]:
                for cam in ["left_shoulder", "wrist"]:
                    rgb_path = os.path.join(episode_path, cam + "_rgb")
                    img_paths += [os.path.join(rgb_path, i) for i in os.listdir(rgb_path)]
                    task_counts[task] += len(os.listdir(rgb_path))
    print(f"\nTotal number of images: {len(img_paths):,}\n")
    print("Per task imgs: ")
    for task in task_counts:
        print(f"\t{task}: {task_counts[task]:,}")

    # sort image paths so they are deterministic
    img_paths = sorted(img_paths)
    # randomly permute the list of paths
    np.random.shuffle(img_paths)

    for i in tqdm(range(0, len(img_paths)), desc="Creating train set"):
        im_path = img_paths[i]
        process_datapoint(
            im_path,
            im_path.replace('rgb', 'mask'),
            os.path.join(train_path, f"{i}.png"),
            os.path.join(train_path, f"{i}_seg.npy"),
            )


def process_datapoint(rgb_path, seg_path, rgb_output_path, seg_output_path):
    shutil.copyfile(rgb_path, rgb_output_path)

    # load the .png segmentation file
    output_seg = process_seg(seg_path, rgb_path)
    vis_seg(output_seg, seg_output_path.replace('.npy', '_vis.png'))
    np.save(seg_output_path, output_seg)


def process_seg(input_seg_path, rgb_path=None, task_name=None):
    if task_name is None:
        task_name = Path(input_seg_path).parts[-6]
    seg = Image.open(input_seg_path)
    seg = np.array(seg)
    seg_map = SEG_MAPS[task_name]

    # convert seg to one channel.
    # References https://github.com/markusgrotz/RLBench/commit/093dff7de90252ee361e07179312b932f63de25a
    # https://github.com/stepjam/RLBench/issues/43
    # breakpoint()
    # load the actual image

    seg = seg.astype(np.int32)
    seg = seg[:, :, 0] + seg[:, :, 1] * 256 + seg[:, :, 2] * 256 * 256
    # seg = rgb_handles_to_mask(seg)

    output_seg = np.zeros_like(seg)
    for val in np.unique(seg):
        if val in seg_map:
            output_seg[seg == val] = seg_map[val]
        else:
            if not rgb_path: raise ValueError()
            save_unknown_seg(val, seg, rgb_path)
            breakpoint()
            output_seg[seg == val] = val
    return output_seg

def save_unknown_seg(val, seg, rgb_path):
    """
    Saves a pixel grid overlay for an unknown segmentation value.

    Args:
        val (int): The unknown segmentation value.
        seg (np.ndarray): The segmentation array of shape (H, W).
        rgb_path (str): Path to the corresponding RGB image.
    """
    # Load background RGB image
    background_img = np.array(Image.open(rgb_path).convert("RGB"))

    # Create a mask for the unknown segmentation value
    mask = (seg == val)  # shape (H, W), True where unknown

    # Create a colored overlay (green pixels where mask is True)
    unknown_seg_img = np.zeros_like(background_img, dtype=np.uint8)
    unknown_seg_img[mask] = [0, 255, 0]

    # Overlay: where mask is True, use unknown_seg_img; else background_img
    overlay = np.where(mask[..., None], unknown_seg_img, background_img)

    # Save the overlay image
    Image.fromarray(overlay).save(f'unknown_seg_{val}.png')



if __name__ == "__main__":
    main()
