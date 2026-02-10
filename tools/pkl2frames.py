"""

"""

import cv2
import os
import pickle as pkl
import h5py
from tqdm import tqdm

def dump_frames_from_pkl(input_file, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    if input_file.endswith('.pkl'):
        with open(input_file, 'rb') as f:
            file = pkl.load(f)
            frames = file['rgb_frames']
    elif input_file.endswith('.h5'):
        with h5py.File(input_file, 'r') as f:
            # if you're sure the dataset is called "rgb_frames"
            frames = f['rgb_frames'][:]   # load all frames into a NumPy array
    else:
        raise ValueError()


    for i, frame in enumerate(tqdm(frames)):
        output_path = os.path.join(output_dir, f"{i}.png")
        cv2.imwrite(output_path, frame[1][:, 140:500])

# Parameters
if __name__ == "__main__":
    input_file = '/data3/rlbench_demos/icra_resubmission/converted/final_translated_data/close_laptop_simple_TRANSLATED_by_proposed_mixed_demos_low_lr__1/demo_close_laptop_simple_SIM_000.pkl'
    output_dir = './laptop_demo_0'
    dump_frames_from_pkl(input_file, output_dir)