"""

python process_robot_images.py --raw_demos_path  --output_path $DATASET_DIR/trainB --image_size $IMG_SIZE

How the rlds images are preprocessed: https://github.com/JustinWit/rlds_dataset_builder/blob/d4d1296de9a74726d3d00d9b71bb00a22daa7b7f/franka_pick_coke/franka_pick_coke_dataset_builder.py#L139
"""

import argparse
import os
import numpy as np
import pickle as pkl
from tqdm import tqdm
import cv2

np.random.seed(0)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw_demos_path', type=str, required=True)
    parser.add_argument('--output_path', type=str, required=True)
    parser.add_argument('--image_size', type=str, default='360,360')
    # parser.add_argument("--test_set_size", type=int, required=True)
    args = parser.parse_args()

    # test_path = os.path.join(args.output_path, "testB")
    train_path = os.path.join(args.output_path, "trainB")
    # if not os.path.exists(test_path):
    #     os.makedirs(test_path)
    if not os.path.exists(train_path):
        os.makedirs(train_path)

    # loop through all directories starting with 'demonstration'
    # within each dir, there is a .pkl file that contains all the images
    # load the images and resize them
    # save the resized images in the output path
    all_imgs = []
    im_size = tuple(map(int, args.image_size.split(',')))
    print("Found demos:")
    if not os.path.exists(args.output_path):
        os.makedirs(args.output_path)
    for root, dirs, _ in os.walk(args.raw_demos_path):
        # sort them so its deterministic
        dirs = sorted(dirs)
        for dir_ in dirs:
            if dir_.startswith('demonstration'):
                print(f"{dir_}")
                demo_path = os.path.join(root, dir_)
                fpkl = "demo" + dir_[13:] + ".pkl"
                with open(os.path.join(demo_path, fpkl), 'rb') as f:
                    imgs = pkl.load(f)['rgb_frames']  # shape (n, cams, h, w, c)
                    # center crop to 360 x 360
                    imgs = imgs[:, 1:3, :, 140:500, :]
                    # combine camera and batch dimension
                    imgs = imgs.reshape(-1, 360, 360, 3)
                    all_imgs.append(imgs)
    all_imgs = np.concatenate(all_imgs, axis=0)
    # shuffle the images
    np.random.shuffle(all_imgs)

    for i in tqdm(range(0, all_imgs.shape[0]), desc="Creating train set"):
        # resize and save
        img = cv2.resize(all_imgs[i], im_size)
        cv2.imwrite(os.path.join(train_path, f'{i}.png'), img)

    # j = 0  # I want the test set to start at 0
    # for i in tqdm(range(all_imgs.shape[0] - args.test_set_size, all_imgs.shape[0]), desc="Creating test set"):
    #     # resize and save
    #     img = cv2.resize(all_imgs[i], im_size)
    #     cv2.imwrite(os.path.join(test_path, f'{j}.png'), img)
    #     j += 1


if __name__ == '__main__':
    main()
