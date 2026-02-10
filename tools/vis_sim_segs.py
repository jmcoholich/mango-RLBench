"""
Script loads in simulated images and segmentations, and just visualizes the sim segmentations
"""

import os
import numpy as np
import cv2
from vis_segs import vis_seg

# maps from id to color for visualization
SEG_IDS = {
    110: [9, 145, 112], # background
    112: [52, 240, 153], # arm
    113: [218, 236, 152],
    810: [144, 99, 70],
    816: [201, 5, 197],
    819: [111, 236, 31],
    111: [36, 127, 186],
    510: [115, 122, 131],
    511: [154, 183, 239],
    611: [138, 186, 43],
    614: [226, 157, 197],
    411: [13, 249, 182],
    410: [227, 65, 129],
    412: [242, 6, 67],
    23: [106, 15, 237],
    313: [207, 249, 132],
    811: [7, 72, 14],
    814: [250, 64, 128],
    818: [128, 159, 249],
    114: [79, 10, 32],
    710: [30, 54, 234],
    311: [171, 224, 252],
    812: [54, 149, 23],
    813: [194, 48, 173],
    817: [95, 15, 65],
    312: [199, 147, 186],
    612: [208, 169, 234],
    613: [197, 128, 47],
    115: [12, 204, 0],
    815: [88, 243, 251],
    610: [111, 191, 2],
    310: [109, 160, 147],
    210: [56, 164, 78], # red block
    211: [61, 58, 148], # green block
    212: [92, 65, 223], # blue block
    }


folder = "/home/jcoholich/demo_translate/datasets/vista_sim_test/"

for subdir in os.listdir(folder):
    if subdir.startswith('.'):
        continue
    # list all png files in subdir
    for img in [x for x in os.listdir(folder + subdir) if (x.endswith('.png') and "seg" not in x)]:
        img_path = os.path.join(folder, subdir, img)
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        # load segmentation
        seg_path = img_path.replace(".png", "_seg.npy")
        seg = np.load(seg_path)
        for id_ in np.unique(seg):
            if id_ not in SEG_IDS:
                print("New ID found:", id_)
                SEG_IDS[id_] = [np.random.randint(0, 255) for _ in range(3)]
        size = 512
        seg = cv2.resize(seg, (size, size), interpolation=cv2.INTER_NEAREST)
        seg_vis = vis_seg(seg, None, ret_img=True, color_dict=SEG_IDS)

        # horizontally concatenate img and seg_vis, they might not be same size, so pad
        # then save to disk as img_path.replace('.png', '_vis_seg.png')
        # first upscale both 256x256
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)

        h = max(img.shape[0], seg_vis.shape[0])
        w = img.shape[1] + seg_vis.shape[1]
        vis = np.ones((h, w, 3), dtype=np.uint8) * 255
        vis[:img.shape[0], :img.shape[1]] = img
        vis[:seg_vis.shape[0], img.shape[1]:] = seg_vis
        cv2.imwrite(img_path.replace('.png', '_vis_seg.png'), vis)

print(SEG_IDS)
