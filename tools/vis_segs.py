import numpy as np
import cv2
import random
random.seed(1)

# folder_of_segs = "/data3/rlbench_demos/pick_up_coke_1k_match/pick_up_coke/variation0/episodes/episode0/left_shoulder_mask"
# # root = os.path.expanduser("~")
# root = '/data3/rlbench_demos/pick_up_coke_1k_match/pick_up_coke/variation0/episodes/episode0/'
# output_folder= os.path.join(root, "seg_vis")

# if not os.path.exists(output_folder):
#     os.makedirs(output_folder)


def vis_seg(processed_seg, output_path, color_dict=None, ret_img=False):
    if color_dict is None:
        color_dict = {
            1: [255, 0, 255],  # coke
            2: [255, 255, 0], # table
            3: [128, 128, 128], # background
            4: [0, 0, 255], # robot
            5: [0, 255, 255], # pick cup
            6: [0, 255, 0],  # place block
            7: [0, 0, 0],  # place cup
            8: [32, 65, 87],  # pick block
            9: [225, 105, 65], # laptop
        }

    # everything in folder_of_segs is a png image, loop through them and process them then save them in output_folder
    # for seg in os.listdir(folder_of_segs):
    # seg_path = os.path.join(folder_of_segs, seg)
    # output_seg = process_seg(input_path)
    output_img = np.zeros((processed_seg.shape[0], processed_seg.shape[1], 3), dtype=np.uint8)
    for val in np.unique(processed_seg):
        try:
            output_img[processed_seg == val] = color_dict[val]
        except KeyError:
            breakpoint()
            # # just make it a random color
            # print(val)
            # output_img[processed_seg == val] = [random.randint(0, 255) for _ in range(3)]

    # label each color with the integer key (just pick one pixel to label)
    pad = 20
    output_img = cv2.copyMakeBorder(output_img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    # add padding so that all the text is visible
    for val in np.unique(processed_seg):
        if val in color_dict:
            # cv2.putText(output_img, str(val), tuple(np.flip(np.argwhere(processed_seg == val)[0])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)
            cv2.putText(output_img, str(val), tuple(np.flip(np.argwhere(processed_seg == val)[0]) + pad), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)
    if ret_img:
        return output_img
    else:
        cv2.imwrite(output_path, output_img)
