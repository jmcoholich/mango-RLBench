#!/bin/bash
# cups speed should be 0.25
# laptop speed should be 0.35
# coke speed should be 0.18
# blocks should be 0.17

# for real demos cups Max demo len: 133, Min demo len: 51, Mean demo len: 79.02
# for real demos laptops Max demo len: 169, Min demo len: 40, Mean demo len: 79.57
# for real demos coke Max demo len: 102, Min demo len: 34, Mean demo len: 58.92
# for real demos blocks Max demo len: 156, Min demo len: 66, Mean demo len: 115.16

# for sim
# cups Max demo len: 122, Min demo len: 49, Mean demo len: 73.9266666
# laptop Max demo len: 174, Min demo len: 60, Mean demo len: 86.16
# coke Max demo len: 84, Min demo len: 39, Mean demo len: 50.92666
# blocks Max demo len: 209, Min demo len: 65, Mean demo len: 104.84

export COPPELIASIM_ROOT=${HOME}/CoppeliaSim
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$COPPELIASIM_ROOT
export QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT

set -ex

SAVE_PATH='/data3/rlbench_demos/for_icra_video_II'
IMG_SIZE='256,256'
RENDERER='opengl'  # opengl has no shadows, this is the one we use for image translation input
PROCESSES=5
NUM_DEMOS=15
TASK='pick_up_coke'

python dataset_generator.py --tasks $TASK --episodes_per_task $NUM_DEMOS --image_size $IMG_SIZE --save_path $SAVE_PATH --renderer $RENDERER --processes $PROCESSES --cam_pos_rand 0.5 --cam_vertical_rand 0.42 --cam_rand_every 6 --cam_from_sample 9999 --arm_velocity 0.35

# the bigger box randomization range is 0.5m pos rand and 0.42 vertical_rand
# the smaller box randomization range is 0.25m pos rand and 0.1 vertical_rand

python convert_to_real_demo_format.py --raw_demos_path $SAVE_PATH/$TASK --output_path $SAVE_PATH/converted/$TASK --make_videos


