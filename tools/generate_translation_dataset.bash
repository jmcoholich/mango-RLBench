#!/bin/bash
set -ex

# ALL_TASKS=('pick_up_coke')
ALL_TASKS=('pick_up_coke' 'stack_blocks_simple' 'stack_cups_simple' 'close_laptop_simple')
SAVE_ROOT='/data3/rlbench_demos/with_wrist_all_test'
DATASET_DIR='/data3/demo_translate_data/datasets/with_wrist_all_test'
ROBOT_DATA_PATH='/data3/extracted_data/play_demonstrations'  # this is for train B
IMG_SIZE='256,256'
RENDERER='opengl'  # opengl has no shadows
PROCESSES=1
NUM_DEMOS=2

for TASK in "${ALL_TASKS[@]}"; do
    echo "Generating demos for task: $TASK"
    SAVE_PATH=$SAVE_ROOT/$TASK
    python dataset_generator.py --tasks $TASK --episodes_per_task $NUM_DEMOS --image_size $IMG_SIZE --save_path $SAVE_ROOT --renderer $RENDERER --processes $PROCESSES --cam_pos_rand 0.5 --cam_vertical_rand 0.42 --cam_rand_every 1 --cam_from_sample 9999 --arm_velocity 0.25

    # Just for visualization
    python convert_to_real_demo_format.py --raw_demos_path $SAVE_PATH --output_path $SAVE_PATH/converted --make_videos  --max 5
done

python process_demos.py --raw_demos_path $SAVE_ROOT --output_path $DATASET_DIR  # pass in root dir of all tasks so in process_demos.py we need to loop through all tasks

# python process_robot_images.py --raw_demos_path $ROBOT_DATA_PATH --output_path $DATASET_DIR --image_size $IMG_SIZE

# python compile_translation_testset.py --output_path $DATASET_DIR

