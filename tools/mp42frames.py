"""
This script converts MP4 video files in a specified directory to PNG images (frame-by-frame).
"""

import cv2
import os


def convert_mp4_to_png(mp4_file, output_dir, count=0):
    # Open the video file
    cap = cv2.VideoCapture(mp4_file)

    if not cap.isOpened():
        print(f"Error: Could not open video file {mp4_file}")
        return

    # Get the total number of frames
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_rate = cap.get(cv2.CAP_PROP_FPS)

    print(f"Processing video: {mp4_file}")
    print(f"Total frames: {frame_count}, Frame rate: {frame_rate} FPS")

    # Read and save each frame as a PNG image
    frame_number = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_number % 1 == 0:


            # Generate the output PNG file path
            png_file = os.path.join(output_dir, f"{count:06d}.png")
            count += 1
            # Save the frame as PNG

            output = cv2.imwrite(png_file, frame[:, 140:500])
            if not output:
                raise ValueError()
            print(f"Saved: {png_file}")

        frame_number += 1


    # Release the video capture object
    cap.release()
    print(f"Finished processing: {mp4_file}")
    return count

def process_directory(input_dir, output_dir):
    count = 0
    # Ensure output directory exists
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Iterate through all files in the input directory
    for filename in os.listdir(input_dir):
        if filename.lower().endswith('.mp4'):
            mp4_file = os.path.join(input_dir, filename)
            count = convert_mp4_to_png(mp4_file, output_dir, count)

if __name__ == "__main__":
    input_file = "/home/jcoholich/RLBench/tools/policy_last_2025-09-15_01-25-07_cam3_pos4.mp4"
    output_directory = "./eval_cam3_frames"
    input_file = "/home/jcoholich/RLBench/tools/policy_last_2025-09-15_21-31-23_cam1_pos3.mp4"
    output_directory = "./eval_cam1_frames"
    input_file = "/home/jcoholich/RLBench/tools/policy_last_2025-09-15_22-13-16_cam2_pos9.mp4"
    output_directory = "./eval_cam2_frames"
    input_file = "/home/jcoholich/RLBench/tools/policy_last_2025-09-15_22-53-36_cam4_pos4.mp4"
    output_directory = "./eval_cam4_frames"

    os.makedirs(output_directory, exist_ok=True)

    convert_mp4_to_png(input_file, output_directory)
