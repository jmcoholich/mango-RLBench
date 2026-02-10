import os
import cv2
import numpy as np
import argparse
import pickle as pkl


def load_images_from_folder(folder):
    """Load images from a given folder, sorted by filename. If folder doesn't exist, output a list of dummy images of 256 x 256 x 3"""
    images = []
    for filename in sorted(os.listdir(folder), key=lambda x: int(x.split('.')[0])):
        filepath = os.path.join(folder, filename)
        if filename.endswith('.png'):
            img = cv2.imread(filepath)
            if img is not None:
                images.append(img)
    return images


def create_video(input_dir, output_path="rlbench_demo.mp4", frame_rate=30, from_pkl=False, sim_pkl=None):
    """Create a video with 5 panels arranged in 3 on top and 2 on bottom."""
    if from_pkl:
        # Load the pkl file
        with open(input_dir, "rb") as f:
            data = pkl.load(f)
        # Extract the RGB images
        images_per_view = []
        for i in range(data['rgb_frames'].shape[1]):
            images_per_view.append(data['rgb_frames'][:, i])
        num_frames = data['rgb_frames'].shape[0]
        if sim_pkl is not None:
            # load the sim pkl file to load the untranslated images for comparison
            with open(sim_pkl, "rb") as f:
                sim_data = pkl.load(f)
            sim_images = []
            for i in range(sim_data['rgb_frames'].shape[1]):
                sim_images.append(sim_data['rgb_frames'][:, i])
            assert sim_data['rgb_frames'].shape[0] == num_frames
    else:
        # Define the RGB folders
        rgb_folders = [
            "front_rgb",
            "left_shoulder_rgb",
            "overhead_rgb",
            "right_shoulder_rgb",
            "wrist_rgb"
        ]

        # check if they exist
        folder_paths = []
        for folder in rgb_folders:
            folder_path = os.path.join(input_dir, folder)
            if os.path.exists(folder_path):
                folder_paths.append(folder_path)
        # Load images from each folder
        images_per_view = []
        for folder in folder_paths:
            images_per_view.append(load_images_from_folder(folder))
        # Check that all folders have the same number of images
        num_frames = len(images_per_view[0])
        if not all(len(images) == num_frames for images in images_per_view):
            raise ValueError("All RGB folders must have the same number of images.")

    # Create a black boundary (10 pixels)
    boundary = 10
    frame_height, frame_width, _ = images_per_view[0][0].shape
    boundary_color = (0, 0, 0)  # Black color for the boundary

    # Define the final video frame size
    top_row_width = frame_width * 3 + boundary * 2
    bottom_row_width = frame_width * 2 + boundary
    video_frame_width = max(top_row_width, bottom_row_width)
    video_frame_height = frame_height * 2 + boundary
    video_frame_size = (video_frame_width, video_frame_height)

    # Initialize the video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Codec for MP4
    video_writer = cv2.VideoWriter(output_path, fourcc, frame_rate, video_frame_size)

    # Create and write frames
    for frame_idx in range(num_frames):
        panel = np.zeros((video_frame_height, video_frame_width, 3), dtype=np.uint8)
        panel[:, :] = boundary_color  # Fill with black

        # Top row: front_rgb, left_shoulder_rgb, overhead_rgb
        x_offset = 0
        for idx in range(min(len(images_per_view), 3)):
            panel[0:frame_height, x_offset:x_offset + frame_width] = images_per_view[idx][frame_idx]
            x_offset += frame_width + boundary
            if sim_pkl is not None:
                # populate the bottom row with the three sim images
                panel[frame_height + boundary:frame_height * 2 + boundary, x_offset - frame_width - boundary:x_offset - boundary] = sim_images[idx][frame_idx]
        if len(images_per_view) == 5:
            # Bottom row: right_shoulder_rgb, wrist_rgb
            x_offset = 0
            y_offset = frame_height + boundary
            for idx in range(3, 5):
                panel[y_offset:y_offset + frame_height, x_offset:x_offset + frame_width] = images_per_view[idx][frame_idx]
                x_offset += frame_width + boundary

        video_writer.write(panel)

    video_writer.release()
    print(f"\t\tVideo saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create a video with 5 panels arranged in 3 on top and 2 on bottom.")
    parser.add_argument("input_dir", help="Directory containing the RGB folders.")
    parser.add_argument("--output_path", default="rlbench_demo.mp4", help="Path to save the output video (default: rlbench_demo.mp4).")
    parser.add_argument("--frame_rate", type=int, default=30, help="Frame rate of the output video (default: 30).")
    args = parser.parse_args()

    create_video(args.input_dir, args.output_path, args.frame_rate)
