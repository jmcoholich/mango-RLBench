import cv2
import os
def create_video_from_frames(directory, output_filename, fps=30):
    # Get list of image frames in the directory
    frames = [img for img in os.listdir(directory) if img.endswith((".png", ".jpg", ".jpeg"))]
    frames.sort()  # Ensure frames are in the correct order
    # Read the first frame to get the dimensions
    first_frame = cv2.imread(os.path.join(directory, frames[0]))
    height, width, layers = first_frame.shape
    size = (width, height)
    # Initialize the video writer
    out = cv2.VideoWriter(output_filename, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for frame in frames:
        img_path = os.path.join(directory, frame)
        img = cv2.imread(img_path)
        out.write(img)
    out.release()
    print(f"Video '{output_filename}' created successfully.")
# Parameters
for i in range(5):
    directory_path = f"/data3/rlbench_demos/sim_pick_coke_big_domain_rand/pick_up_coke/variation0/episodes/episode{i}/left_shoulder_rgb"
    output_video = f"/home/ripl/Desktop/good videos/domain_rand/episode{i}.mp4"
    frames_per_second = 10
    # Create the video
    create_video_from_frames(directory_path, output_video, frames_per_second)