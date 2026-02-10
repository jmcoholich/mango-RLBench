import cv2
import pickle as pkl

def create_video_from_pkl(directory, output_filename, fps=30):
    # breakpoint()
    with open(directory, 'rb') as f:
        file = pkl.load(f)
        frames = file['rgb_frames']
    # file = h5py.File(directory, 'r')
    # frames = file['rgb_frames'][:]
    # Read the first frame to get the dimensions
    height, width, layers = frames[0, 0].shape
    size = (width, height)
    # Initialize the video writer
    out = cv2.VideoWriter(output_filename, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for frame in frames:
        out.write(frame[0])
    out.release()
    print(f"Video '{output_filename}' created successfully.")
# Parameters
if __name__ == "__main__":
    directory_path = '/home/ripl/Desktop/for_poster/demo_001.pkl'
    output_video = '/home/ripl/Desktop/for_poster/demo.mp4'
    fps = 10
    create_video_from_pkl(directory_path, output_video, fps)