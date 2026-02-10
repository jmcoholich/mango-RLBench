import os
from moviepy import clips_array, ImageSequenceClip
from moviepy.video.fx import Loop
import pickle
from tqdm import tqdm
import random
random.seed(0)


def get_frame(rgb_frames):
    img = rgb_frames[-1]
    if img.shape[0] == img.shape[1]:
        return img[..., ::-1]
    else:
        return img[:, 140:500, ::-1]
    # if rgb_frames.shape[0] == 1:
    #     assert rgb_frames.shape[1] == rgb_frames.shape[2] # already square
    #     return rgb_frames[0, :, :, ::-1]
    # else:
    #     output = rgb_frames[2, :, 140:500, ::-1]
    #     assert output.shape[0] == output.shape[1] # already square
    #     return output


def create_video_mosaic(input_directory, output_filename, grid_height, grid_width, final_width, fps):
    # calculate the size of each clip in the grid
    # clip_height = final_size[1] // grid_height
    # Get all video files in the directory
    pkl_files = sorted([f for f in os.listdir(input_directory) if f.endswith('.pkl')])
    random.shuffle(pkl_files)

    if len(pkl_files) < grid_height * grid_width:
        raise ValueError("Not enough videos in the directory to fill the grid.")

    clips = []
    # load the images into ImageSequenceClip


    # Load the videos and resize them to fit the grid (you can adjust the resizing as necessary)
    for i, episode in enumerate(tqdm(pkl_files[:grid_height * grid_width])):
        pkl_path = os.path.join(input_directory, episode)
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)

        video_frames = random_start_idx([get_frame(frames) for frames in data['rgb_frames']])
        clip = ImageSequenceClip(video_frames, fps=fps)
        # Resize the clip to make sure it fits well in the mosaic (adjust the size here if needed)
        clip = clip.resized(height=200)  # Resize height; width will adjust automatically
        clips.append(clip)

        # save the longest clip length
        if i == 0:
            longest_clip = clip.duration
        else:
            if clip.duration > longest_clip:
                longest_clip = clip.duration

    loop = Loop(duration=10)  # set video length here in seconds or use (longest_clip)
    clips = [loop.apply(clip) for clip in clips]

    # Arrange clips into the grid (height x width)
    clip_array = []
    for i in range(grid_height):
        clip_array.append(clips[i * grid_width:(i + 1) * grid_width])


    # Create the final mosaic video
    final_clip = clips_array(clip_array)
    final_clip = final_clip.resized(width=final_width)

    # Write the final video to file
    final_clip.write_videofile(output_filename, codec="libx264")


def random_start_idx(lst):
    if not lst:  # Handle empty lists
        return lst
    start_idx = random.randint(0, len(lst) - 1)
    return lst[start_idx:] + lst[:start_idx]


# Example usage:
# create_video_mosaic(input_directory="/data3/rlbench_demos/sim_pick_coke_big_rand/converted/translated_by_coke_360_patch45_0",
#                     output_filename=f"/home/ripl/Desktop/good videos/mosaics/sim_big_rand_translated_short.mp4",
#                     grid_height=8, grid_width=15, final_width=1920)
home_dir = os.path.expanduser("~")
syn_dir = "/data3/rlbench_demos/for_icra_video_II/converted/all_pkls"
real_dir = "/home/jcoholich/openteach/extracted_data/mixed_demos/all_pkls"
translated_dir = "/data3/rlbench_demos/for_icra_video_II/converted/all_pkls_translated"
create_video_mosaic(
    input_directory=translated_dir,
    output_filename="./translated_small_mosaic_II_sorted.mp4",
    grid_height=6,
    grid_width=6, # 10
    final_width=1920,
    fps=20,  # 20 for syn_dir where I set arm_velocity to 0.125
    )
