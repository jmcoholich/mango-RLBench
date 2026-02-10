import numpy as np
from perlin_noise import PerlinNoise
from PIL import Image
import os
import random
import argparse

args = argparse.ArgumentParser()
args.add_argument('-n', type=int, default=100)


def random_color():
    return np.array([random.random(), random.random(), random.random()])


def generate_texture(n, file_location, size=256, checkers_ratio=1/256):

    # create file location if it does not exist
    if not os.path.exists(file_location):
        os.makedirs(file_location)

    # uniform sampling from textures to create
    for k in range(n):
        choice = np.random.choice(3, 1)

        # Solid Color
        if choice == 0:
            color_array = np.full((size, size, 3), random_color())

        # Checkerboard
        elif choice == 1:
            small_size = int(size * checkers_ratio)
            color1 = np.full((small_size, small_size, 3), random_color())
            color2 = np.full((small_size, small_size, 3), random_color())

            row1 = np.hstack((color1, color2) * (size // (small_size * 2)))
            row2 = np.hstack((color2, color1) * (size // (small_size * 2)))
            color_array = np.vstack((row1, row2) * (size // (small_size * 2)))

        # Gradient image
        elif choice == 2:
            color1 = random_color()
            color2 = random_color()
            color_array = np.zeros((size, size, 3), dtype=np.float32)
            for i in range(size):
                color_array[i, :] = color1 * (1 - i / (size - 1)) + color2 * (i / (size - 1))

        image_array = (color_array * 255).astype('uint8')
        img = Image.fromarray(image_array)
        img.save(os.path.join(file_location, f'texture_{k}.png'))



def generate_perlin_noise_images(n, file_location):
    if not os.path.exists(file_location):
        os.makedirs(file_location)


    for k in range(n):
        image_array = []
        for i in range(3):

            noise = PerlinNoise(octaves=random.randint(1, 5))
            xpix, ypix = 80, 120
            lim_x, lim_y = 6, 9
            pic = [
                [
                    noise([lim_x * i / xpix, lim_y * j / ypix], tile_sizes=[2, 3])
                    for j in range(xpix)
                ]
                for i in range(ypix)
            ]

            image_array.append(pic)
        image_array = np.array(image_array)
        # swap from (3, 120, 80) to (120, 80, 3)
        image_array = np.moveaxis(image_array, 0, -1)
        image_array = ((image_array - image_array.min()) * (1/(image_array.max() - image_array.min()) * 255)).astype('uint8')
        # breakpoint()
        img = Image.fromarray(image_array)
        img.save(os.path.join(file_location, f'perlin_noise_{k}.png'))



# Example usage:
generate_texture(args.parse_args().n, './assets/textures')