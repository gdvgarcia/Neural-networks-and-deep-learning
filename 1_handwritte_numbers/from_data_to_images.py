"""
image_generator
~~~~~~~~~~~~

A library to generate a number image from the MNIST data.   
"""

import random

from scipy.ndimage import rotate
import numpy as np

# library defined by Michael Nielsen and adapted by me
import mnist_loader

# More standard librearies
import matplotlib.pyplot as plt
from pathlib import Path

#### simply create a 28x28 image from an (784,) array where each element is the graylevel of each pixel (and save the image with the name picture_name in png format)
def figure_from_array(arr, picture_name="pic.png"):

    # Reshape to 28x28 and use 'gray_r' (reversed grayscale) so 1 = black and 0 = white
    plt.imshow(arr.reshape((28, 28)), cmap="gray_r", vmin=0, vmax=1)
    plt.axis("off")  # Hides the axis ticks

    # Get the directory where this Python script is located
    script_dir = Path(__file__).resolve().parent

    # Join it with your file path
    file_path = script_dir / "Generated_images" / picture_name 
    #  Save the plot to a file (must be called BEFORE plt.show())
    plt.savefig(file_path, dpi=28, bbox_inches="tight")

    plt.show()
    return 1

#### plot multiple images in a grid
def figures_from_arrays(arrs, picture_name="grid.png", nrows=3, ncols=6, titles=None):
    """Plot up to nrows*ncols 28x28 images in one figure (6 per line, 3 lines by default)."""
    arrs = np.asarray(arrs).reshape(-1, 28, 28)

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.2, nrows * 1.2))

    for i, ax in enumerate(axes.flat):
        if i < len(arrs):
            ax.imshow(arrs[i], cmap="gray_r", vmin=0, vmax=1)
            if titles is not None:
                ax.set_title(str(titles[i]), fontsize=8)
        ax.axis("off")                      # hide ticks (and empty slots)

    plt.tight_layout()

    file_path = Path(__file__).resolve().parent / "Generated_images" / picture_name
    file_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(file_path, dpi=150, bbox_inches="tight")

    plt.show()
    plt.close(fig)
    return file_path

#### we define a simple rotation for the image
def rotate_image(arr, theta_degrees):
    # img = arr.reshape((28, 28))
    # # reshape=False keeps the 28x28 shape; cval=0 fills empty corners with 0 (black)
    # rotated_img = rotate(img, angle=theta_degrees, reshape=False, order=1, mode='constant', cval=0.0)
    # return rotated_img
    img = arr.reshape((28, 28))
    bg = img.min()   # background level of this image
    rotated_img = rotate(img, angle=theta_degrees, reshape=False,
                         order=1, mode='constant', cval=bg)
    return np.clip(rotated_img, img.min(), img.max())


#### we define a simple line to cross the image
def add_line_to_image(arr, theta_degrees, length_percent, thickness_h, center=True):
    """
    Draws a line onto a 28x28 grayscale pixel array.
    
    Parameters:
    - arr: 1D (784,) or 2D (28, 28) numpy array
    - theta_degrees: Angle with the x-axis in degrees (counter-clockwise)
    - length_percent: Length as a percentage of the image diagonal (0 to 100)
    - thickness_h: Thickness of the line in pixels
    - center: Optional (x, y) tuple for line center; defaults to image center (13.5, 13.5)
    """
    img = arr.reshape((28, 28)).copy()
    H, W = img.shape
    
    # 1. Calculate line length from diagonal
    diag = np.hypot(W, H) # sqrt(28^2 + 28^2) ≈ 39.60
    L = (length_percent / 100.0) * diag
    
    # 2. Set center and angle (negate sin because y-axis points down in image arrays)
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0 
    if not center:
        cx, cy = random.uniform(0.65*cx, 1.35*cx), random.uniform(0.65*cy, 1.35*cy)
    theta = np.deg2rad(theta_degrees)
    dx, dy = np.cos(theta), -np.sin(theta)
    
    # 3. Create pixel coordinate grid
    y, x = np.ogrid[:H, :W]
    
    # Vector from line center to each pixel
    px = x - cx
    py = y - cy
    
    # 4. Project pixels onto the line direction (t) and perpendicular direction (dist)
    # Clamp t to [-L/2, L/2] so the line stops at its endpoints
    t = np.clip(px * dx + py * dy, -L / 2.0, L / 2.0)
    
    # Closest point on the line segment to each pixel
    closest_x = t * dx
    closest_y = t * dy
    
    # Euclidean distance from each pixel to the line segment
    dist = np.hypot(px - closest_x, py - closest_y)
    
    # 5. Apply line color (img.max()) where distance <= half the thickness
    line_mask = dist <= (thickness_h / 2.0)
    img[line_mask] = random.uniform(0.5*img.max(), 0.9*img.max())   
    
    return img.reshape(arr.shape)


############################################## tests
# training_data, validation_data, test_data = mnist_loader.load_data()

# print(training_data[1])

# data_index = 44

# arr = training_data[0][data_index]

# print("Number in the image is: ", training_data[1][data_index])

# figure_from_array( add_line_to_image(rotate_image(arr, theta_degrees=-20.0), theta_degrees=25.0, length_percent=80, thickness_h=1, center=True), picture_name="rotated_image.png")
