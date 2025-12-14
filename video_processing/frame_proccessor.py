import tifffile as tiff
import numpy as np
import cv2
import os
from glob import glob
import matplotlib.pyplot as plt

def load_tiff_images(file_pattern):
    """
    Load all TIFF files matching the pattern and return frames in sequential order.
    """
    tiff_files = sorted(glob(file_pattern), key=lambda x: int(os.path.basename(x).split('_')[-1].split('.')[0]))
    all_frames = []
    
    for tiff_file in tiff_files:
        with tiff.TiffFile(tiff_file) as tif:
            frames = tif.asarray()
            print(f"Loaded {tiff_file} with shape {frames.shape}")
            all_frames.extend(frames)
    
    return np.array(all_frames)

def demosaic_polarization(image):
    """
    Demosaic the polarization mosaic into separate channels (0, 135, 90, and 45 degrees).
    """
    pol_channels = np.empty((4, image.shape[0] // 2, image.shape[1] // 2), dtype=image.dtype)
    
    pol_channels[0] = image[0::2, 0::2]  # Top left, 0 deg
    pol_channels[1] = image[1::2, 0::2]  # Bottom left, 135 deg
    pol_channels[2] = image[1::2, 1::2]  # Bottom right, 90 deg
    pol_channels[3] = image[0::2, 1::2]  # Top right, 45 deg
    
    return pol_channels

def upsample_polarization(pol_channels, target_size):
    """
    Upsample each polarization channel to match the target size using zero-padding.
    """
    upsampled_channels = np.zeros((4, *target_size), dtype=pol_channels.dtype)
    
    for i in range(4):
        upsampled_channels[i] = cv2.resize(pol_channels[i], target_size, interpolation=cv2.INTER_LINEAR)
    
    return upsampled_channels

def crop_and_mirror(img, pos, box_size):
    y, x = img.shape
    cx, cy = pos
    half = box_size // 2
    x_min, x_max = max(0, cx - half), min(x, cx + half)
    y_min, y_max = max(0, cy - half), min(y, cy + half)
    
    cropped = img[y_min:y_max, x_min:x_max]
    mirrored = np.flip(cropped, axis=0)  # Flip in Y-direction
    
    return mirrored

def process_tiff_frames(file_pattern, crop_region, target_size, output_base_dir, mirror = False):
    """
    Process all frames across multiple TIFF files: crop, demosaic, upsample, stack into (5, target_size[0], target_size[1]) arrays,
    and save each frame separately in a dedicated validation folder while ensuring continuity across multiple TIFF files.
    """
    video_name = os.path.basename(file_pattern).split('_')[0]  # Extract base video name
    output_dir = os.path.join(output_base_dir, video_name, "validation", "thorlabs")
    os.makedirs(output_dir, exist_ok=True)
    
    images = load_tiff_images(file_pattern)

    if mirror:
        print("foo")
        frame_index = 0  # Ensure continuous indexing across files
        for frame in images:
            cropped = crop_and_mirror(frame, (1437, 1370), 660)  # Adjusted for Thorlabs
            pol_channels = demosaic_polarization(cropped)
            upsampled_channels = upsample_polarization(pol_channels, target_size)
            
            stacked_image = np.vstack([upsampled_channels, cropped[np.newaxis, :, :]])  # Stack with unprocessed frame
            output_path = os.path.join(output_dir, f"frame_{frame_index:04d}.tif")
            
            # Save the processed frame
            tiff.imwrite(output_path, stacked_image.astype(np.uint8))  # Ensure saved as 8-bit
            print(f"Saved {output_path}")
            frame_index += 1
    else:    
        y1, y2, x1, x2 = crop_region
        
        frame_index = 0  # Ensure continuous indexing across files
        for frame in images:
            cropped = frame[y1:y2, x1:x2]
            pol_channels = demosaic_polarization(cropped)
            upsampled_channels = upsample_polarization(pol_channels, target_size)
            
            stacked_image = np.vstack([upsampled_channels, cropped[np.newaxis, :, :]])  # Stack with unprocessed frame
            output_path = os.path.join(output_dir, f"frame_{frame_index:04d}.tif")
            
            # Save the processed frame
            tiff.imwrite(output_path, stacked_image.astype(np.uint8))  # Ensure saved as 8-bit
            print(f"Saved {output_path}")
            frame_index += 1

# Example usage
# tiff_files = [
    # r"D:\NASA_HSI\initial_publication\color_wheel_2.0\polarimetric\35_fps_*.tif",
    # r"D:\NASA_HSI\initial_publication\color_wheel_2.0\polarimetric\3_fps_*.tif",
    # r"D:\NASA_HSI\initial_publication\color_wheel_2.0\polarimetric\5_fps_*.tif",
    # r"D:\NASA_HSI\initial_publication\color_wheel_2.0\polarimetric\10_fps_*.tif",
    # r"D:\NASA_HSI\initial_publication\color_wheel_2.0\polarimetric\15_fps_*.tif",
    # r"D:\NASA_HSI\initial_publication\color_wheel_2.0\polarimetric\20_fps_*.tif",
    # r"D:\NASA_HSI\initial_publication\color_wheel_2.0\polarimetric\25_fps_*.tif",
    # r"D:\NASA_HSI\initial_publication\color_wheel_2.0\polarimetric\30_fps_*.tif"
# ]

# tiff_files = [
#     r"D:\NASA_HSI\slideshow\slideshow_cellophane\35fps_*.tif",
#     r"D:\NASA_HSI\slideshow\slideshow_cellophane\30fps_*.tif",
#     r"D:\NASA_HSI\slideshow\slideshow_cellophane\25fps_*.tif",
#     r"D:\NASA_HSI\slideshow\slideshow_cellophane\20fps_*.tif",
#     r"D:\NASA_HSI\slideshow\slideshow_cellophane\15fps_*.tif",
#     r"D:\NASA_HSI\slideshow\slideshow_cellophane\10fps_*.tif",
#     r"D:\NASA_HSI\slideshow\slideshow_cellophane\5fps_*.tif"
# ]

tiff_files = [
        r"D:\Alexander\t3_2.tif",
        r"D:\Alexander\t3_3.tif",
        r"D:\Alexander\t3_4.tif",
]

crop_region = (1101, 1101+660, 1073, 1073+660)  # (y1, y2, x1, x2)
target_size = (660, 660)
output_base_dir = r"D:\Alexander\processed_frames"

for file_pattern in tiff_files:
    process_tiff_frames(file_pattern, crop_region, target_size, output_base_dir, mirror = True)
