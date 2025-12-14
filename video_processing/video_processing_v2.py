import tifffile as tiff
import numpy as np
import cv2
import os
import re
from glob import glob  # Import the glob function directly

# Define wavelengths and select bands
# Generate wavelengths
wavelengths = np.linspace(450, 850, 106)  # 106 bands from 450 to 850 nm

# Desired wavelengths
desired_wavelengths = [500, 550, 650, 750, 850]

# Find the closest indices for the desired wavelengths
bands_to_display = [np.argmin(np.abs(wavelengths - wl)) for wl in desired_wavelengths]

# Get actual wavelengths at those indices
band_wavelengths = desired_wavelengths

print("Band indices:", bands_to_display)
print("Wavelengths at those bands:", band_wavelengths)

def delete_files(folder_path, diffractogram=True):
    if diffractogram:
        files_to_delete = glob(os.path.join(folder_path, "*tl*.tif"))
    else:
        files_to_delete = glob(os.path.join(folder_path, "*cb*.tif"))
    # Delete the files
    for file in files_to_delete:
        try:
            os.remove(file)
            print(f"Deleted: {file}")
        except Exception as e:
            print(f"Error deleting {file}: {e}")
    print("Deletion process complete.")
    return

def load_hsi_frames(folder_path, file_prefix="tl_gen_", crop_padding=True):
    """
    Load hyperspectral frames from a specified folder, filtering by prefix and sorting numerically.
    With option to crop padding to 120x120.
    """
    tiff_files = [
        f for f in glob(os.path.join(folder_path, f"{file_prefix}*.tif"))
        if os.path.basename(f).startswith(file_prefix)  # Ensure the file starts with the prefix
    ]

    if not tiff_files:
        raise FileNotFoundError(f"No TIFF files found with prefix '{file_prefix}' in {folder_path}")

    # Extract numeric suffix while ignoring non-numeric parts
    def extract_number(filename):
        match = re.search(rf"{file_prefix}(\d+)", os.path.basename(filename))  # Look for numbers after prefix
        return int(match.group(1)) if match else float('inf')  # Assign large value if no number found

    tiff_files = sorted(tiff_files, key=extract_number)  # Sort based on extracted numeric suffix

    frames = []
    for file in tiff_files:
        hsi_frame = tiff.imread(file)  # Expecting shape (106, 128, 128)
        if hsi_frame.shape[0] != 106:
            raise ValueError(f"Unexpected shape {hsi_frame.shape} in {file}. Expected (106, 128, 128).")
        
        # Extract selected spectral bands
        selected_bands = hsi_frame[bands_to_display]
        
        # Crop padding if requested (from 128x128 to 120x120)
        if crop_padding:
            h, w = selected_bands.shape[1:]
            crop_size = 120
            start_h = (h - crop_size) // 2
            start_w = (w - crop_size) // 2
            selected_bands = selected_bands[:, start_h:start_h+crop_size, start_w:start_w+crop_size]
        
        frames.append(selected_bands)

    return np.array(frames), tiff_files

def enhance_frame(frame):
    """
    Apply image enhancement techniques to improve visual quality.
    """
    # Convert to uint8 for processing
    normalized = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(normalized)
    
    # Apply slight sharpening
    kernel = np.array([[-1, -1, -1],
                       [-1,  9, -1],
                       [-1, -1, -1]]) / 5.0
    sharpened = cv2.filter2D(enhanced, -1, kernel)
    
    # Apply slight noise reduction
    denoised = cv2.GaussianBlur(sharpened, (3, 3), 0.5)
    
    return denoised

def add_labels(frame, labels, font=cv2.FONT_HERSHEY_SIMPLEX):
    """
    Add wavelength labels above each spectral band with improved visibility.
    """
    height, width = frame.shape[:2]
    band_width = width // len(labels)
    
    # Create a black background for text for better visibility
    for i, label in enumerate(labels):
        # Position for text
        text_position = (i * band_width + 5, 20)
        
        # Add text shadow for better visibility
        cv2.putText(frame, f"{int(label)}nm", (text_position[0]+1, text_position[1]+1), 
                    font, 0.5, (0, 0, 0), 2, cv2.LINE_AA)
        
        # Add text in white
        cv2.putText(frame, f"{int(label)}nm", text_position, 
                    font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    return frame

def create_video_from_frames(frames, output_path, fps=15, enhance=True):
    """
    Create and save a video using OpenCV from a stack of stitched grayscale frames
    with optional enhancement for crisper results.
    """
    num_bands, height, width = frames[0].shape
    stitched_width = num_bands * width  # Side-by-side layout
    
    # Try different codecs in order of preference
    codecs = [
        ('mp4v', '.mp4'),    # Standard MPEG-4 codec
        ('MJPG', '.avi'),    # Motion JPEG
        ('XVID', '.avi'),    # XVID codec
        ('X264', '.mp4'),    # Another name for H.264 on some systems
        ('H264', '.mp4')     # Another variation of H.264
    ]
    
    # Set up video writer with first available codec
    video_writer = None
    used_codec = None
    used_extension = None
    
    for codec, extension in codecs:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        temp_path = output_path.rsplit('.', 1)[0] + extension
        
        print(f"Trying codec: {codec} with extension {extension}")
        video_writer = cv2.VideoWriter(
            temp_path, fourcc, fps, (stitched_width, height), isColor=False
        )
        
        if video_writer.isOpened():
            used_codec = codec
            used_extension = extension
            break
        else:
            video_writer.release()
            if os.path.exists(temp_path):
                os.remove(temp_path)
    
    if video_writer is None or not video_writer.isOpened():
        raise RuntimeError("Could not find a suitable codec for video writing. Try installing ffmpeg.")
    
    print(f"Successfully opened video writer with codec: {used_codec}")
    final_output_path = output_path.rsplit('.', 1)[0] + used_extension
    
    # For smoother transitions, we can create intermediate frames
    use_frame_interpolation = True
    
    if use_frame_interpolation and len(frames) > 1:
        interpolated_frames = []
        for i in range(len(frames)-1):
            # Add original frame
            interpolated_frames.append(frames[i])
            
            # Generate one intermediate frame (can add more if needed)
            alpha = 0.5  # Blend factor
            intermediate = alpha * frames[i] + (1 - alpha) * frames[i+1]
            interpolated_frames.append(intermediate)
        
        # Add the last frame
        interpolated_frames.append(frames[-1])
        frames = interpolated_frames
    
    # Write frames to video
    frame_count = 0
    for frame_set in frames:
        enhanced_bands = []
        
        # Process each band
        for band in frame_set:
            if enhance:
                enhanced_band = enhance_frame(band)
            else:
                enhanced_band = cv2.normalize(band, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            enhanced_bands.append(enhanced_band)
        
        # Stitch bands side-by-side
        stitched_frame = np.hstack(enhanced_bands)
        
        # Add labels
        labeled_frame = add_labels(stitched_frame, band_wavelengths)
        
        # Write to video
        video_writer.write(labeled_frame)
        frame_count += 1
    
    video_writer.release()
    print(f"Video saved to: {final_output_path}")
    print(f"Total frames written: {frame_count}")
    
    return final_output_path

# -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

# Configuration parameters
crop_padding = True  # Set to True to crop from 128x128 to 120x120
enhance_quality = True  # Apply enhancement techniques for crisper output

# GT File Deletion
diffractogram = False
folder_path = r"/uufs/chpc.utah.edu/common/home/u1528328/Documents/NASA_HSI/hyperspectral_pix2pix_W-NET/hyperspectral_pix2pix/results/hyperspectral_fruit_v2/test_latest/images"
delete_files(folder_path, diffractogram)

# HS Video Creation (Path & Filename needed)
chpc_video = r"/uufs/chpc.utah.edu/common/home/u1528328/Documents/NASA_HSI/processed_videos/polarimetric_fruit/fruit_35fps_0_degree_enhanced.mp4"

# Process and save video
os.makedirs(os.path.dirname(chpc_video), exist_ok=True)
frames, file_list = load_hsi_frames(folder_path, crop_padding=crop_padding)
final_path = create_video_from_frames(frames, chpc_video, fps=35, enhance=enhance_quality)
print(f"Final video path: {final_path}")