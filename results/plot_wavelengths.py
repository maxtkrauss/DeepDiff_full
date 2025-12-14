import os
import tifffile
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------------------------------------
# User paths
# -----------------------------------------------------------
IMAGE_DIR = r"Z:\Probabalistic_UNET_full\results\office_scene_full_pol0\validation_latest\images"

# Wavelengths to plot
wavelengths = [450, 550, 650, 750, 850]
band_indices = [(wl - 450) // 4 for wl in wavelengths]

# -----------------------------------------------------------
# Find first GT / REC pair
# -----------------------------------------------------------
files = sorted(os.listdir(IMAGE_DIR))
gt_files = [f for f in files if f.startswith("cb_raw")]
rec_files = [f for f in files if f.startswith("tl_gen")]

gt_path  = os.path.join(IMAGE_DIR, gt_files[1])
rec_path = os.path.join(IMAGE_DIR, rec_files[1])

gt_cube  = tifffile.imread(gt_path)
rec_cube = tifffile.imread(rec_path)

# Normalization helper
def norm(img):
    return (img - img.min()) / (img.max() - img.min() + 1e-8)

# -----------------------------------------------------------
# Plot 2 rows × 5 columns
# -----------------------------------------------------------
fig, axs = plt.subplots(2, len(wavelengths), figsize=(12, 4))

for col, (wl, idx) in enumerate(zip(wavelengths, band_indices)):
    gt_img  = norm(gt_cube[idx])
    rec_img = norm(rec_cube[idx])

    # Top row: Ground Truth
    axs[0, col].imshow(gt_img, cmap="gray")
    axs[0, col].set_title(f"{wl} nm", fontsize=10)
    axs[0, col].axis("off")

    # Bottom row: Reconstruction
    axs[1, col].imshow(rec_img, cmap="gray")
    axs[1, col].axis("off")

# Row labels
axs[0, 0].set_ylabel("Ground Truth", fontsize=12)
axs[1, 0].set_ylabel("Reconstruction", fontsize=12)

plt.tight_layout(pad=0.2)
plt.show()
