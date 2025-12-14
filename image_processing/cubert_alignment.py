import cv2
import numpy as np
import tifffile
import matplotlib.pyplot as plt
import os, re

# ===============================================================
# 0) Paths
# ===============================================================
tl_dir = r"D:\banknotes_4-15\original\thorlabs"
cb_dir = r"D:\banknotes_4-15\original\cubert"
aligned_cb_dir = r"D:\banknotes_4-15\aligned_cubert"
os.makedirs(aligned_cb_dir, exist_ok=True)

# index used to define homography (representative pair)
ref_idx = "73"

# ===============================================================
# 1) Build index → filename maps
# ===============================================================
get_idx = lambda f: re.search(r"(\d+)", f).group(1) if re.search(r"(\d+)", f) else None

tl_files = {get_idx(f): f for f in os.listdir(tl_dir) if f.lower().endswith(".tif")}
cb_files = {get_idx(f): f for f in os.listdir(cb_dir) if f.lower().endswith(".tif")}

# Keep only matched indices
matched_indices = sorted(set(tl_files.keys()) & set(cb_files.keys()), key=lambda x: int(x))
if not matched_indices:
    raise RuntimeError("No matching indices between Thorlabs and Cubert folders")

print("Matched indices:", matched_indices)
if ref_idx not in matched_indices:
    raise KeyError(f"ref_idx {ref_idx} not found in matched indices")

# ===============================================================
# 2) Load reference pair (for homography)
# ===============================================================
print(f"\nUsing index {ref_idx} to compute homography...")

tl_path_ref = os.path.join(tl_dir, tl_files[ref_idx])
cb_path_ref = os.path.join(cb_dir, cb_files[ref_idx])

# Thorlabs: first polarization channel
tl_raw = tifffile.imread(tl_path_ref)[0]  # shape ~ (2048, 2448)
print("Thorlabs raw shape:", tl_raw.shape)

# Cubert: full hyperspectral cube (Bands, H, W)
cb_cube_ref = tifffile.imread(cb_path_ref)  # e.g. (106, 410, 410)
print("Cubert cube shape:", cb_cube_ref.shape)

# ---------------------------------------------------------------
# 2a) Crop Thorlabs to 2048×2048 center
# ---------------------------------------------------------------
H_tl, W_tl = tl_raw.shape
crop = min(H_tl, W_tl)
x0 = (W_tl - crop) // 2
tl_crop = tl_raw[:, x0:x0 + crop]          # (2048, 2048)

print("Thorlabs cropped shape =", tl_crop.shape)

# ---------------------------------------------------------------
# 2b) Normalize helper
# ---------------------------------------------------------------
def norm(x):
    x = x.astype(np.float32)
    return (x - x.min()) / (x.max() - x.min() + 1e-8)

# ---------------------------------------------------------------
# 2c) Make a panchromatic Cubert reference (mean over bands)
# ---------------------------------------------------------------
cb_pan = norm(cb_cube_ref.mean(axis=0))    # (410, 410)
tl_norm = norm(tl_crop)

target = cb_pan.shape[0]                   # 410
tl_small = cv2.resize(tl_norm, (target, target), cv2.INTER_AREA)

print("Downsampled TL shape =", tl_small.shape, "  Cubert pan shape =", cb_pan.shape)

# ===============================================================
# 3) Manual point selection on downsampled TL and Cubert pan
# ===============================================================
print("\nStep 1: Click 4–6 corresponding points on DOWNSAMPLED THORLABS.")
print("Close the window when done.\n")

plt.figure(figsize=(5, 5))
plt.imshow(tl_small, cmap="gray")
plt.title("Downsampled Thorlabs (click points)")
pts_tl = plt.ginput(4, timeout=0)  # change 4→6 if you want more points
plt.close()

print("\nStep 2: Click SAME points (same order) on CUBERT PAN image.\n")

plt.figure(figsize=(5, 5))
plt.imshow(cb_pan, cmap="gray")
plt.title("Cubert panchromatic (click same points)")
pts_cb = plt.ginput(len(pts_tl), timeout=0)
plt.close()

pts_tl = np.float32(pts_tl).reshape(-1, 1, 2)
pts_cb = np.float32(pts_cb).reshape(-1, 1, 2)

# ---------------------------------------------------------------
# 3a) Compute homography in 410×410 domain
# ---------------------------------------------------------------
H_small, _ = cv2.findHomography(pts_cb, pts_tl, 0)
print("\nHomography (small 410×410 domain):\n", H_small)

# quick check: warp panchromatic Cubert
cb_pan_warp = cv2.warpPerspective(cb_pan, H_small, (target, target))

overlay_ref = np.stack([tl_small, cb_pan_warp, np.zeros_like(tl_small)], axis=-1)
plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1); plt.imshow(tl_small, cmap="gray"); plt.title("TL small"); plt.axis("off")
plt.subplot(1, 3, 2); plt.imshow(cb_pan_warp, cmap="gray"); plt.title("Cubert pan warped"); plt.axis("off")
plt.subplot(1, 3, 3); plt.imshow(overlay_ref); plt.title("Overlay R=TL, G=CB warped"); plt.axis("off")
plt.tight_layout()
plt.show()

# ===============================================================
# 4) Apply this homography to ALL Cubert cubes in the dataset
# ===============================================================
print("\nApplying homography to all Cubert cubes and saving...")

for idx in matched_indices:
    cb_path = os.path.join(cb_dir, cb_files[idx])
    cb_cube = tifffile.imread(cb_path).astype(np.float32)  # (Bands, H, W)

    bands, H_cb, W_cb = cb_cube.shape
    if H_cb != target or W_cb != target:
        raise ValueError(f"Cubert cube {cb_path} has shape {(bands, H_cb, W_cb)}, expected (*, {target}, {target})")

    cb_aligned = np.zeros_like(cb_cube)

    for b in range(bands):
        cb_aligned[b] = cv2.warpPerspective(cb_cube[b], H_small, (target, target))

    out_name = f"aligned_image_{idx}_cubert.tif"
    out_path = os.path.join(aligned_cb_dir, out_name)
    tifffile.imwrite(out_path, cb_aligned.astype(np.float32))
    print("Saved", out_path)

print("\nAll Cubert hyperspectral cubes aligned at native 410×410 and written to:")
print(aligned_cb_dir)
