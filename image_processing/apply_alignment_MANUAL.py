import cv2
import numpy as np
import tifffile
import matplotlib.pyplot as plt
import os, re

# ===============================================================
# USER PATHS
# ===============================================================
tl_dir = r"D:\banknotes_4-15\original\thorlabs"
cb_dir = r"D:\banknotes_4-15\original\cubert"

output_dir = r"D:\banknotes_4-15\registered_cubert"
os.makedirs(output_dir, exist_ok=True)

print("Thorlabs folder:", tl_dir)
print("Cubert folder:", cb_dir)
print("Output folder:", output_dir)


# ===============================================================
# 1) Helper: extract numeric ID from filename
# ===============================================================
def get_idx(f):
    m = re.search(r"(\d+)", f)
    return m.group(1) if m else None


# ===============================================================
# 2) Build dictionaries of files (TL and Cubert)
# ===============================================================
tl_files = {get_idx(f): f for f in os.listdir(tl_dir) if f.endswith(".tif")}
cb_files = {get_idx(f): f for f in os.listdir(cb_dir) if f.endswith(".tif")}

common_ids = sorted(set(tl_files.keys()) & set(cb_files.keys()))

print(f"Found {len(common_ids)} matched image pairs.\n")


# ===============================================================
# 3) --- Compute homography ONCE using the FIRST image pair ---
# ===============================================================
first_id = common_ids[0]

print(f"Using first pair (ID = {first_id}) to compute homography.\n")

# Load Thorlabs
tl_path = os.path.join(tl_dir, tl_files[first_id])
tl_raw_stack = tifffile.imread(tl_path)
tl_raw = tl_raw_stack[0]      # (first polarization frame)

# Crop Thorlabs to 2048×2048
H, W = tl_raw.shape
crop_size = min(H, W)
x0 = (W - crop_size)//2
tl_crop = tl_raw[:, x0:x0 + crop_size]

# Downsample to 410×410 for homography domain
TL_SIZE = 410
tl_410 = cv2.resize(tl_crop, (TL_SIZE, TL_SIZE), cv2.INTER_AREA)

# Load Cubert (full hyperspectral cube)
cb_path = os.path.join(cb_dir, cb_files[first_id])
cube = tifffile.imread(cb_path)  # (106,410,410)
cb_pan = cube.mean(axis=0)       # panchromatic for clicking


# ===============================================================
# 4) Manual click correspondences on first pair
# ===============================================================
print("\nCLICK 4–6 POINTS on THORLABS 410×410")
plt.figure(figsize=(5,5))
plt.imshow(tl_410, cmap='gray')
pts_tl = plt.ginput(4, timeout=0)
plt.close()

print("\nCLICK SAME POINTS on CUBERT PAN")
plt.figure(figsize=(5,5))
plt.imshow(cb_pan, cmap='gray')
pts_cb = plt.ginput(4, timeout=0)
plt.close()

pts_tl = np.float32(pts_tl).reshape(-1,1,2)
pts_cb = np.float32(pts_cb).reshape(-1,1,2)

# Compute homography: Cubert → TL domain
H_map, _ = cv2.findHomography(pts_cb, pts_tl, method=0)
print("\nHomography computed:\n", H_map, "\n")


# ===============================================================
# 5) Apply SAME homography to EVERY Cubert image
# ===============================================================
for img_id in common_ids:
    print(f"Processing ID: {img_id} ...")

    cb_path = os.path.join(cb_dir, cb_files[img_id])
    cube = tifffile.imread(cb_path)     # shape: (106,410,410)
    bands, Hc, Wc = cube.shape

    cube_registered = np.zeros_like(cube)

    for i in range(bands):
        cube_registered[i] = cv2.warpPerspective(
            cube[i],
            H_map,
            (Wc, Hc),
            flags=cv2.INTER_LINEAR
        )

    # Save registered cube
    out_name = cb_files[img_id].replace(".tif", ".tif")
    out_path = os.path.join(output_dir, out_name)

    tifffile.imwrite(out_path, cube_registered.astype(cube.dtype))
    print(f" → Saved {out_name}")

print("\nALL CUBERT IMAGES REGISTERED SUCCESSFULLY.\n")
