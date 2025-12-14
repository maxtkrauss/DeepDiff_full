import cv2, numpy as np, tifffile, matplotlib.pyplot as plt, os, re

# -------------------------------------------------------------
# 1) Load reference pair for manual alignment
# -------------------------------------------------------------
tl_dir = r"D:\banknotes_4-15\original\thorlabs"
cb_dir = r"D:\banknotes_4-15\original\cubert"
ref_idx = "73"   # reference index for clicking

get_idx = lambda f: re.search(r"(\d+)", f).group(1)
tl_files = {get_idx(f): f for f in os.listdir(tl_dir) if f.endswith(".tif")}
cb_files = {get_idx(f): f for f in os.listdir(cb_dir) if f.endswith(".tif")}

# Load first Thorlabs channel
tl = tifffile.imread(os.path.join(tl_dir, tl_files[ref_idx]))[0]
Htl, Wtl = tl.shape

# Crop Thorlabs to square
crop = min(Htl, Wtl)
x0 = (Wtl-crop)//2
tl = tl[:, x0:x0+crop]

# Normalize for viewing
norm = lambda x: (x-x.min())/(x.max()-x.min()+1e-8)
tl_n = norm(tl)

# Load Cubert band 0 at native 410×410
cb = tifffile.imread(os.path.join(cb_dir, cb_files[ref_idx]))[0]
cb_n = norm(cb)

# -------------------------------------------------------------
# 2) User clicks 4–6 corresponding points
# -------------------------------------------------------------
print("\nClick 4 points on THORLABS, then close window.\n")
plt.imshow(tl_n, cmap="gray")
pts_tl = plt.ginput(4, timeout=0)
plt.close()

print("\nClick SAME 4 points on CUBERT (native resolution), then close.\n")
plt.imshow(cb_n, cmap="gray")
pts_cb = plt.ginput(4, timeout=0)
plt.close()

pts_tl = np.float32(pts_tl).reshape(-1,1,2)
pts_cb = np.float32(pts_cb).reshape(-1,1,2)

# -------------------------------------------------------------
# 3) Compute homography mapping Cubert->Thorlabs square
# -------------------------------------------------------------
H_cubert_to_thorlabs, _ = cv2.findHomography(pts_cb, pts_tl, 0)

print("\nHomography (Cubert native → Thorlabs square):\n", H_cubert_to_thorlabs)

# Save to disk
np.save("homography_cubert_to_thorlabs.npy", H_cubert_to_thorlabs)
print("\nSaved homography to homography_cubert_to_thorlabs.npy\n")

# -------------------------------------------------------------
# 4) For visualization only (Thorlabs resolution)
# -------------------------------------------------------------
Hsize = tl_n.shape[0]
cb_align_large = cv2.warpPerspective(cb_n, H_cubert_to_thorlabs, (Hsize, Hsize))

overlay = np.stack([tl_n, cb_align_large, np.zeros_like(tl_n)], axis=-1)
plt.imshow(overlay)
plt.title("Alignment Check (high-res Thorlabs view)")
plt.axis("off")
plt.show()
