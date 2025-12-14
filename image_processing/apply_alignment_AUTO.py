import os
import cv2
import numpy as np
from glob import glob
import tifffile


# -------------------------------
# Utility
# -------------------------------
def to_pan(img):
    """Convert (C,H,W) → single panchromatic (H,W)."""
    if img.ndim == 3:
        return img.mean(axis=0).astype(np.float32)
    return img.astype(np.float32)


# -------------------------------
# Compute the 410×410 transform
# -------------------------------
def compute_M410(thor_path, cubert_path):
    """Compute the affine transform between resized Thorlabs and Cubert."""

    thor = tifffile.imread(thor_path)   # (5, 2048, 2448)
    cu   = tifffile.imread(cubert_path) # (106, 410, 410)

    thor_pan = to_pan(thor)
    cu_pan   = to_pan(cu)

    # ---- crop Thorlabs to 2048×2048 ----
    Ht, Wt = thor_pan.shape
    min_dim = min(Ht, Wt)
    sx = (Wt - min_dim)//2
    sy = (Ht - min_dim)//2
    thor_crop = thor_pan[sy:sy+min_dim, sx:sx+min_dim]

    # ---- resize to Cubert ----
    thor_410 = cv2.resize(thor_crop, (410, 410))
    cu_410   = cu_pan

    # ---- 8-bit + CLAHE ----
    def prep(im):
        im = cv2.normalize(im, None, 0,255, cv2.NORM_MINMAX).astype(np.uint8)
        return cv2.createCLAHE(4.0).apply(im)

    A = prep(thor_410)
    B = prep(cu_410)

    # ---- detect features ----
    try:
        sift = cv2.SIFT_create()
        kp1, des1 = sift.detectAndCompute(A, None)
        kp2, des2 = sift.detectAndCompute(B, None)
        if des1 is None or des2 is None:
            raise ValueError("SIFT failed")
        flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=30))
        matches = flann.knnMatch(des1, des2, k=2)
        good = [m for m,n in matches if m.distance < 0.75*n.distance]
        if len(good) < 8:
            raise ValueError("Too few SIFT matches")
    except:
        orb = cv2.ORB_create(5000)
        kp1, des1 = orb.detectAndCompute(A, None)
        kp2, des2 = orb.detectAndCompute(B, None)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        good = sorted(bf.match(des1, des2), key=lambda x:x.distance)[:300]
        if len(good) < 8:
            raise ValueError("ORB also failed")

    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1,1,2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1,1,2)

    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC)
    print("Estimated M_410:\n", M)
    return M


# -------------------------------------------------------
# Warp FULL RESOLUTION Thorlabs using scaled M410
# -------------------------------------------------------
def warp_fullres(thor_path, cubert_path, M410):
    """Return (5,410,410) registered Thorlabs stack."""

    thor = tifffile.imread(thor_path)   # (5,2048,2448)
    cu   = tifffile.imread(cubert_path) # (106,410,410)
    Hc, Wc = cu.shape[1:]

    # ----- crop Thorlabs pan -----
    thor_pan = thor.mean(axis=0)
    Ht, Wt = thor_pan.shape
    min_dim = min(Ht, Wt)
    sx = (Wt - min_dim)//2
    sy = (Ht - min_dim)//2

    crop_size = min_dim  # 2048
    scale = crop_size / Hc   # 2048/410 ≈ 4.995

    # ----- scale affine translation -----
    Mfull = M410.copy()
    Mfull[0,2] *= scale
    Mfull[1,2] *= scale

    # ---- warp ALL 5 channels ----
    aligned = []
    for ch in range(thor.shape[0]):
        img = thor[ch][sy:sy+crop_size, sx:sx+crop_size]
        warped_full = cv2.warpAffine(img, Mfull, (crop_size, crop_size))
        warped_410  = cv2.resize(warped_full, (Wc, Hc))
        aligned.append(warped_410)

    return np.stack(aligned, axis=0)


# -------------------------------------------------------
# Batch processor
# -------------------------------------------------------
def batch_register():
    base   = "/scratch/general/nfs1/u1528328/img_dir/office_imaging/office_imaging"
    outdir = "/scratch/general/nfs1/u1528328/img_dir/office_imaging/aligned_dataset"

    os.makedirs(f"{outdir}/cubert", exist_ok=True)
    os.makedirs(f"{outdir}/thorlabs", exist_ok=True)

    # pick reference
    ref = f"{base}/hdr_seq_20251205_105142"

    M410 = compute_M410(
        f"{ref}/hdr_result_thorlabs.tif",
        f"{ref}/hdr_result_cubert.tif"
    )

    seqs = sorted(glob(f"{base}/hdr_seq_*"))
    print(f"Found {len(seqs)} sequences.")

    for seq in seqs:
        name = os.path.basename(seq)

        cu_path = f"{seq}/hdr_result_cubert.tif"
        th_path = f"{seq}/hdr_result_thorlabs.tif"

        if not os.path.exists(cu_path) or not os.path.exists(th_path):
            print(f"[SKIP] Missing TIFFs in {name}")
            continue

        print(f"[PROCESS] {name}")

        # Save Cubert as-is
        cu_out = f"{outdir}/cubert/{name}_cubert.tif"
        tifffile.imwrite(cu_out, tifffile.imread(cu_path))

        # Warp Thorlabs
        aligned = warp_fullres(th_path, cu_path, M410)
        th_out = f"{outdir}/thorlabs/{name}_thorlabs.tif"
        tifffile.imwrite(th_out, aligned.astype(np.float32))

        print(f"Saved → {th_out}")

    print("\n=== BATCH COMPLETE ===")


if __name__ == "__main__":
    batch_register()
