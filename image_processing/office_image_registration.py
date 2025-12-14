import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from glob import glob
try:
    import tifffile
except ImportError:
    print("tifffile not found, using skimage")
    tifffile = None
from skimage import io

def normalize_to_8bit(img):
    if img is None:
        return None
    
    print(f"Original stats - Shape: {img.shape}, Min: {img.min()}, Max: {img.max()}, Dtype: {img.dtype}")
    
    # Handle multi-channel images (create panchromatic)
    if len(img.shape) > 2 and img.shape[2] > 3:  # assuming channels are last or first
        # If TIFF is (Frames, H, W) or (C, H, W)
        if img.ndim == 3:
            if img.shape[0] < img.shape[1] and img.shape[0] < img.shape[2]:
                # (C, H, W) or (Frames, H, W)
                print(f"Detected (C, H, W) format with {img.shape[0]} channels. Averaging...")
                img = np.mean(img, axis=0)
            elif img.shape[2] < img.shape[0] and img.shape[2] < img.shape[1]:
                # (H, W, C)
                print(f"Detected (H, W, C) format with {img.shape[2]} channels. Averaging...")
                img = np.mean(img, axis=2)
    
    # Handle 16-bit and float images
    if img.dtype == np.uint16 or img.dtype == np.int32:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
        img = np.uint8(img)
    elif img.dtype == np.float32 or img.dtype == np.float64:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
        img = np.uint8(img)
        
    # Convert to grayscale if needed
    if len(img.shape) == 3 and img.shape[2] == 3:
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    elif len(img.shape) == 2:
        img_gray = img
    else:
        img_gray = img
        
    return img_gray.astype(np.uint8)

def compute_global_transform(pairs, sample_size=20):
    print(f"Computing global transform from {min(len(pairs), sample_size)} pairs...")
    transforms = []
    
    for i in range(min(len(pairs), sample_size)):
        thor_path, cubert_path = pairs[i]
        try:
            # Load and preprocess
            if tifffile:
                img_thor = tifffile.imread(thor_path)
                img_cubert = tifffile.imread(cubert_path)
            else:
                img_thor = io.imread(thor_path)
                img_cubert = io.imread(cubert_path)
                
            if img_thor is None or img_cubert is None:
                continue

            print(f"\nPair {i}:")
            print("  Normalizing Cubert...")
            gray_fixed = normalize_to_8bit(img_cubert)
            print("  Normalizing Thorlabs...")
            gray_moving = normalize_to_8bit(img_thor)

            # Center crop Moving (Thorlabs) to square
            h_moving, w_moving = gray_moving.shape[:2]
            min_dim = min(h_moving, w_moving)
            start_x = (w_moving - min_dim) // 2
            start_y = (h_moving - min_dim) // 2
            gray_moving_cropped = gray_moving[start_y:start_y+min_dim, start_x:start_x+min_dim]

            # Resize Moving to match Cubert resolution
            h_fixed, w_fixed = gray_fixed.shape[:2]
            target_size = h_fixed  # Cubert is 410x410, so use that
            gray_moving_resized = cv2.resize(gray_moving_cropped, (target_size, target_size))

            # Enhance contrast with CLAHE
            clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8,8))
            gray_fixed_enhanced = clahe.apply(gray_fixed)
            gray_moving_enhanced = clahe.apply(gray_moving_resized)

            # Detect & Match features
            try:
                detector = cv2.SIFT_create(contrastThreshold=0.01, edgeThreshold=20)
                print("  Using SIFT")
            except:
                detector = cv2.ORB_create(nfeatures=10000)
                print("  Using ORB")

            kp1, des1 = detector.detectAndCompute(gray_moving_enhanced, None)
            kp2, des2 = detector.detectAndCompute(gray_fixed_enhanced, None)

            if des1 is None or des2 is None:
                print("  No features detected.")
                continue

            if isinstance(detector, cv2.SIFT):
                FLANN_INDEX_KDTREE = 1
                index_params = dict(algorithm = FLANN_INDEX_KDTREE, trees = 5)
                search_params = dict(checks = 50)
                matcher = cv2.FlannBasedMatcher(index_params, search_params)
                matches = matcher.knnMatch(des1, des2, k=2)
                good = []
                for m, n in matches:
                    if m.distance < 0.8 * n.distance:
                        good.append(m)
            else:
                matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
                matches = matcher.match(des1, des2)
                good = sorted(matches, key=lambda x: x.distance)
                good = good[:int(len(good)*0.2)]

            print(f"  Good matches: {len(good)}")
            if len(good) < 4:
                print("  Not enough matches for affine transform.")
                continue

            src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

            M, mask = cv2.estimateAffinePartial2D(
                src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=5.0
            )
            if M is not None:
                transforms.append(M)
                print(f"  Pair {i}: Success")
            else:
                print(f"  Pair {i}: Failed to compute transform")
                
        except Exception as e:
            print(f"  Pair {i}: Error {e}")
            continue

    if not transforms:
        return None

    # Compute median transform (robust to outliers)
    transforms = np.array(transforms)
    global_M = np.median(transforms, axis=0)
    
    print("\nGlobal Median Transform:")
    print(global_M)
    return global_M

def apply_transform(thor_path, cubert_path, M):
    # Load
    if tifffile:
        img_thor = tifffile.imread(thor_path)
        img_cubert = tifffile.imread(cubert_path)
    else:
        img_thor = io.imread(thor_path)
        img_cubert = io.imread(cubert_path)

    # Normalize
    gray_fixed = normalize_to_8bit(img_cubert)
    gray_moving = normalize_to_8bit(img_thor)

    # Center crop Moving (Thorlabs)
    h_moving, w_moving = gray_moving.shape[:2]
    min_dim = min(h_moving, w_moving)
    start_x = (w_moving - min_dim) // 2
    start_y = (h_moving - min_dim) // 2
    gray_moving_cropped = gray_moving[start_y:start_y+min_dim, start_x:start_x+min_dim]

    # Resize Moving to match Cubert resolution
    h_fixed, w_fixed = gray_fixed.shape[:2]
    target_size = h_fixed
    gray_moving_resized = cv2.resize(gray_moving_cropped, (target_size, target_size))

    # Warp using GLOBAL M into Cubert space
    h, w = gray_fixed.shape
    img_aligned = cv2.warpAffine(gray_moving_resized, M, (w, h))
    
    # Overlay (R=aligned Thorlabs, G=fixed Cubert, B=0)
    zeros = np.zeros_like(gray_fixed)
    rg_overlay = cv2.merge([zeros, img_aligned, gray_fixed])
    
    return gray_fixed, img_aligned, rg_overlay

def NCC(a, b):
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    a = (a - a.mean()) / (a.std() + 1e-8)
    b = (b - b.mean()) / (b.std() + 1e-8)
    return np.mean(a * b)



def main():
    # New CHPC paths for this HDR sequence
    base_dir = "/scratch/general/nfs1/u1528328/img_dir/office_imaging/office_imaging/hdr_seq_20251205_105142"
    thor_path = os.path.join(base_dir, "hdr_result_thorlabs.tif")
    cubert_path = os.path.join(base_dir, "hdr_result_cubert.tif")

    if not os.path.exists(thor_path) or not os.path.exists(cubert_path):
        print("Could not find Thorlabs or Cubert file in:", base_dir)
        print("Thorlabs path:", thor_path)
        print("Cubert path:", cubert_path)
        return

    # Single pair for now, but still using global transform logic
    all_pairs = [(thor_path, cubert_path)]

    # Compute Global Transform from this pair
    global_M = compute_global_transform(all_pairs, sample_size=1)
    
    if global_M is None: 
        print("Failed to compute global transform.")
        return
    
    

    # Apply and visualize
    fixed, aligned, overlay = apply_transform(thor_path, cubert_path, global_M)

    # =============================================================
    # NEW: Correct application of the affine transform to 2048×2048
    # =============================================================

    print("\n--- Computing full-resolution warp (corrected) ---")

    thor_full = tifffile.imread(thor_path)  # (5, 2048, 2448)
    thor_pan = thor_full.mean(axis=0).astype(np.float32)

    # --- Center crop full Thorlabs to square: 2048×2048 ---
    H, W = thor_pan.shape
    min_dim = min(H, W)
    sx = (W - min_dim) // 2
    sy = (H - min_dim) // 2
    thor_crop = thor_pan[sy:sy+min_dim, sx:sx+min_dim]  # now 2048×2048

    # Scale from 410 → 2048
    s = thor_crop.shape[0] / fixed.shape[0]   # ~4.995

    # Correct scaling of affine matrix
    M_full = global_M.copy()
    M_full[0, 2] *= s
    M_full[1, 2] *= s

    # Warp using FULL crop resolution and OBTAIN 2048×2048 warp
    thor_warp_fullres = cv2.warpAffine(thor_crop, M_full, (thor_crop.shape[1], thor_crop.shape[0]))

    # Downsample to Cubert size for comparison
    thor_warp_410 = cv2.resize(thor_warp_fullres, (fixed.shape[1], fixed.shape[0]))

    # Overlay for visualization
    overlay_full = np.dstack([
        thor_warp_410.astype(np.float32),
        fixed.astype(np.float32),
        np.zeros_like(fixed)
    ])

    # =============================================================
    # Plot the corrected full-res warp
    # =============================================================
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(fixed, cmap='gray')
    plt.title("Cubert (Reference)")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(thor_warp_410, cmap='gray')
    plt.title("Corrected Full-Resolution Warp → 410x410")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(overlay_full)
    plt.title("Corrected Overlay (Full-Res Warp)")
    plt.axis("off")

    plt.tight_layout()
    plt.show()



    # -------------------- Quantitative metrics --------------------
    def NCC(a, b):
        a = a.astype(np.float32)
        b = b.astype(np.float32)
        a = (a - a.mean()) / (a.std() + 1e-8)
        b = (b - b.mean()) / (b.std() + 1e-8)
        return np.mean(a * b)

    from skimage.metrics import structural_similarity as ssim

    # Raw NCC
    ncc_score = NCC(fixed, aligned)

    # SSIM
    ssim_score = ssim(fixed, aligned, data_range=aligned.max() - aligned.min())

    # Edge-based NCC
    edges_fixed = cv2.Canny(fixed, 30, 80)
    edges_aligned = cv2.Canny(aligned, 30, 80)
    edge_ncc = NCC(edges_fixed, edges_aligned)

    print("\n===== Alignment Metrics =====")
    print("NCC:", ncc_score)
    print("SSIM:", ssim_score)
    print("Edge-based NCC:", edge_ncc)
    print("=============================\n")



    plt.figure(figsize=(15,5))
    plt.subplot(1,3,1)
    plt.imshow(fixed, cmap='gray')
    plt.title("Target (Cubert)")
    plt.axis('off')

    plt.subplot(1,3,2)
    plt.imshow(aligned, cmap='gray')
    plt.title("Aligned Thorlabs")
    plt.axis('off')

    plt.subplot(1,3,3)
    plt.imshow(overlay)
    plt.title("R-G Overlay (Thorlabs→Cubert)")
    plt.axis('off')

    plt.tight_layout()
    plt.show()

    # Optional: save aligned Thorlabs
    out_aligned = os.path.join(base_dir, "hdr_result_thorlabs_registered_to_cubert.tif")
    if tifffile:
        tifffile.imwrite(out_aligned, aligned.astype(np.float32))
        print("Saved aligned Thorlabs to:", out_aligned)

if __name__ == "__main__":
    main()
