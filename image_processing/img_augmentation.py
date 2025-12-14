import os
from pathlib import Path
import numpy as np
import tifffile as tiff
from tqdm import tqdm

# === Base directories ===
# base_dir = r"D:\banknotes_4-15\processed\training"  # for local testing
base_dir = r"/scratch/general/nfs1/u1528328/img_dir/office_imaging/aligned_dataset/training"
cubert_dir = Path(base_dir) / "cubert"
thorlabs_dir = Path(base_dir) / "thorlabs"
output_dir = Path(base_dir) / "augmented"

# Output folders
aug_cubert_dir = output_dir / "cubert"
aug_thorlabs_dir = output_dir / "thorlabs"
aug_cubert_dir.mkdir(parents=True, exist_ok=True)
aug_thorlabs_dir.mkdir(parents=True, exist_ok=True)

# === 16 deterministic transforms: 4 rotations × H-flip × V-flip ===
def generate_transforms_and_names():
    transforms, names = [], []
    idx = 0
    for angle in (0, 90, 180, 270):
        for flip_h in (False, True):
            for flip_v in (False, True):
                transforms.append((angle, flip_h, flip_v))
                names.append(f"aug{idx:02d}_r{angle}_h{int(flip_h)}_v{int(flip_v)}")
                idx += 1
    return transforms, names

TRANSFORMS, AUG_NAMES = generate_transforms_and_names()

def get_spatial_axes(arr_shape):
    """
    Determine (h_axis, w_axis, c_axis or None) for 2D or 3D arrays.
    Assumes multi-channel TIFFs are 3D with the smallest dimension as channels.
    Handles (C,H,W) and (H,W,C) robustly.
    """
    if len(arr_shape) == 2:
        return 0, 1, None  # (H, W)
    if len(arr_shape) != 3:
        raise ValueError(f"Unsupported TIFF shape: {arr_shape}")

    c_axis = int(np.argmin(arr_shape))  # channel dimension is typically smallest
    spatial_axes = [ax for ax in range(3) if ax != c_axis]
    # Assign h_axis/w_axis deterministically
    h_axis, w_axis = spatial_axes[0], spatial_axes[1]
    return h_axis, w_axis, c_axis

def apply_transform(arr, angle, flip_h, flip_v):
    """
    Apply rotation and flips to the full multi-channel array using NumPy.
    - Rotation with np.rot90 across spatial axes (no per-frame loop).
    - Flips along spatial axes.
    Ensures the result is contiguous (tifffile-friendly).
    """
    h_axis, w_axis, _ = get_spatial_axes(arr.shape)
    k = (angle // 90) % 4
    out = np.rot90(arr, k=k, axes=(h_axis, w_axis))
    if flip_h:
        out = np.flip(out, axis=w_axis)
    if flip_v:
        out = np.flip(out, axis=h_axis)
    return np.ascontiguousarray(out)

def augment_directory(src_dir: Path, dst_dir: Path, overwrite: bool = False):
    files = sorted([p for p in src_dir.iterdir() if p.suffix.lower() == ".tif"])
    for src_path in tqdm(files, desc=f"Augmenting {src_dir.name}", total=len(files)):
        stem = src_path.stem

        # Read entire stack efficiently as a single ndarray
        arr = tiff.imread(src_path)

        for (angle, fh, fv), suffix in zip(TRANSFORMS, AUG_NAMES):
            out_name = f"{stem}_{suffix}.tif"
            out_path = dst_dir / out_name
            if out_path.exists() and not overwrite:
                continue

            arr_aug = apply_transform(arr, angle, fh, fv)
            # Write back preserving dtype and shape
            tiff.imwrite(out_path, arr_aug)

# === Run augmentation over both directories (independently, no pairing) ===
augment_directory(cubert_dir, aug_cubert_dir)
augment_directory(thorlabs_dir, aug_thorlabs_dir)

print(f"Done. 16× augmented images written under: {output_dir}")
