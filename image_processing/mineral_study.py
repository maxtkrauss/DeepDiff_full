import os
import tifffile
import numpy as np
import spectral as spy
from datetime import datetime

# --------------------------------------------------------------------
# Input Cubert files (your list)
# --------------------------------------------------------------------
cubert_files = [
    r"D:\11-13-25\cubert\image_19_cubert.tif",
    r"D:\11-13-25\cubert\image_5_cubert.tif",
    r"D:\11-13-25\cubert\image_6_cubert.tif",
    r"D:\11-13-25\cubert\image_7_cubert.tif",
    r"D:\11-13-25\cubert\image_8_cubert.tif",
    r"D:\11-13-25\cubert\image_9_cubert.tif",
    r"D:\11-13-25\cubert\image_10_cubert.tif",
    r"D:\11-13-25\cubert\image_11_cubert.tif",
    r"D:\11-13-25\cubert\image_12_cubert.tif",
    r"D:\11-13-25\cubert\image_13_cubert.tif",
    r"D:\11-13-25\cubert\image_14_cubert.tif",
    r"D:\11-13-25\cubert\image_15_cubert.tif",
    r"D:\11-13-25\cubert\image_16_cubert.tif",
    r"D:\11-13-25\cubert\image_17_cubert.tif",
    r"D:\11-13-25\cubert\image_18_cubert.tif",
]

# All labeled as "Sample" since specific mineral names unknown
mineral_names = ["Sample"] * len(cubert_files)

# --------------------------------------------------------------------
# Output folder setup
# --------------------------------------------------------------------
today = datetime.now().strftime("%Y-%m-%d")

out_envi  = rf"D:\HS_Mineral_{today}_ENVI"
out_tiffs = rf"D:\HS_Mineral_{today}_TIFF"

os.makedirs(out_envi, exist_ok=True)
os.makedirs(out_tiffs, exist_ok=True)

# --------------------------------------------------------------------
# Cubert wavelength list (450–870 nm, 4 nm steps)
# --------------------------------------------------------------------
def cubert_wavelengths(num_bands):
    return 450 + 4 * np.arange(num_bands)

# --------------------------------------------------------------------
# Processing loop
# --------------------------------------------------------------------
for idx, (path, mineral) in enumerate(zip(cubert_files, mineral_names)):
    print(f"Processing {path}")

    # Load cube (bands, H, W)
    cube = tifffile.imread(path).astype(np.float32)
    bands, H, W = cube.shape
    wavelengths = cubert_wavelengths(bands)

    # Clean output name
    clean_name = mineral.replace(" ", "_")
    base = f"{clean_name}_{today}_{idx:02d}"

    # ------------------------------------------------
    # Save TIFF (unchanged)
    # ------------------------------------------------
    out_tif = os.path.join(out_tiffs, base + ".tif")
    tifffile.imwrite(out_tif, cube, photometric='minisblack')

    # ------------------------------------------------
    # Save ENVI (requires (H, W, bands) shape)
    # ------------------------------------------------
    cube_env = np.transpose(cube, (1, 2, 0))  # (H, W, bands)

    out_hdr = os.path.join(out_envi, base + ".hdr")

    spy.envi.save_image(
        out_hdr,
        cube_env,
        dtype=np.float32,
        interleave='bsq',  # force correct axis meaning
        force=True,
        metadata={
            'wavelength': list(map(float, wavelengths)),
            'wavelength units': 'nm',
            'interleave': 'bsq',
            'sensor type': 'Cubert S20 ULTRIS',
            'description': f"Hyperspectral mineral cube: {mineral}",
        }
    )

print("\n✔ All files processed and exported successfully!")
print(f"   ENVI folder: {out_envi}")
print(f"   TIFF folder: {out_tiffs}")
