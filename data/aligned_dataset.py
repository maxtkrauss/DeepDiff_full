import os
from data.base_dataset import BaseDataset
from data.image_folder import make_dataset
from skimage import io
import torch
import numpy as np
import torch.nn.functional as F
import cv2


def upsample_bicubic(hsi, target_size=(660, 660)):
    """Upsample each spectral band via bicubic interpolation."""
    upsampled = np.zeros((hsi.shape[0], *target_size), dtype=np.float32)
    for i in range(hsi.shape[0]):
        upsampled[i] = cv2.resize(hsi[i], target_size, interpolation=cv2.INTER_CUBIC)
    return upsampled


def pad_to_multiple(img, multiple=512):
    """Pad spatial dims (H, W) to next multiple of `multiple` (zero padding)."""
    h, w = img.shape[-2:]
    new_h = int(np.ceil(h / multiple) * multiple)
    new_w = int(np.ceil(w / multiple) * multiple)
    pad_h = new_h - h
    pad_w = new_w - w

    # define top/bottom/left/right properly
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left

    if pad_h > 0 or pad_w > 0:
        img = np.pad(
            img,
            ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right)),
            mode='constant',
            constant_values=0
        )
        # print(f"[PAD] A padded from {h}×{w} → {new_h}×{new_w} "
        #    f"(T={pad_top}, B={pad_bottom}, L={pad_left}, R={pad_right})")
    else:
        print(f"[PAD] No padding needed for {h}×{w}")
    return img

def center_crop_to_square(img, size=2048):
    """
    Supports:
        - torch.Tensor (C, H, W)
        - torch.Tensor (1, C, H, W)
        - numpy array equivalent
    Returns:
        Cropped shape: (C, size, size)
    """

    # Handle batch dimension
    squeeze_batch = False
    if img.ndim == 4:
        squeeze_batch = True
        img = img.squeeze(0)
    
    if img.ndim != 3:
        raise ValueError(f"center_crop_to_square expected 3D or 4D tensor, got shape {tuple(img.shape)}")

    C, H, W = img.shape

    top = max(0, (H - size) // 2)
    left = max(0, (W - size) // 2)

    cropped = img[:, top:top+size, left:left+size]

    return cropped



class AlignedDataset(BaseDataset):
    """Paired dataset for Thorlabs (A) and Cubert (B)."""

    def __init__(self, opt):
        BaseDataset.__init__(self, opt)
        self.dir_A = os.path.join(opt.dataroot, opt.phase, 'thorlabs')
        self.dir_B = os.path.join(opt.dataroot, opt.phase, 'cubert')

        self.A_paths = sorted(make_dataset(self.dir_A, opt.max_dataset_size))
        self.B_paths = sorted(make_dataset(self.dir_B, opt.max_dataset_size))
        self.A_size = len(self.A_paths)
        self.B_size = len(self.B_paths)

        self.input_nc = opt.output_nc if opt.direction == 'BtoA' else opt.input_nc
        self.output_nc = opt.input_nc if opt.direction == 'BtoA' else opt.output_nc

        self.opt = opt
        self.polarization = opt.polarization
        self.video_mode = opt.video_mode
        self.GT_upsample = opt.GT_upsample
        self.norm_bitwise = opt.norm_bitwise

    def __getitem__(self, index):
        """Return one paired (A,B) sample."""
        A_path = self.A_paths[index % self.A_size]
        A = io.imread(A_path).astype(np.float32)  # (5, 660, 660)

        if not self.video_mode:
            B_path = self.B_paths[index % self.B_size]
            B = io.imread(B_path).astype(np.float32)  # (106, 410, 410)
        else:
            B_path = 'dummy'
            B = np.zeros((106, 410, 410), dtype=np.float32)

        # ---------------- Normalize ----------------
        if self.norm_bitwise:
            A /= 4095
            B /= 4095
        else:
            A = (A - A.min()) / (A.max() - A.min() + 1e-8)
            B = (B - B.min()) / (B.max() - B.min() + 1e-8)

        # ---------------- Polarization selection ----------------
        pol_map = {0: 0, 45: 1, 90: 2, 135: 3}
        if self.polarization in pol_map:
            A = A[pol_map[self.polarization]:pol_map[self.polarization] + 1, :, :]
        else:
            raise ValueError(f"Invalid polarization: {self.polarization}")

        # ---------------- Ground-truth handling ----------------
        if self.GT_upsample:
            B = upsample_bicubic(B, (660, 660))  # (106, 660, 660)

        # ---------------- Convert to tensors ----------------
        A = torch.from_numpy(A).float()
        B = torch.from_numpy(B).float()

        # ---------------- Resize based on generator ----------------
        netG = self.opt.netG
        A = A.unsqueeze(0)  # Add batch dimension for interpolation
        if netG == 'unet_128':
            A = F.interpolate(A, size=(128, 128), mode='bilinear', align_corners=False)
        elif netG == 'unet_256':
            A = F.interpolate(A, size=(256, 256), mode='bilinear', align_corners=False)
        elif netG in ('unet_1024', 'unet_1024_mod'):
            A = F.interpolate(A, size=(1024, 1024), mode='bilinear', align_corners=False)
        elif netG == 'unet_2048':

            # A is (B, C, H, W) -- or sometimes missing batch dim
            if A.dim() == 3:
                A = A.unsqueeze(0)  # ensure (1, C, H, W)

            _, _, h, w = A.shape

            # -----------------------------------------
            # IF IMAGE IS SMALLER THAN 2048 → UPSAMPLE
            # -----------------------------------------
            if h < 2048 or w < 2048:
                #print("upsample")
                A = F.interpolate(A, size=(2048, 2048), mode='bilinear', align_corners=False)

            # --------------------------------------------------
            # OTHERWISE (or after upsample) → NORMAL CENTER CROP
            # --------------------------------------------------
            A = center_crop_to_square(A, size=2048)

            # Just in case any later code expects (B,C,H,W)
            if A.dim() == 3:
                A = A.unsqueeze(0)


        elif netG == 'unet_2048_improved':
            A = center_crop_to_square(A, size=2048)
            if A.dim() == 3:
                A = A.unsqueeze(0)  # restore batch dimension
        elif netG == 'unet_asymmetric':
            A = pad_to_multiple(A.squeeze(0).numpy(), multiple=512)
        else:
            raise NotImplementedError(f"Unknown generator type: {netG}")
        A = A.squeeze(0)

        # print(f"Final A shape: {A.shape}, Final B shape: {B.shape}")
        return {'A': A, 'B': B, 'A_paths': A_path, 'B_paths': B_path}

    def __len__(self):
        return max(self.A_size, self.B_size)
