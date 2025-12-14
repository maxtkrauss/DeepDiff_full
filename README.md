# Probabalistic_UNET_full

Short, practical guide for the new model which includes aligning Thorlabs polarimetric images with Cubert hyperspectral images, preparing datasets, training and testing models, visualizing results, and making spectro-polarimetric video.

## Overview
This project trains models that reconstruct hyperspectral data from polarimetric inputs. Typical steps:

- Align Thorlabs and Cubert images and save registered Thorlabs at model input size.
- Upload aligned dataset to CHPC, split into train/validation, and augment training only.
- Run training and testing with `nll_train_test.py`.
- Inspect metrics and visualize results with `HSI_viewer.py`.
- For video, convert raw TIFFs to frames, align frames to the training geometry, run tests with `--video_mode True`, and use `video_processing_v2.py` to make videos.

## Alignment
Two methods are available. Both produce Thorlabs data aligned to Cubert geometry.

Automatic: `image_processing/apply_alignment_AUTO.py`
- Estimates an affine transform (SIFT + FLANN, or ORB fallback) on 410×410 panchromatic images and scales it to warp full-resolution Thorlabs stacks (produces `M410`).
- Good for consistent scenes but can fail if there are few matchable features.

Manual: `image_processing/apply_alignment_MANUAL.py`
- Interactive: click 4–6 matched points on a sample pair, compute a homography, and apply it to images.
- More reliable when scene geometry is stable across image pairs.

Always verify alignment visually or with a quick numeric check on a few samples (alignment_inspection.py)

## Data preparation

First, using `train_test_split.py`, split dataset into training and validation folders.

Then, augment the training folder using `img_augmentation.py`. 

In the scratch dir, format folders correctly to work as expected by `nll_train_test.py`:

```
<dataroot>/training
  cubert/
  thorlabs/
<dataroot>/validation
  cubert/
  thorlabs/
```

## Training and testing
Main orchestrator: `nll_train_test.py`
- Use `--dataset <name>` or edit `DATASETS` in the script.
- Control polarizations with `POL_ANGLES`.
- `TRAIN_OPTS` and `TEST_OPTS` contain default flags tuned for the task.

Example:

```ON CHPC
python nll_train_test.py --dataset office_scene_full
```

Outputs:
- Test images: `results/<model_name>/validation_latest/images`
- Metrics CSVs: `METRICS_DIR/metrics_prob_<model_name>.csv`

To run only testing (e.g., with pretrained weights): run `test.py --eval` or comment out training in `nll_train_test.py`. Add `--video_mode True` to test options when processing only frame sequences.

## Visualization
`HSI_viewer.py` shows Ground Truth, Reconstruction (μ), Error, and σ, and plots spectra for clicked pixels. Set `IMAGE_DIR` to a results folder and run:

```powershell
python HSI_viewer.py
```

`plot_wavelengths.py` works as a new visualization tool and will automatically make figures for you to visualize GT and Recon frames. 

## Video workflow (I have not used this with the new model yet, so best of luck...)
1. Convert raw TIFFs to per-frame TIFFs via `video_processing/frame_proccessor.py`.
2. Apply the same transform used for training to the frames (not automated in repo yet, time to become a computer scientist William (or gloryified vibe coder)).
3. Upload aligned frames and run testing using traned model with `--video_mode True` set inside test_opts.
4. Use `video_processing_v2.py` to stitch selected bands into a video. If codecs fail, install `ffmpeg`.

Useful AI prompts for video/frame tasks:
- "Given an affine or homography matrix in numpy, how do I warp all TIFF images in a folder with OpenCV and save outputs?"
- "How can I batch-verify that a warp keeps content in-frame and maintains alignment across a sequence?"

## Environment
Use `env/hsp_env.yml` or install minimal dependencies: `python`, `numpy`, `opencv-python`, `tifffile`, `matplotlib`, `scikit-image`, `pandas`.

```powershell
conda env create -f env/hsp_env.yml
conda activate <env-name>
```

## Quick troubleshooting
- If auto-alignment fails, try the manual method.
- Verify alignment visually or with a numeric check on a few images (ask chagpt or use the alignment_inspection.py script).
- If `video_processing_v2.py` fails to open a codec, install `ffmpeg` or change codecs.

