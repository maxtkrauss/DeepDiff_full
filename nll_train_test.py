import os
import subprocess
import shutil
import pandas as pd
import argparse
import sys

DATASETS = [
    {
        'name': 'office_scene_full',
        'dataroot': '/scratch/general/nfs1/u1528328/img_dir/office_imaging/aligned_dataset',
        'checkpoints_dir': '/scratch/general/nfs1/u1528328/model_dir/nll_models/checkpoints_office_scenes_12-8',
    },
    # {
    #     'name': 'resolution_charts_full',
    #     'dataroot': '/scratch/general/nfs1/u1528328/img_dir/mkrauss/res_charts_registered',
    #     'checkpoints_dir': '/scratch/general/nfs1/u1528328/model_dir/nll_models/checkpoints_rescharts_full_12-2_long',
    # },
    # {
    #     'name': 'outdoor_11-21_full',
    #     'dataroot': '/scratch/general/nfs1/u1528328/img_dir/outdoor_11-21_aligned',
    #     'checkpoints_dir': '/scratch/general/nfs1/u1528328/model_dir/nll_models/checkpoints_outdoors_12-2_full_long',
    # },
    # {
    #     'name': 'EGI_augmented',
    #     'dataroot': '/scratch/general/nfs1/u1528328/img_dir/EGI',
    #     'checkpoints_dir': '/scratch/general/nfs1/u1528328/model_dir/nll_models/checkpoints_EGI_augmented_prob_12-2',
    # },
    # {
    #     'name': 'banknotes_augmented',
    #     'dataroot': '/scratch/general/nfs1/u1528328/img_dir/mkrauss/original_banknotes/registered',
    #     'checkpoints_dir': '/scratch/general/nfs1/u1528328/model_dir/nll_models/checkpoints_banknotes_registered_prob_11-21',
    # },
    # {
    #     'name': 'william_summer_augmented',
    #     'dataroot': '/scratch/general/nfs1/u1528328/img_dir/mkrauss/William_Summer/augmented',
    #     'checkpoints_dir': '/scratch/general/nfs1/u1528328/model_dir/nll_models/checkpoints_william_summer_augmented_prob',
    # },
    # {
    #     'name': 'produce_augmented',
    #     'dataroot': '/scratch/general/nfs1/u1528328/img_dir/mkrauss/produce/augmented',
    #     'checkpoints_dir': '/scratch/general/nfs1/u1528328/model_dir/Diff_nll_modelsmodels/checkpoints_produce_augmented_prob',
    # },
    # {
    #     'name': 'invertebrates_augmented',
    #     'dataroot': '/scratch/general/nfs1/u1528328/img_dir/mkrauss/invertebrates/augmented',
    #     'checkpoints_dir': '/scratch/general/nfs1/u1528328/model_dir/nll_models/checkpoints_invertebrates_augmented_prob',
    # },
    # {
    #     'name': 'rescharts_augmented',
    #     'dataroot': '/scratch/general/nfs1/u1528328/img_dir/mkrauss/rescharts/augmented',
    #     'checkpoints_dir': '/scratch/general/nfs1/u1528328/model_dir/nll_models/checkpoints_rescharts_augmented_prob',
    # },
    # {
    #     'name': 'cumulative_augmented',
    #     'dataroot': '/scratch/general/nfs1/u1528328/img_dir/cumulative_split',
    #     'checkpoints_dir': '/scratch/general/nfs1/u1528328/model_dir/nll_models/checkpoints_cumulative_augmented_prob',
    # },
]

POL_ANGLES = [0, 45, 90, 135]
TRAIN_SCRIPT = 'train.py'
TEST_SCRIPT = 'test.py'
EVAL_SCRIPT = 'HSI_comparison_probabalistic.py'
PER_IMAGE_SCRIPT = 'HSI_comparison_probabalistic_per_image.py'
RESULTS_DIR = 'results'  # Directory where test images are saved
METRICS_DIR = '/uufs/chpc.utah.edu/common/home/u1528328/Probabalistic_UNET/metrics_prob_nll' 

# Fixed options for training and testing, matching banknotes_training.sh
TRAIN_OPTS = [
    '--model', 'pix2pix',
    '--input_nc', '1',
    '--output_nc', '212',
    '--n_epochs', '10',
    '--n_epochs_decay', '10',
    '--save_epoch_freq', '5',
    '--netG', 'unet_2048',
    '--netG_reps', '2',
    '--netD_mult', '0',
    '--norm_bitwise',
    '--use_nll',
    '--lambda_l1', '0',
    '--norm', 'instance',
    '--no_dropout',
    '--no_save_images',
    '--lambda_l1', '0.5',
]
TEST_OPTS = [
    '--model', 'pix2pix',
    '--input_nc', '1',
    '--output_nc', '212',
    '--netG', 'unet_2048',
    '--netG_reps', '2',
    '--netD_mult', '0',
    '--norm_bitwise',
    '--use_nll',
    '--lambda_l1', '0',
    '--norm','instance',    # InstanceNorm
    '--no_dropout',
    '--eval',               # standard eval; with IN, outputs match train/eval
    '--lambda_l1', '0.5',
    #'--video_mode', 'True',
]

def run_cmd(cmd, label=None):
    """Run a command and stream its stdout/stderr in real time.
    - Forces unbuffered Python (-u) using the current interpreter (sys.executable).
    - Prefixes each printed line with [label] when provided.
    """
    # Normalize command to use the current Python interpreter unbuffered when it calls 'python'
    cmd = list(cmd)
    if len(cmd) > 0 and os.path.basename(cmd[0]).startswith('python'):
        cmd = [sys.executable, '-u'] + cmd[1:]
    elif len(cmd) > 0 and cmd[0] in ('python', 'python3'):
        cmd = [sys.executable, '-u'] + cmd[1:]

    prefix = f"[{label}] " if label else ""
    print(f"{prefix}Running: {' '.join(str(x) for x in cmd)}")

    env = os.environ.copy()
    env['PYTHONUNBUFFERED'] = '1'
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)

    try:
        for line in iter(process.stdout.readline, ''):
            if not line:
                break
            print(f"{prefix}{line.rstrip()}")
    finally:
        if process.stdout:
            process.stdout.close()
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"{prefix}Command failed (exit {return_code}): {' '.join(cmd)}")

def main():
    os.makedirs(METRICS_DIR, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default=None, help='Dataset name to process (from DATASETS)')
    args = parser.parse_args()

    selected_datasets = DATASETS
    if args.dataset:
        selected_datasets = [ds for ds in DATASETS if ds['name'] == args.dataset]
        if not selected_datasets:
            raise ValueError(f"Dataset {args.dataset} not found in DATASETS.")
        
    all_metrics = []         # rows from HSI_comparison_probabalistic.py (averages)
    all_metrics_per_image = []   # rows from HSI_comparison_prob_per_image.py (one row per image)
    for ds in selected_datasets:
        dataset_name = ds['name']
        for pol in POL_ANGLES:
            # Append polarization to model name and checkpoint dir
            model_name = f"{ds['name']}_pol{pol}"
            ckpt_dir = os.path.join(ds['checkpoints_dir'], f"pol{pol}")

            # 1. Train
            train_cmd = [
                'python', TRAIN_SCRIPT,
                '--dataroot', ds['dataroot'],
                '--name', model_name,
                '--checkpoints_dir', ckpt_dir,
                '--polarization', str(pol),
            ] + TRAIN_OPTS
            run_cmd(train_cmd)

            # 2. Test
            test_cmd = [
                'python', TEST_SCRIPT,
                '--dataroot', ds['dataroot'],
                '--name', model_name,
                '--checkpoints_dir', ckpt_dir,
                '--polarization', str(pol),
            ] + TEST_OPTS
            run_cmd(test_cmd)

            # 3. Evaluate
            eval_img_dir = os.path.join(RESULTS_DIR, model_name, 'validation_latest', 'images')
            # Count number of images for --num_images
            num_images = 0
            if os.path.exists(eval_img_dir):
                num_images = len([f for f in os.listdir(eval_img_dir) if f.startswith('cb_raw_') and f.endswith('.tif')])
            # Write metrics CSV outside of results folder to avoid deletion
            metrics_csv = os.path.join(METRICS_DIR, f'metrics_prob_{model_name}.csv')
            print(f"Writing metrics to: {metrics_csv}")
            eval_cmd = [
                'python', EVAL_SCRIPT,
                '--results_dir', eval_img_dir,
                '--num_images', str(num_images if num_images > 0 else 50),
                '--metrics_csv', metrics_csv
            ]
            run_cmd(eval_cmd)

            # # --- 3b. Per-image evaluation (new) ---
            # per_image_csv = os.path.join(METRICS_DIR, f'per_image_prob_{model_name}.csv')
            # per_image_cmd = [
            #     'python', PER_IMAGE_SCRIPT,
            #     '--results_dir', eval_img_dir,
            #     '--num_images', str(num_images if num_images > 0 else 50),
            #     '--per_image_csv', per_image_csv,
            # ]
            # run_cmd(per_image_cmd)

            # # Read per-image CSV and tag
            # if os.path.exists(per_image_csv):
            #     df_pi = pd.read_csv(per_image_csv)
            #     df_pi['dataset'] = ds['name']
            #     df_pi['polarization'] = pol
            #     all_metrics_per_image.append(df_pi)
            # else:
            #     print(f"Warning: Per-image metrics file not found for {model_name} pol {pol}")

            # # 4. Read metrics and append to master CSV
            # if os.path.exists(metrics_csv):
            #     df = pd.read_csv(metrics_csv)
            #     df['dataset'] = ds['name']
            #     df['polarization'] = pol
            #     all_metrics.append(df)
            # else:
            #     print(f"Warning: Metrics file not found for {model_name} pol {pol}")

            # # 5. Delete test images to save space
            # test_img_dir = os.path.join(RESULTS_DIR, model_name)
            # if os.path.exists(test_img_dir):
            #     shutil.rmtree(test_img_dir)
            #     print(f"Deleted test images in {test_img_dir}")
                
    # Save all metrics to unique master CSVs per dataset
    if all_metrics:
        master_csv = f"master_metrics_{dataset_name}.csv"
        master_df = pd.concat(all_metrics, ignore_index=True)
        master_df.to_csv(master_csv, index=False)
        print(f"Master metrics written to {master_csv}")
    else:
        print("No metrics collected.")

    if all_metrics_per_image:
        master_csv_pi = f"master_metrics_per_image_{dataset_name}.csv"
        master_df_pi = pd.concat(all_metrics_per_image, ignore_index=True)
        master_df_pi.to_csv(master_csv_pi, index=False)
        print(f"Master PER-IMAGE metrics written to {master_csv_pi}")
    else:
        print("No PER-IMAGE metrics collected.")


if __name__ == "__main__":
    main()