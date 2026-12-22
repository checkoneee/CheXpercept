"""Add SIIM-ACR pneumothorax cases to the Stage 00 outputs.

Optional pneumothorax cases. Unlike the MIMIC-ILS lesions, their optimal
masks are the SIIM-ACR ground-truth masks, so no ROSALIA prediction or
physician mask review is needed. This script samples cases and
writes them in the same layout Stage 01 and Stage 02 already read, so the rest
of the pipeline runs unchanged together with the MIMIC lesions:

  outputs/rosalia_pred/pneumothorax/<pair_id>/pred_mask.png   (symlink to SIIM mask)
  outputs/rosalia_pred/labeling_sheet.csv                     (rows appended, optimal?=y)
  outputs/negative/labeling_sheet.csv                         (rows appended, optimal?=y)

Images are not copied: set `path.siim_pneumothorax_path` in the config and
`utils.config.cxr_image_path` resolves `<siim>/png_images/<dicom_id>.png`.

Expected SIIM layout (PNG release of SIIM-ACR Pneumothorax Segmentation):
  <siim>/png_images/<name>.png, <siim>/png_masks/<name>.png,
  <siim>/stage_1_train_images.csv, <siim>/stage_1_test_images.csv
  (columns: new_filename, ImageId, has_pneumo)

Run after the MIMIC sheets are final (02_prepare_positive_annotation.py and
03_prepare_negative_annotation.py rewrite the sheets). Re-running replaces the
previous pneumothorax rows instead of duplicating them.
"""
import os
import sys
import csv
import argparse

import numpy as np
import pandas as pd
from PIL import Image

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from utils.config import open_config  # noqa: E402

LESION = 'pneumothorax'
POSITIVE_FIELDS = ['key_id', 'dicom_id', 'target', 'pair_id', 'mapped_location',
                   'segmentation_source', 'plot_path', 'optimal?']
NEGATIVE_FIELDS = ['lesion', 'key_id', 'dicom_id', 'optimal?']
N_SIZE_BINS = 5


def load_siim_index(siim_root):
    frames = [pd.read_csv(os.path.join(siim_root, name))
              for name in ('stage_1_train_images.csv', 'stage_1_test_images.csv')]
    return pd.concat(frames, ignore_index=True)


def mask_area_ratio(mask_path):
    mask = np.array(Image.open(mask_path))
    if mask.ndim == 3:
        mask = mask.max(axis=-1)
    return float((mask > 0).sum()) / mask.size


def sample_positives(index, siim_root, n_positive, min_mask_pct, seed):
    """Sample positives evenly across mask-size quintiles."""
    pos = index[index['has_pneumo'] == 1].reset_index(drop=True)
    pos['mask_ratio'] = [mask_area_ratio(os.path.join(siim_root, 'png_masks', f))
                         for f in pos['new_filename']]
    eligible = pos[pos['mask_ratio'] * 100 >= min_mask_pct].reset_index(drop=True)

    edges = np.percentile(eligible['mask_ratio'], np.linspace(0, 100, N_SIZE_BINS + 1))
    per_bin, remainder = divmod(n_positive, N_SIZE_BINS)
    picked = []
    for i in range(N_SIZE_BINS):
        lo, hi = edges[i], edges[i + 1] + (1e-9 if i == N_SIZE_BINS - 1 else 0)
        bin_df = eligible[(eligible['mask_ratio'] >= lo) & (eligible['mask_ratio'] <= hi)]
        take = per_bin + (1 if i < remainder else 0)
        picked.append(bin_df.sample(min(take, len(bin_df)), random_state=seed + i))
    return pd.concat(picked, ignore_index=True)['new_filename'].tolist()


def sample_negatives(index, n_negative, seed):
    neg = index[index['has_pneumo'] == 0]
    return neg.sample(n_negative, random_state=seed)['new_filename'].tolist()


def link_mask(siim_root, filename, rosalia_pred_dir, pair_id):
    case_dir = os.path.join(rosalia_pred_dir, LESION, pair_id)
    os.makedirs(case_dir, exist_ok=True)
    dst = os.path.join(case_dir, 'pred_mask.png')
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(os.path.join(siim_root, 'png_masks', filename)), dst)


def positive_rows(filenames, siim_root, rosalia_pred_dir):
    rows = []
    for filename in filenames:
        dicom_id = os.path.splitext(filename)[0]
        pair_id = f"{dicom_id}_positive_0"
        link_mask(siim_root, filename, rosalia_pred_dir, pair_id)
        rows.append({
            'key_id': f"{LESION}_{pair_id}", 'dicom_id': dicom_id, 'target': LESION,
            'pair_id': pair_id, 'mapped_location': 'lung',
            'segmentation_source': 'global', 'plot_path': '', 'optimal?': 'y',
        })
    return rows


def negative_rows(filenames):
    rows = []
    for i, filename in enumerate(filenames):
        dicom_id = os.path.splitext(filename)[0]
        rows.append({'lesion': LESION, 'key_id': f"{LESION}_{dicom_id}_negative_{i}",
                     'dicom_id': dicom_id, 'optimal?': 'y'})
    return rows


def replace_lesion_rows(sheet_path, fieldnames, lesion_col, new_rows):
    """Drop existing rows of LESION from the sheet, then append new_rows."""
    kept = []
    if os.path.exists(sheet_path):
        with open(sheet_path, newline='', encoding='utf-8') as f:
            kept = [r for r in csv.DictReader(f) if r.get(lesion_col) != LESION]
    os.makedirs(os.path.dirname(sheet_path), exist_ok=True)
    with open(sheet_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(kept + new_rows)
    print(f"{sheet_path}: {len(kept)} existing rows kept, {len(new_rows)} {LESION} rows added")


def main(args):
    config = open_config(args.config)
    siim_root = config['path'].get('siim_pneumothorax_path')
    if not siim_root:
        raise ValueError("Set path.siim_pneumothorax_path in the config.")

    index = load_siim_index(siim_root)
    pos_files = sample_positives(index, siim_root, args.n_positive, args.min_mask_pct, args.seed)
    neg_files = sample_negatives(index, args.n_negative, args.seed)
    print(f"Sampled {len(pos_files)} positives and {len(neg_files)} negatives from {siim_root}")

    replace_lesion_rows(args.positive_sheet, POSITIVE_FIELDS, 'target',
                        positive_rows(pos_files, siim_root, args.rosalia_pred_dir))
    replace_lesion_rows(args.negative_sheet, NEGATIVE_FIELDS, 'lesion',
                        negative_rows(neg_files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Add SIIM-ACR pneumothorax cases to the Stage 00 outputs.")
    parser.add_argument('--config', type=str, default='cfg/config.yaml')
    parser.add_argument('--n-positive', type=int, default=230,
                        help="Positives sampled across mask-size quintiles (RR + RF after Stage 01/02).")
    parser.add_argument('--n-negative', type=int, default=100,
                        help="Lesion-free cases (LF path).")
    parser.add_argument('--min-mask-pct', type=float, default=0.10,
                        help="Skip positives whose mask covers less than this percent of the image.")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--rosalia-pred-dir', type=str,
                        default=os.path.join(current_dir, 'outputs', 'rosalia_pred'))
    parser.add_argument('--positive-sheet', type=str,
                        default=os.path.join(current_dir, 'outputs', 'rosalia_pred', 'labeling_sheet.csv'))
    parser.add_argument('--negative-sheet', type=str,
                        default=os.path.join(current_dir, 'outputs', 'negative', 'labeling_sheet.csv'))
    main(parser.parse_args())
