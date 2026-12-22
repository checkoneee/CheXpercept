"""Keep a mask-size-balanced subset of the deformed pneumothorax cases.

Run after Stage 01 (01_deform_mask.py) and before Stage 02. Among the
pneumothorax positives whose deformation succeeded, it keeps --n-selected
cases spread across mask-size deciles (200 -> 100 RF + 100 RR with the default
no_deformation ratio of 0.5). Kept rows stay `optimal?=y` in the Stage 00
positive sheet; the others are blanked so Stage 02 skips them. Rows of the
other lesions are not touched.
"""
import os
import csv
import json
import argparse

import numpy as np
from PIL import Image

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../..'))

LESION = 'pneumothorax'
N_SIZE_BINS = 10


def mask_area(mask_path):
    mask = np.array(Image.open(mask_path))
    if mask.ndim == 3:
        mask = mask.max(axis=-1)
    return int((mask > 0).sum())


def successful_cases(deformation_results_path, rosalia_pred_dir):
    """Return (key_id, mask_area) for deformed pneumothorax positives."""
    with open(deformation_results_path) as f:
        results = json.load(f)
    cases = []
    for key_id, result in results.items():
        if not key_id.startswith(f"{LESION}_") or not result.get('qa_deformation_success'):
            continue
        pair_id = key_id[len(LESION) + 1:]
        mask_path = os.path.join(rosalia_pred_dir, LESION, pair_id, 'pred_mask.png')
        if os.path.exists(mask_path):
            cases.append((key_id, mask_area(mask_path)))
    return cases


def select_by_mask_size(cases, n_selected, seed):
    """Sample evenly across mask-area deciles, backfilling from the smallest."""
    if len(cases) <= n_selected:
        return {key_id for key_id, _ in cases}
    cases = sorted(cases, key=lambda c: c[1])
    areas = np.array([area for _, area in cases])
    edges = np.quantile(areas, np.linspace(0, 1, N_SIZE_BINS + 1))
    rng = np.random.default_rng(seed)
    per_bin, remainder = divmod(n_selected, N_SIZE_BINS)
    chosen = set()
    for i in range(N_SIZE_BINS):
        lo, hi = edges[i], edges[i + 1] + (1e-9 if i == N_SIZE_BINS - 1 else 0)
        bin_ids = [k for k, a in cases if lo <= a <= hi and k not in chosen]
        take = per_bin + (1 if i < remainder else 0)
        chosen.update(rng.choice(bin_ids, min(take, len(bin_ids)), replace=False))
    for key_id, _ in cases:
        if len(chosen) >= n_selected:
            break
        chosen.add(key_id)
    return chosen


def update_sheet(sheet_path, chosen):
    with open(sheet_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)
    for row in rows:
        if row.get('target') == LESION:
            row['optimal?'] = 'y' if row['key_id'] in chosen else ''
    with open(sheet_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    n_kept = sum(1 for r in rows if r.get('target') == LESION and r['optimal?'])
    print(f"{sheet_path}: {n_kept} {LESION} positives kept for Stage 02")


def main(args):
    cases = successful_cases(args.deformation_results_json, args.rosalia_pred_dir)
    print(f"Deformed {LESION} positives: {len(cases)}")
    chosen = select_by_mask_size(cases, args.n_selected, args.seed)
    update_sheet(args.positive_sheet, chosen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Select a mask-size-balanced subset of pneumothorax cases for Stage 02.")
    parser.add_argument('--n-selected', type=int, default=200)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--deformation-results-json', type=str,
                        default=os.path.join(project_root, 'src', '01_mask_deformation', 'outputs',
                                             'deformation_results', 'deformation_results.json'))
    parser.add_argument('--rosalia-pred-dir', type=str,
                        default=os.path.join(current_dir, 'outputs', 'rosalia_pred'))
    parser.add_argument('--positive-sheet', type=str,
                        default=os.path.join(current_dir, 'outputs', 'rosalia_pred', 'labeling_sheet.csv'))
    main(parser.parse_args())
