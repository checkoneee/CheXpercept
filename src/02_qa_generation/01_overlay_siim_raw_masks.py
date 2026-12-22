"""Show the raw SIIM-ACR mask as the correct mask for pneumothorax cases.

Run after 00_generate_qa.py. For pneumothorax, the SIIM ground-truth mask is
the reference, so the images that show the correct mask are redrawn from the
raw SIIM mask instead of the Stage 01 processed optimal mask:

  RF (no_deformation): contour_qa/contour_eval_qa/xray_with_mask.png
  RR:                  contour_qa/contour_revision_qa/option_*_mask_answer.png

The overlay style (cyan, alpha 0.5 on the detection X-ray) matches
chexpercept_export.py. Other lesions and lesion-free cases are not touched.
"""
import os
import sys
import glob
import json
import argparse
from collections import Counter

import numpy as np
from PIL import Image

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, '../..'))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from chexpercept_export import overlay_mask_on_image  # noqa: E402

LESION = 'pneumothorax'


def load_gray(path):
    return np.array(Image.open(path).convert('L'), dtype=np.float32) / 255.0


def load_mask(path, size):
    mask = Image.open(path).convert('L')
    if mask.size != size:
        mask = mask.resize(size, resample=Image.NEAREST)
    return np.array(mask) > 0


def answer_mask_targets(case_dir, qa):
    """Bundle images that display the correct mask for this case."""
    if qa.get('contour_qa', {}).get('no_deformation', False):
        return [os.path.join(case_dir, 'contour_qa', 'contour_eval_qa', 'xray_with_mask.png')]
    pattern = os.path.join(case_dir, 'contour_qa', 'contour_revision_qa', 'option_*_mask_answer.png')
    return sorted(glob.glob(pattern))


def redraw_case(key_id, qa, bundle_dir, rosalia_pred_dir):
    pair_id = key_id[len(LESION) + 1:]
    raw_mask_path = os.path.join(rosalia_pred_dir, LESION, pair_id, 'pred_mask.png')
    case_dir = os.path.join(bundle_dir, key_id)
    xray_path = os.path.join(case_dir, 'detection_qa', 'xray.png')
    if not (os.path.exists(raw_mask_path) and os.path.exists(xray_path)):
        return 'missing input'

    targets = [t for t in answer_mask_targets(case_dir, qa) if os.path.isdir(os.path.dirname(t))]
    if not targets:
        return 'no target image'

    xray = load_gray(xray_path)
    mask = load_mask(raw_mask_path, size=(xray.shape[1], xray.shape[0]))
    overlay = overlay_mask_on_image(xray, mask, alpha=0.5, color='cyan')
    for target in targets:
        Image.fromarray((overlay * 255).astype(np.uint8)).save(target)
    return 'RF' if qa.get('contour_qa', {}).get('no_deformation', False) else 'RR'


def main(args):
    with open(args.qa_json) as f:
        qa_results = json.load(f)
    stats = Counter()
    for key_id, qa in qa_results.items():
        if key_id.startswith(f"{LESION}_") and '_positive_' in key_id:
            stats[redraw_case(key_id, qa, args.bundle_dir, args.rosalia_pred_dir)] += 1
    print(f"Redrew {LESION} correct-mask images: {dict(stats)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Redraw pneumothorax correct-mask images from raw SIIM masks.")
    parser.add_argument('--qa-json', type=str,
                        default=os.path.join(current_dir, 'outputs', 'qa_results', 'qa_results.json'))
    parser.add_argument('--bundle-dir', type=str,
                        default=os.path.join(current_dir, 'outputs', 'chexpercept'))
    parser.add_argument('--rosalia-pred-dir', type=str,
                        default=os.path.join(project_root, 'src', '00_source_data_curation', 'outputs', 'rosalia_pred'))
    main(parser.parse_args())
