import os

import yaml
import pandas as pd

def open_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    return config

def cxr_image_path(config, dicom_id):
    """Return the 1024x1024 PNG path for a case image.

    MIMIC-CXR images live in `path.mimic_cxr_path`. Pneumothorax cases come
    from SIIM-ACR, whose PNGs live in `<path.siim_pneumothorax_path>/png_images`.
    The MIMIC path is tried first; the SIIM path is used when it is configured
    and the MIMIC file does not exist.
    """
    paths = config['path']
    mimic_path = os.path.join(paths['mimic_cxr_path'], f"{dicom_id}.png")
    siim_root = paths.get('siim_pneumothorax_path')
    if os.path.exists(mimic_path) or not siim_root:
        return mimic_path
    return os.path.join(siim_root, 'png_images', f"{dicom_id}.png")

def open_mimic_meta(config):
    mimic_meta_path = config['path']['mimic_meta_path']
    mimic_split_meta_path = config['path']['mimic_split_meta_path']
    mimic_report_parsed_path = config['path']['mimic_report_parsed_path']
    mimic_meta = pd.read_csv(mimic_meta_path)
    mimic_meta = mimic_meta[(mimic_meta['ViewPosition'] == 'PA') | (mimic_meta['ViewPosition'] == 'AP')]

    mimic_report_parsed = pd.read_csv(mimic_report_parsed_path)    
    # Need Quality Filtering
    mimic_split_meta = pd.read_csv(mimic_split_meta_path)
    return mimic_meta, mimic_split_meta, mimic_report_parsed