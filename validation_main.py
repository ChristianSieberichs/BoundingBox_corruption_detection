"""
Evaluation of potential mislabel
- load config-file
- test if neccessary data (label, potential corruptions) exist
- start manual or automatic validataion (automatic only when artificial noise was applied)
"""

import yaml

from utils.utils import labeltonumber, check_settings, check_existence

from programs.dataloader import load_dataloader
from programs.validate_scores import validate_applied_noise, manuel_validation

# Load config-file
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)
save_settings, setting, path_setting = config["save_settings"], config["setting"], config["path_setting"]

# check settings and fill variables
save_settings, setting, path_setting = check_settings(save_settings, setting, path_setting)

# test if the necessary pathes (label, highlighted data) exist
# additional tests can be added if the data is needed at a later point in time
check_existence(save_settings, setting, path_setting)

# load dataloader
dataloader = load_dataloader(setting['dataset_name'])

if setting['add_label_noise'] or setting['add_pos_noise']:
    validate_applied_noise(save_settings, setting, path_setting, dataloader)
else:
    manuel_validation(save_settings, setting, path_setting, dataloader)
