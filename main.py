"""
Main program for exectuing bounding-box corruption detections

structure:
- loading and testing config.yaml
- loading dataloader and featureloader
- check if data does already exist
- main loop of
 - loading bounding boxes and snipping them from the images
  - positional noise is added here
 - transform bounding boxes into a feature space
 - gathering all feature space positions
- list all gathered bounding boxes
- transform label to numbers and add label noise
- calculate scores
- detect corruptions
"""

import yaml

from utils.utils import labeltonumber, check_settings, setting_values
from utils._logging import start_logging, log_without_format, exception_handler, log_settings
from utils.noise import label_noise_main

from programs.dataloader import load_dataloader
from programs.feature_extractor import load_featureextractor

from programs.extract_data import extract_data_main, check_existance_extracted
from programs.extract_features import extract_feature_main, check_existance_feature
from programs.concat_data import extent_data, check_existance_concated, concat_data
from programs.calc_score import calc_score_main, check_existance_scores
from programs.apply_scores import apply_scores_main

# Load config-file
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)
save_settings, setting, path_setting = config["save_settings"], config["setting"], config["path_setting"]

# check settings and fill variables
save_settings, setting, path_setting = check_settings(save_settings, setting, path_setting)

# start logging
start_logging("main")
log_settings(setting)

# ----------------

# load dataloader and featureloader
dataloader = load_dataloader(setting['dataset_name'])
featureextractor = load_featureextractor(setting)

# check if data has already been calculated and saved
extract_data_exists = check_existance_extracted(path_setting)           # check if pos noise was applied in the last runs
extract_feature_exists = check_existance_feature(path_setting)          # check if pos noise was applied in the last runs
concatdata_exists = check_existance_concated(path_setting)              # check if pos noise was applied in the last runs
scores_exists = check_existance_scores(path_setting)                    # check if pos noise was applied in the last runs
setting_values(save_settings, setting, path_setting, dataloader)

# ----------------


# main loop - loading all data points, tranforming them into a featurespace and concatonating them into a single tensor
datapoint_list=[]
path_list = []
pos_noise_list = []
overlap_label = []
if not(concatdata_exists and setting['loadifpossible']):
    start_logging('extracted data - transform feature - concat data')
    for imagecounter in range(len(dataloader)):
        bbox_list, save_path_list, pos_noise_list, overlap_label = extract_data_main(save_settings, setting, path_setting, dataloader, featureextractor, imagecounter, extract_data_exists, pos_noise_list, overlap_label)
        feature_list = extract_feature_main(save_settings, setting, path_setting,featureextractor,bbox_list,extract_feature_exists, save_path_list)
        datapoint_list, path_list = extent_data(datapoint_list, feature_list,path_list, save_path_list)

# concatonate or load the data
feature_tensor, path_list = concat_data(save_settings, setting, path_setting, datapoint_list, path_list, concatdata_exists)

# transform each label into a number
label_tensor, index_to_label, overlap_label = labeltonumber(path_list, path_setting, overlap_label)

# artificail label noise can be added here - the real labels are saved at 'path_true_label'+'label_tensor.pt
label_tensor = label_noise_main(save_settings, setting, path_list, label_tensor, path_setting, pos_noise_list)

# calculate scores
scores = calc_score_main(save_settings, setting, path_setting, feature_tensor, label_tensor, scores_exists, overlap_label)

# apply scores to highlight data points
apply_scores_main(save_settings, setting, path_setting, scores, feature_tensor, label_tensor, path_list, index_to_label)
start_logging("calculation done")
print("calculation finished")