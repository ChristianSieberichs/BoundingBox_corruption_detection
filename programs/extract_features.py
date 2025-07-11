import os
import torch

def extract_feature_main(save_settings, setting, path_setting,featureextractor,bbox_list,extract_feature_exists, save_path_list):
    #list of extracted features for bounding boxes
    feature_list = []

    if extract_feature_exists and setting['loadifpossible']:
        #iterate over pre-saved-features and load them
        for bbox_counter in range(len(bbox_list)):
            output_path = save_path_list[bbox_counter].replace(setting['dataset_name'],setting['dataset_name']+"_"+setting['feature_extractor']).replace('boundingboxes','extractedfeature')
            feature_list.append(torch.load(output_path,weights_only=False))
    else:
        for bbox_counter in range(len(bbox_list)):
            # extract features of bounding box using the feature extractor
            feature = featureextractor.process_image(bbox_list[bbox_counter])
            feature_list.append(feature)

            if save_settings['save_extractedfeature']:
                # change the save path given by the bounding-box-save-path
                output_path = save_path_list[bbox_counter].replace(setting['dataset_name'],setting['dataset_name']+"_"+setting['feature_extractor']).replace('boundingboxes','extractedfeature')
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                torch.save(feature, output_path)
    return feature_list


def check_existance_feature(path_setting):
    return os.path.isdir(path_setting['path_save_extractedfeature'])
