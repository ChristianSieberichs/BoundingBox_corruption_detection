import os
import torch

from utils._logging import start_logging, log_without_format, exception_handler

def extent_data(datapoint_list, feature_list ,path_list ,save_path_list):
    for feature in feature_list:
        datapoint_list.append(torch.tensor(feature))
    path_list.extend(save_path_list)
    return datapoint_list, path_list

def concat_data(save_settings, setting, path_setting, datapoint_list, path_list, concatdata_exists):
    if concatdata_exists and setting['loadifpossible']:
        start_logging('load concatonated data')
        # load data if it already exists
        feature_tensor = torch.load(path_setting['path_save_concatonatedfeature']+'feature_tensor.pt',weights_only=False)
        with open(path_setting['path_label']+'path_list.txt', 'r') as file:
            path_list = [line.strip() for line in file]
    else:
        start_logging('concatonate data')
        feature_tensor = torch.stack(datapoint_list)

        #save the data and its labels/pathes
        if save_settings['save_concatonatedfeature']:
            #create colder
            os.makedirs(os.path.dirname(path_setting['path_save_concatonatedfeature']), exist_ok=True)
            os.makedirs(os.path.dirname(path_setting['path_label']), exist_ok=True)

            torch.save(feature_tensor, path_setting['path_save_concatonatedfeature']+'feature_tensor.pt')
            with open(path_setting['path_label']+'path_list.txt', 'w') as f:
                for line in path_list:
                    f.write(f"{line}\n")

    return feature_tensor, path_list

            

def check_existance_concated(path_setting):
    return (os.path.isfile(path_setting['path_save_concatonatedfeature']+'feature_tensor.pt') and 
            os.path.isfile(path_setting['path_label']+'path_list.txt'))


