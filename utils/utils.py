import os
import json
import torch
import logging
import random

os.makedirs('log', exist_ok=True)

def labeltonumber(path_list, path_setting, overlap_label):
    # Step 1: Extract label names
    label_names = [os.path.normpath(p).split(os.sep)[-2] for p in path_list]

    # Step 2: Create a mapping from each unique label name to a unique number
    unique_folders = sorted(set(label_names))  # sorted for consistency
    label_to_index = {folder: idx for idx, folder in enumerate(unique_folders)}
    index_to_label = {idx: folder for folder, idx in label_to_index.items()}

    # Step 3: Convert the list to indices
    indexed_label = [label_to_index[label] for label in label_names]

    # Step 3.1: convert the list of overlapping labels into a tensor of labels
    index_list = []
    if overlap_label!=[]:
        max_len = max(len(labels) for labels in overlap_label) 
        for labels in overlap_label:                                #iterate over all overlapping elements
            indices =[label_to_index[label] for label in labels]
            # pad with -1 if necessary
            indices += [-1] * (max_len-len(indices))
            index_list.append(indices)
        overlap_label = torch.tensor(index_list)
        torch.save(overlap_label, path_setting['path_save_boundingboxes']+'overlap_label.pt')
    else:
        overlap_label = torch.load(path_setting['path_save_boundingboxes']+'overlap_label.pt', weights_only=False)

    # Step 4: Convert the list of indices to a tensor
    label_tensor = torch.tensor(indexed_label)

    # Step 5: save the label_tensor and the index_to_label
    torch.save(label_tensor, path_setting['path_label']+'label_tensor.pt')
    with open(path_setting['path_label']+'index_to_label.json', 'w') as f:
        f.write(json.dumps(index_to_label))

    return label_tensor, index_to_label, overlap_label

def check_settings(save_settings, setting, path_setting):
    # remote nose type and noise rate if not applied to unify path-settings
    if not setting['add_label_noise']:
        setting['label_noise_type'] = ""
        setting['label_noise_rate'] = ""
    if not setting['add_pos_noise']:
        setting['pos_noise_rate'] = ""

    # set device to cpu if setting['device'] is not available
    setting['device'] = setting['device'] if torch.cuda.is_available() else "cpu"

    # Resolve path placeholders using .format()
    path_setting = {k: v.format(**setting) for k, v in path_setting.items()}


    if setting['rand_seed']>0:
        torch.manual_seed(setting['rand_seed'])
        random.seed(setting['rand_seed'])

    return save_settings, setting, path_setting

def check_existence(save_settings, setting, path_setting):
    # test if the labels and the highlighted data exists
    if os.path.isfile(path_setting['path_label']+'label_tensor.pt') and\
        os.path.isfile(path_setting['path_save_highlighteddata']+"highlighted.json"):

        # test if the real label exist if noise has been added
        if setting['add_label_noise']:
            if os.path.isfile(path_setting['path_noisy_label']+'label_tensor.pt'):
                return
            else:
                print("path_setting['path_noisy_label'] could not be found while noise is active")
                logging.info("path_setting['path_noisy_label'] could not be found while noise is active")
                exit()
        else:
            return
    else:
        print("The path_label and/or the highlighted data could not be found")
        logging.info("The path_label and/or the highlighted data could not be found")
        exit()

def setting_values(save_settings, setting, path_setting, dataloader):
    setting['max_neighbors'] = min(len(dataloader), setting['max_neighbors'])

def print_validation(path_setting, summarydict):
    # transform label-numbers into human readable label
    index_to_label_path = path_setting['path_label']+"index_to_label.json"
    with open(index_to_label_path) as f:
        index_to_label = json.loads(f.read())

    
    #iterate over label
    for label in index_to_label:
        noisy_counter = 0
        real_counter = 0
        corrupted_counter = 0
        detected_corrupted_counter = 0
        not_detected_corrupted_counter = 0
        falsly_detected_counter = 0

        for data_point in summarydict:      # revisit for the combination of label and position noise
            # noisy label, if not given, true label
            if summarydict[data_point]["noisy label"] == int(label): #or (summarydict[data_point]["noisy label"]==-1 and summarydict[data_point]["true label"] == label):
                noisy_counter+=1
            # amount of data with the true label
            if summarydict[data_point]["true label"] == int(label):
                real_counter+=1
            # data point is not corrupted (label and position are correct)
            if (summarydict[data_point]["true label"]==summarydict[data_point]["noisy label"] and summarydict[data_point]["true label"] == int(label) and summarydict[data_point]["clean position"]) or (summarydict[data_point]["noisy label"]==-1 and summarydict[data_point]["true label"] == int(label) and summarydict[data_point]["clean position"]):
                #not_corrupted_counter+=1
                if summarydict[data_point]["highlighted"]:
                    falsly_detected_counter += 1
            # data points is corrupted (label or position)
            elif (summarydict[data_point]["true label"]!=summarydict[data_point]["noisy label"] and summarydict[data_point]["noisy label"] == int(label) and summarydict[data_point]["noisy label"]!=-1) or (not summarydict[data_point]["clean position"] and summarydict[data_point]["true label"] == int(label)):
                corrupted_counter += 1
                if summarydict[data_point]["highlighted"]:
                    detected_corrupted_counter += 1
                else:
                    not_detected_corrupted_counter += 1
            

        print("\nlabel: ", index_to_label[label])
        print("noisy data points: ", noisy_counter)
        #print("real data points: ", real_counter)
        print("corrupted data points: ", corrupted_counter)
        print("amount of detected corruptions: ", detected_corrupted_counter)
        print("amount of not detected corruptions: ", not_detected_corrupted_counter)
        print("falsly detected corruptions: ", falsly_detected_counter)