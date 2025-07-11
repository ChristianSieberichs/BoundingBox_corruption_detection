import os
import sys
import json
import time
import torch
torch.set_printoptions(precision=7)
import numpy as np

from utils._logging import start_logging, log_without_format, exception_handler


def apply_scores_main(save_settings, setting, path_setting, scores, feature_tensor, label_tensor, path_list, index_to_label):
    start_logging('apply scores for highlighting potential errors')
    # Exchangment of HOC in upcoming working steps - for now used in first tests
    probabilities = cal_thresholds(setting, path_setting, feature_tensor, label_tensor)           # uses Zhus method to calculate the HOC and choses the data with the worst score
    
    # apply boundaries
    probabilities = torch.maximum(torch.minimum(torch.tensor(probabilities), torch.tensor(1)), torch.tensor(0)).float()

    sel_noisy= torch.zeros_like(label_tensor)

    # scores of the selected neighborhood and label
    # not selecting the score for a fixed neighborhood, but the best score for a neighborhood larger nh
    nh=7
    _, indices = torch.max(scores[:, nh:], dim=1)
    indices += nh
    #indices = setting['knn']

    # mark 1-probability worst scores for each class
    for i, label in enumerate(torch.unique(label_tensor)):
        # extract the chosen scores
        label_scores = scores.gather(1, indices.unsqueeze(1)).squeeze(1)
        sel_scores = label_scores[label_tensor==label]

        # quantile positioned at the 1-probability position between the selected scores
        threshold = torch.quantile(sel_scores, 1-probabilities[i].item())

        sel_noisy[(label_scores<threshold)*(label_tensor==label)] += 1

    log_without_format("thresholds applied")
        
    # save the noisy data points with the score, the path and the given label
    results = {
        "paths": [],
        "scores":[],
        "labels":[],
        "objectcounter":[]
    }

    sel_noisy = sel_noisy.nonzero(as_tuple=False)
    for idx in sel_noisy:
        idx=idx.item()
        path = path_list[idx]
        score = scores[idx,setting['knn']].item()
        label = index_to_label[label_tensor[idx].item()]
        objectcounter = idx

        results["paths"].append(path)
        results["scores"].append(score)
        results["labels"].append(label)
        results["objectcounter"].append(objectcounter)
    
    os.makedirs(os.path.dirname(path_setting['path_save_highlighteddata']), exist_ok=True)
    # Save once everthing is done
    with open(path_setting['path_save_highlighteddata']+"highlighted.json", "w") as f:
        json.dump(results, f, indent=4)
    



def cal_thresholds(setting, path_setting, feature_tensor, label_tensor):
    nlabel = int(torch.max(label_tensor)+1)

    import importlib.util
    hoc_dir = os.getcwd() + '/programs/HOC_programs'
    hoc_path = os.path.join(hoc_dir, "HOC_calculation.py")
    hoc_dir = os.path.abspath(hoc_dir)

    # remove cached utils module if existent
    if 'utils' in sys.modules:
        del sys.modules['utils']

    # Backup the original sys.path
    original_sys_path = sys.path.copy()

    # Insert the HOC folder at the front
    sys.path.insert(0, hoc_dir)

    # Load and run the HOC module
    spec = importlib.util.spec_from_file_location("HOC_calculation", hoc_path)
    HOC_calculation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(HOC_calculation)

    dist_indices = torch.load(path_setting['path_save_scores']+'dist_indices.pt', weights_only=False)
    #dist_indices = None


    #the following code is an addaption of the original implementation of HOC - the code is mostly copied, variables are set identically to the original
    T_init = None               # global variable initialization
    p_init = None               # global variable initialization
    sel_noisy=[]                # technically a copy of recorded noisy data, but the list copied from is never used

    noise_or_not = None
    record = None                      # nested list of features and the index of the data point
    T_given_noisy = None               # noise transition matrix
    T_given_noisy_true = None          # truely false data, not given


    # load saved data - features and labels - and transform them into the format used by Zhu
    #label_tensor = torch.load(path_label, weights_only=False).int()-1        #-1 because the labels start with "1", reducing saves one vector element

    record = [[] for _ in range(int(torch.max(label_tensor)+1))]
    for i in range(feature_tensor.size()[0]):
        record[label_tensor[i]].append({'feature': feature_tensor[i].detach().cpu(), 'index': torch.tensor(i)})


    nlabel = int(torch.max(label_tensor)+1)         # number of label
    max_neighbors = 15000 if label_tensor.size()[0]>15000 else int(label_tensor.size()[0])                          # maximum amount of data points considerd per iteration
    config = HOC_calculation.parser_data(nlabel=nlabel, knn=setting['knn'], max_neighbors=max_neighbors, )          # parser of the main programm

    ################ start of HOC code, can be found in 'noniterate_detection' of his main program
    data_set, noisy_prior = HOC_calculation.data_transform(record, noise_or_not, sel_noisy)

    # the method was set to "rank1" in the original code
    if config.method == 'rank1':
        T, p = HOC_calculation.get_T_global_min_new(config, data_set=data_set, max_step=config.max_iter if T_init is None else 20,
                                        lr=0.1 if T_init is None else 0.01, NumTest=config.G, T0=T_init, p0=p_init, dist_indices=dist_indices)          # dist_indices added to replace the next neighbors

        T_given_noisy = T * p / noisy_prior
        
        # add randomness   ---   I commeted out this part of the code, originally some random changes were applied here to extract sometimes more, sometimes less data points
        #for i in range(T.shape[0]):
        #    T_given_noisy[i][i] += np.random.uniform(low=-0.05, high=0.05)
    #print("T_given_noisy: ", np.around(T_given_noisy,3))
    T_given_noisy[np.isinf(T_given_noisy)] = 0
    ################ end of Zhus code

    # Restore sys.path afterward to keep the environment safe
    sys.path = original_sys_path
    del sys.modules['utils']
    return T_given_noisy[torch.arange(len(T_given_noisy)), torch.arange(len(T_given_noisy))]
