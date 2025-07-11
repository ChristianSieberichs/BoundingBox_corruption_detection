# application of artifical noise 

import os
import json
import torch
import logging
import numpy as np
import pandas as pd

from utils._logging import start_logging, log_without_format, exception_handler

def label_noise_main(save_settings,setting, path_list, label_tensor, path_setting, pos_noise_list):
    n_samples = len(path_list)

    # save summarydict
    os.makedirs(os.path.join(path_setting['path_save_highlighteddata']), exist_ok=True)
    with open(path_setting['path_save_highlighteddata']+"position_noise.json", "w") as f:
        json.dump(pos_noise_list, f)

    # test if label noise should be added
    if setting['add_label_noise']:

        if not save_settings['recreate_noise'] and os.path.isfile(path_setting['path_noisy_label']+'label_tensor.pt'):
            # if the label noise has already been aplied one 
            log_without_format("loading of already created " + setting['label_noise_type'] + " noise")

            noisy_tensor = torch.load(path_setting['path_noisy_label']+'label_tensor.pt', weights_only=False)
        else:
            log_without_format("application of " + setting['label_noise_type'] + " noise")

            # apply label noise
            if setting['label_noise_type'] == "symmetric":
                noisy_tensor = symmetric(setting, n_samples, label_tensor)
            elif setting['label_noise_type'] == "asymmetric_SimiFeat":
                noisy_tensor = asymmetric_SimiFeat(setting, n_samples, label_tensor)
            elif setting['label_noise_type'] == "asymmetric":
                noisy_tensor = asymmetric(setting, n_samples, label_tensor)
            elif setting['label_noise_type'] == "instance":
                noisy_tensor = instancenet(setting, n_samples, label_tensor, path_setting,path_list)
            elif setting['label_noise_type'] == "instance2":
                noisy_tensor = instancenet2(setting, n_samples, label_tensor, path_setting,path_list)
            elif setting['label_noise_type'] == "optimized_label_swap":
                noisy_tensor=optimized_label_swap(setting, n_samples, label_tensor, path_setting, path_list)
            else:
                print("Noise - No label noise type was set")
                logging.info('No label noise type was set - program ended early')
                exit()
            
        # save the noisy data
        torch.save(noisy_tensor, path_setting['path_noisy_label']+'label_tensor.pt')
    else:
        noisy_tensor = label_tensor

    return noisy_tensor

def symmetric(setting, n_samples, label_tensor):
    if setting['rand_seed']>0:
        torch.manual_seed(setting['rand_seed'])

    # every element has an equal chance to be switched into a different class
    n_noisy = int(n_samples * setting['label_noise_rate'])  # Number of labels to be changed
    n_label = torch.max(label_tensor)+1

    # Select random indices to corrupt
    corrupt_indices = torch.randperm(n_samples)[:n_noisy]

    # Generate new labels
    noisy_label = label_tensor.clone()
    for idx in corrupt_indices:
        original_label = label_tensor[idx]
        
        # Choose a different class randomly
        possible_classes = torch.tensor([c for c in range(0, n_label) if c != original_label])
        new_label = possible_classes[torch.randint(len(possible_classes), (1,))].item()
        noisy_label[idx] = new_label
    
    return noisy_label

def asymmetric_SimiFeat(setting, n_samples, label_tensor):
    if setting['rand_seed']>0:
        torch.manual_seed(setting['rand_seed'])
    
    # changing the labels in a asymmetric way, similar to SimiFeat, by moving the label to the 'next' class
    n_noisy = int(n_samples * setting['label_noise_rate'])  # Number of labels to be changed
    n_label = torch.max(label_tensor)

    # Select random indices to corrupt
    corrupt_indices = torch.randperm(n_samples)[:n_noisy]

    # Generate new labels
    noisy_label = label_tensor.clone()
    for idx in corrupt_indices:
        original_label = label_tensor[idx]

        if noisy_label[idx]<n_label:
            noisy_label[idx]+= 1
        else:
            noisy_label[idx] = 0
    return noisy_label


def asymmetric(setting, n_samples, label_tensor):
    if setting['rand_seed']>0:
        torch.manual_seed(setting['rand_seed'])

    # changing the labels in a asymmetric way
    n_label = torch.max(label_tensor)+1
    noisy_label = label_tensor.clone()

    # Start with identity matrix (perfect classification)
    transition_matrix = np.eye(n_label)
    
    #idear: randomly creating a transition matrix which defines how data is transferd between the labels - Problem: could be fairly even split
    for i in range(n_label):
        # Generate random transition probabilities for misclassification
        noise_distribution = np.random.rand(n_label)
        noise_distribution[i] = 0  # No self-transition noise
        
        # Normalize to sum to the desired noise rate
        noise_distribution /= noise_distribution.sum()
        noise_distribution *= setting['label_noise_rate']
        
        # Apply noise while keeping the diagonal dominant
        transition_matrix[i] = (1 - setting['label_noise_rate']) * transition_matrix[i] + noise_distribution
        
    for i in range(n_samples):
        original_label = label_tensor[i]
        noisy_label[i] = np.random.choice(len(transition_matrix), p=transition_matrix[original_label])
    
    return noisy_label

def instancenet(setting, n_samples, label_tensor, path_setting, path_list):
    # changing the labels in an instance dependent way
    # this is done by using predictions from a network after softmax and using the appearing probabilities as noise
    # The focus is on changing data with an high entropy -> data a network is not sure about 
    n_label = torch.max(label_tensor)
    noisy_label = label_tensor.clone()

    if setting['rand_seed']>0:
        torch.manual_seed(setting['rand_seed'])

    if os.path.isfile(path_setting['path_load_predictions']):
        # make sure data presents the absolute path
        ordered_paths = [os.path.abspath(p) for p in path_list]

        # load softmax predictions of a network
        df = pd.read_csv(path_setting['path_load_predictions'])

        # data reorderd based on pathlist
        df.set_index("path", inplace=True)
        df = df.loc[ordered_paths].reset_index()
        
        # extract the columns which encode probabilities for the classes
        prob_cols = [col for col in df.columns if col.startswith("prob_class_")]
        predictions = torch.tensor(df[prob_cols].values, dtype=torch.float32)

        # compute entropy for each sample (higher entropy = more uncertainty)
        entropy = -torch.sum(predictions.clamp(min=1e-9)*predictions.clamp(min=1e-9).log(), dim=1)

        # Normalize entropy to scale label noise probability
        entropy = (entropy - entropy.min()) / (entropy.max() - entropy.min() + 1e-10)  # Normalize between [0,1]

        # Compute flip probability per sample (scaled by entropy)
        flip_prob = setting['label_noise_rate'] * (entropy / entropy.sum()) * n_samples  # Adjusted scaling

        # Sort samples by flip probability and select the top 'label_noise_rate * n_samples' to flip --> number of samples fliped is exact
        num_to_flip = int(setting['label_noise_rate'] * n_samples)
        flip_indices = np.argsort(flip_prob)[-num_to_flip:]  # Select highest flip probabilities
        
        # setting the probabilities for the classes
        for i in flip_indices:
            modified_probs = predictions[i].clone()
            modified_probs[label_tensor[i]] = 0  # Remove correct label
            modified_probs /= modified_probs.sum()  # Normalize remaining probs
            
            # Sample a new class
            noisy_label[i] = torch.multinomial(modified_probs, num_samples=1).item()
        
        return noisy_label
    else:
        print("Noise - No instance-prediciton is given")
        logging.info('No instance-prediciton is given - program ended early')
        exit()


def instancenet2(setting, n_samples, label_tensor, path_setting, path_list):
    # changing the labels in an instance dependent way
    # this is done by using predictions from a network after softmax and using the appearing probabilities as noise
    # The focus is on changing data with the highest score by the network

    noisy_label = label_tensor.clone()
    n_noisy = int(n_samples * setting['label_noise_rate'])  # Number of labels to be changed 

    if setting['rand_seed']>0:
        torch.manual_seed(setting['rand_seed'])

    if os.path.isfile(path_setting['path_load_predictions']):
        # make sure data presents the absolute path
        ordered_paths = [os.path.abspath(p) for p in path_list]

        # load softmax predictions of a network
        df = pd.read_csv(path_setting['path_load_predictions'])

        # data reorderd based on pathlist
        df.set_index("path", inplace=True)
        df = df.loc[ordered_paths].reset_index()
        
        # extract the columns which encode probabilities for the classes
        prob_cols = [col for col in df.columns if col.startswith("prob_class_")]
        predictions = torch.tensor(df[prob_cols].values, dtype=torch.float32)

        # list most likely predictions
        mislabel_creation = []
        for i in range(len(label_tensor)):
            predictions[i][label_tensor[i]]=0
            max_val = torch.max(predictions[i]).item()
            max_idx = torch.argmax(predictions[i]).item()

            mislabel_creation.append([max_val, max_idx])

        mislabel_creation = torch.tensor(mislabel_creation)

        # Get top n_samples values and their indices in column 0
        indices = torch.argsort(mislabel_creation[:, 0])

        counter = 0
        for i in indices:
            if mislabel_creation[i, 1] != label_tensor[i]:
                noisy_label[i.item()] = mislabel_creation[i,1].item()
                counter+=1
            if counter>=n_noisy:
                break
        
        return noisy_label
    else:
        print("Noise - No instance-prediciton is given")
        logging.info('No instance-prediciton is given - program ended early')
        exit()

def optimized_label_swap(setting, n_samples, label_tensor, path_setting, path_list):
    # the label is optimized to maximize the score for wrong label
    n_label = torch.max(label_tensor)
    noisy_label = label_tensor.clone()
    n_noisy = int(n_samples * setting['label_noise_rate'])  # Number of labels to be changed 

    if os.path.isfile(path_setting['path_save_scores']+'dist_indices.pt'):
        dist_indices = torch.load(path_setting['path_save_scores']+'dist_indices.pt', weights_only=False)

        # most common neighbor
        neighbor_label = label_tensor[dist_indices]

        # count the appearance of real label
        amount_real = (neighbor_label[:, :int(setting['knn'])]==label_tensor.unsqueeze(1)).sum(dim=1)

        amount_unreal = torch.zeros_like(amount_real)
        label_unreal = torch.zeros_like(amount_real)-1
        for i in range(n_label):
            amount_i = (neighbor_label[:, :int(setting['knn'])]==i).sum(dim=1)

            # remove the correct label
            amount_i[label_tensor==i]=0

            mask = amount_i > amount_unreal
            amount_unreal[mask]=amount_i[mask]
            label_unreal[mask]=i

        # Get top n_samples values and their indices in column 0
        indices = torch.topk(amount_unreal, n_noisy)[1]

        counter = 0
        for i in indices:
            if amount_unreal[i]>0:
                noisy_label[i.item()] = label_unreal[i].item()
                counter+=1
            if counter>=n_noisy:
                break

        return noisy_label
    else:
        print("Noise - No dist_indices is given")
        logging.info('No dist_indices is given - program ended early')
        exit()
