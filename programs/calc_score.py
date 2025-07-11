import os
import torch

from utils.metrics import calc_distances
from utils._logging import start_logging, log_without_format, exception_handler

def calc_score_main(save_settings, setting, path_setting, feature_tensor, label_tensor, scores_exists, overlap_label):
    # calculate and/or load scores
    if scores_exists and setting['loadifpossible']:
        start_logging('load scores data')

        # load scores
        scores = torch.load(path_setting['path_save_scores']+'scores.pt', weights_only=False)

    elif os.path.isfile(path_setting['path_save_scores']+'dist_indices.pt') and setting['loadifpossible']:
        start_logging('load distance-indices')
        # start score calculation based on the knowledge of the closest neighbors
        dist_indices = torch.load(path_setting['path_save_scores']+'dist_indices.pt', weights_only=False)

        # calculate the scores
        scores = get_scores(setting, label_tensor, dist_indices)

        if save_settings['save_scores']:
            os.makedirs(os.path.dirname(path_setting['path_save_scores']), exist_ok=True)
            torch.save(scores, path_setting['path_save_scores']+'scores.pt')
    else:
        start_logging("calculate scores")
        # start score calculation based on the features
        distances = calc_distances(setting, feature_tensor)

        # get the closest max_neighbors neighbor-indices but the closest (which is the data point itself)
        dist_indices = distances.argsort(axis=1)[:,1:setting['max_neighbors']+1]
        
        # given at this point are the distance indices of all data points - in a next step one has to check potential overlap
        if setting['remove_overlap']:
            dist_indices = remove_overlap(setting, dist_indices, label_tensor, overlap_label, distances)
        
        os.makedirs(os.path.dirname(path_setting['path_save_scores']), exist_ok=True)
        torch.save(dist_indices, path_setting['path_save_scores']+'dist_indices.pt')

        # calculate the scores
        scores = get_scores(setting, label_tensor, dist_indices)

        # save calculated scores
        torch.save(scores, path_setting['path_save_scores']+'scores.pt')
    return scores


def get_scores(setting, label_tensor, dist_indices):
    # create a tensor to store closeby classes, the data is stored in 2d, first dim for the data points, second for the amount of neighbors, third the labels for each class
    transformed_data = label_tensor[dist_indices].int()     #mapping the indices on classes

    # zero-tensor of the size (data_points, neighbors, Labelanzahl)
    label_iterator = torch.zeros((int(label_tensor.size()[0]),setting['max_neighbors'],int(torch.max(label_tensor)+1)))

    # for each data point, set the value to one, which  mirrors the label of the neighbor
    print("transformed_data.size(): ", transformed_data.size())
    b = torch.arange(setting['max_neighbors'])
    for i in range(dist_indices.size(0)):
        label_iterator[i,b,transformed_data[i]] = 1

    # add the number of neighbors per label up to the max-neighbor
    label_iterator = torch.cumsum(label_iterator,1)

    # calculate the score as the number of labels of the own class devided by the lenght of the vector
    scores = torch.zeros((int(label_tensor.size()[0]),setting['max_neighbors']))
    for i in range(dist_indices.size(0)):
        scores[i] = label_iterator[i,:,label_tensor[i]]/label_iterator[i,:].pow(2).sum(1).sqrt()
    
    return scores


def check_existance_scores(path_setting):
    return os.path.isfile(path_setting['path_save_scores']+'scores.pt')

def remove_overlap(setting, dist_indices, label_tensor, overlap_label, distances):
    #tensor of all neighbor labels
    neighbor_label = label_tensor[dist_indices]         # shape(data points, neighborhood)
    #overlap_label                                      # shape(data points, label overlaps)

    # Expand for broadcasting
    neighbor_label_exp = neighbor_label.unsqueeze(2)        # shape(data points, neighborhood, 1)
    overlap_label_exp = overlap_label.unsqueeze(1)          # shape(data points, 1, label overlaps)

    # Mask, True where a neighbor_label is in overlap_label AND the overlap has a value different of -1
    in_overlap = (neighbor_label_exp == overlap_label_exp) & (overlap_label_exp != -1)

    # reduce to (data points, neighborhood) - test if "True" is present somewhere
    in_overlap = in_overlap.any(dim=2)
    true_count = in_overlap.sum(dim=1)                                              # amount of overlaps per row
    if max(true_count)>(neighbor_label.size()[1]-setting['knn']):         # test if there are enough neighbors left to calculate the score
        # cases in which the number of different classed neighbors is larger than the amount of claculated neighbors 
        #   for now ignored - if this is the case, the overlap seems to be so significant that the box does not make sense in the first place
        #   one could try to fix such cases by using more neighbors or repeating the calcualtion for critical cases
        #  
        # calculate as many neighbors as needed to fill in setting['max_neighbors']
        # set there indices in dist_indices first 'max_neighbors' positions + set the in_overlap-row to False
        
        print(sum(true_count>(neighbor_label.size()[1]-setting['max_neighbors'])).item(), " times too many neighbors need to be removed - calc_score.py")
        #exit()

    # remove the overlapping neighbors to the end of the neighborshood size
    sort_order = torch.argsort(in_overlap.int(), dim=1, stable=True)
    dist_indices = torch.gather(dist_indices, dim=1, index=sort_order)

    return dist_indices
