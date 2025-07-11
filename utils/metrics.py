import torch


def calc_distances(setting, feature_tensor):
    # starting the metric calculation
    if setting['metric'] == "cosine":
        distances = cosine_distance(feature_tensor, setting['device'])
    elif setting['metric'] == "euclid":
        distances = euclid_distance(feature_tensor, setting['device'])
    elif setting['metric'] == "random":
        distances = random(feature_tensor)
    else:
        print("No and/or false metric has been chosen")
    return distances

def cosine_distance(data:torch.Tensor, device) -> torch.Tensor:
    data = data.to(device)
    distances = torch.zeros((data.size(0), data.size(0))).to(data.device)
    for i in range(data.size(0)):
        #if i%100==0:
        #    print("distance for datapoint: ", i)
        distances[i] = torch.cosine_similarity(data[i:i+1], data, dim=1).float()
    
    #cosine similarity is not a "distance". The cosine similarity is 1 if both vectors are identical and -1 if directions are opposit to each other
    # meaning: the datapoint with the smallest values are the most different --> multiplication with -1
    return distances.to('cpu')*(-1)+1

def euclid_distance(data:torch.Tensor, device) -> torch.Tensor:
    data = data.to(device)
    distances = torch.zeros((data.size(0), data.size(0))).to(data.device)
    for i in range(data.size(0)):
        #if i%100==0:
        #    print("distance for datapoint: ", i)
        distances[i] = torch._euclidean_dist(data[i:i+1], data).float()
    return distances.to('cpu')

def random(data:torch.Tensor) -> torch.Tensor:
    distances = torch.rand((data.size(0), data.size(0)))
    return distances