import os
import json
import torch
import shutil

import matplotlib.pyplot as plt
import matplotlib.patches as patches

from utils.utils import print_validation

def validate_applied_noise(save_settings, setting, path_setting, dataloader):
    # load the real and the noisy labels, check for every class which ones / how many data points were detected and which were not

    # load label tensors
    if os.path.isfile(path_setting['path_noisy_label']+'label_tensor.pt') and setting['add_label_noise']:
        noisy_label_tensor = torch.load(path_setting['path_noisy_label']+'label_tensor.pt', weights_only=False)

    # load position list
    if os.path.isfile(path_setting['path_save_highlighteddata']+'position_noise.json') and setting['add_pos_noise']:
        with open(path_setting['path_save_highlighteddata']+'position_noise.json') as f:
            pos_changes = json.loads(f.read())

    # load data
    true_label_tensor, scores, index_to_label, highlighted_data, path_list = load_highlights(save_settings, setting, path_setting)

    #transform the highlighted datapoints into a bool-tensor - 1 if highlighted
    highlighted_tensor = torch.zeros_like(true_label_tensor)
    for idx, i in enumerate(highlighted_data['objectcounter']):
        highlighted_tensor[i]=1


    summarydict = {}
    #dictionary structure: id, true label, noisy label, clean position, correct data, highlighted
    for id in range(true_label_tensor.size()[0]):
        # setting variables for data point dependent on existing position noise
        if 'pos_changes' in locals():
            clean_pos = True if pos_changes[id][0]==1 else False
        else:
            clean_pos = True

        # setting variables for data point dependent on existing label noise
        if 'noisy_label_tensor' in locals():
            correct = True if ((true_label_tensor[id]==noisy_label_tensor[id])and clean_pos) else False
            nosy_label_id = noisy_label_tensor[id].item()
        else:
            correct = clean_pos
            nosy_label_id = -1

        highlighted = True if highlighted_tensor[id]==1 else False

        item ={"true label": true_label_tensor[id].item(),                  # real label of the bounding box
               "noisy label": nosy_label_id,                                # noisy label of the bounding box
               "clean position": clean_pos,                                 # Correct position of the bounding box
               "correct data": correct,                                     # label and position are both correct?
               "highlighted": highlighted,                                  # was the data point highlighted?
               "score": scores[id, setting['knn']].item(),                  # score of the bounding box
               }
        summarydict[id] = item

    # save summarydict
    with open(path_setting['path_save_highlighteddata']+"summarydict.json", "w") as f:
        json.dump(summarydict, f, indent=4)
    
    print_validation(path_setting, summarydict)



def manuel_validation(save_settings, setting, path_setting, dataloader):
    # - show the data to the user and let him validate the results
    # - check if the data was already validated
    # load data
    true_label_tensor, scores, index_to_label, highlighted_data, path_list = load_highlights(save_settings, setting, path_setting)

    # initializing saving dictionaries
    manualdict={'objectcounter':[], 'paths':[], 'validation':[]}

    summarydict = {}
    summarydict['highlighted']={}
    for label in true_label_tensor.unique():
        summarydict['highlighted'][index_to_label[str(label.item())]]={}
        summarydict['highlighted'][index_to_label[str(label.item())]]['mislabel']=0
        summarydict['highlighted'][index_to_label[str(label.item())]]['badly located']=0
        summarydict['highlighted'][index_to_label[str(label.item())]]['truncated or coverd']=0
        summarydict['highlighted'][index_to_label[str(label.item())]]['correct']=0
        summarydict['highlighted'][index_to_label[str(label.item())]]['other']=0
    

    # iterate through every data point
    for idx, objectcounter in enumerate(highlighted_data['objectcounter']):
        manualdict['objectcounter'].append(objectcounter)
        manualdict['paths'].append(highlighted_data['paths'][idx])

        # image information and bounding boxes
        imagecounter, bbox = dataloader.save_path_to_image(path_list[objectcounter].replace('\\', '/'))
        x_min, y_min, x_max, y_max = bbox
        image_name = dataloader.get_image_name(imagecounter)
        #truncation_occlusion = dataloader.truncation_occlusion(path_list[objectcounter])        # please remove or add to all other dataloader

        print("\n image_name: ", image_name)

        # save path of the image file
        filename = image_name+'_'+str(x_min)+'_'+str(y_min)+'_'+str(x_max)+'_'+str(y_max)
        save_path = os.path.join(path_setting['path_save_validation'],highlighted_data['labels'][idx], filename).replace('\\', '/')
        
        #test if the object does already exist somewhere
        fileexists = find_existing_file(setting, save_path, filename, highlighted_data['labels'][idx]).replace('\\', '/')
        label = highlighted_data['labels'][idx]

        if fileexists!='':
            ending=int(fileexists.split('_')[-1].split('.')[0])
            save_path = save_path+'_'+fileexists.split('_')[-1]

            if ending==0:          # false label - 0
                summarydict['highlighted'][label]['mislabel']+=1
            elif ending==1:        # false BB-location - 1
                summarydict['highlighted'][label]['badly located']+=1
            elif ending==2:        # correct - 2                                             # remove or be consistent
                summarydict['highlighted'][label]['truncated or coverd']+=1
            elif ending==3:        # poor data - 3
                summarydict['highlighted'][label]['correct']+=1
            elif ending==4:        # other - 4
                summarydict['highlighted'][label]['other']+=1
            manualdict['validation'].append(ending)
            

            print("fileexists: ", fileexists)
            print("save_path: ", save_path)
            if fileexists!=save_path:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                shutil.copy(fileexists, save_path)
        else:
            # load image
            image_path = dataloader.get_image_path(imagecounter)
            image = plt.imread(image_path)

            # Create a plot
            fig, ax = plt.subplots(figsize=(20, 10))
            ax.imshow(image)                    
            ax.title.set_text('noisy label: '+highlighted_data['labels'][idx]+'\nScore: '+str(scores[objectcounter, setting['knn']].item()))

            # Calculate width and height for the rectangle
            width, height = x_max - x_min, y_max - y_min
            rect = patches.Rectangle((x_min, y_min), width, height, linewidth=2, edgecolor='r', facecolor='none')

            # Connect the key press event to the on_key function
            plt.gcf().canvas.mpl_connect('key_press_event', lambda event: object_feature(event, save_path, label, summarydict, manualdict))
            
            # Add the rectangle to the plot
            ax.add_patch(rect)
            plt.show()
    
    #######
    # save summarydict
    with open(path_setting['path_save_highlighteddata']+"manual_summarydict.json", "w") as f:
        json.dump(summarydict, f, indent=4)

    with open(path_setting['path_save_highlighteddata']+"manual_dict.json", "w") as f:
        json.dump(manualdict, f, indent=4)





def load_highlights(save_settings, setting, path_setting):
    # load label tensors
    true_label_tensor  = torch.load(path_setting['path_label']+'label_tensor.pt', weights_only=False)

    scores = torch.load(path_setting['path_save_scores']+'scores.pt', weights_only=False)

    with open(path_setting['path_label']+'index_to_label.json') as f:
        index_to_label = json.loads(f.read())
    
    with open(path_setting['path_save_highlighteddata']+"highlighted.json") as f:
        highlighted_data = json.loads(f.read())

    with open(path_setting['path_label']+'path_list.txt', 'r') as file:
        path_list = [line.strip() for line in file]
    return true_label_tensor, scores, index_to_label, highlighted_data, path_list


def object_feature(event, save_path, label, summarydict, manualdict):

    # Check which key was pressed
    if event.key in ['0']:          # false label - 0
        examin=0
        summarydict['highlighted'][label]['mislabel']+=1
    elif event.key in ['1']:        # false BB-location - 1
        examin=1
        summarydict['highlighted'][label]['badly located']+=1
    elif event.key in ['2']:        # correct - 2                                             # remove or be consistent
        examin=2
        summarydict['highlighted'][label]['truncated or coverd']+=1
    elif event.key in ['3']:        # poor data - 3
        examin=3
        summarydict['highlighted'][label]['correct']+=1
    elif event.key in ['4']:        # other - 4
        examin=4
        summarydict['highlighted'][label]['other']+=1
    
    manualdict['validation'].append(examin)
    
    os.makedirs(os.path.dirname(save_path+'_'+str(examin) + '.png'), exist_ok=True)      #erstellen des pfades
    plt.savefig(save_path+'_'+str(examin) + '.png')
    plt.close()




def find_existing_file(setting, save_path, filename, label):
    # test if the file has already been tested

    root_dir = os.path.join(save_path.split('/')[0], save_path.split('/')[1])
    os.makedirs(root_dir, exist_ok=True)
    for dataset_folder in os.listdir(root_dir):
        dataset_path = os.path.join(root_dir, dataset_folder)
        
        # test if the dataset is identical by testing if the folder starts with the datasets name
        if os.path.isdir(dataset_path) and dataset_folder.startswith(setting['dataset_name']) and not ('.' in dataset_path):
            
            # test if the label is identical
            label_path = os.path.join(dataset_path, label)
            if os.path.isdir(label_path):

                # test if the file is present
                for file_path in os.listdir(label_path):
                    if file_path.startswith(filename):
                        return os.path.join(label_path, file_path)
    return ''
