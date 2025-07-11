import os
import torch
import random
import numpy as np
import matplotlib.pyplot as plt

noise_pos_counter = 0
def extract_data_main(save_settings, setting, path_setting, dataloader, featureextractor, imagecounter, extract_data_exists, pos_noise_list, overlap_label):
    #list of extracted bounding boxes for imagecounter
    bbox_list = []
    save_path_list = []

    # noise position variables
    apply_next_noise = False
    global noise_pos_counter

    if extract_data_exists and setting['loadifpossible'] and save_settings['save_boundingboxes']:
        # load pre-saved data
        label, bboxes = dataloader.get_bboxes(imagecounter)
        image_name = dataloader.get_image_name(imagecounter)
        
        for bbox_counter in range(len(bboxes)):
            x_min, y_min, x_max, y_max = map(int, bboxes[bbox_counter])
            save_path = os.path.join(path_setting['path_save_boundingboxes'],label[bbox_counter],
                                         image_name+'_'+str(x_min)+'_'+str(y_min)+'_'+str(x_max)+'_'+str(y_max)+'.pt')
            bbox_list.append(torch.load(save_path, weights_only=False))
            save_path_list.append(save_path)
    else:
        # extract single data point from dataset
        image_path = dataloader.get_image_path(imagecounter)
        label, bboxes = dataloader.get_bboxes(imagecounter)

        # load image from given path
        image =  plt.imread(image_path)
        for bbox_counter in range(len(bboxes)):
            if setting['add_pos_noise'] and random.random()<setting['pos_noise_rate']:
                noise_pos_counter+=1
            
            #apply random movement to the bounding boxes
            if noise_pos_counter>0:
                noise_pos_counter-=1

                bbox_tensor, iou, movementx, movementy, apply_next_noise = snip_noisy_bboxes(image,bboxes[bbox_counter],featureextractor, setting, bbox_counter, bboxes, label)
                pos_noise_list.append([iou, movementx, movementy])     # iou, movement x, movement y

                # bounding box could not be shifted - next one will
                if apply_next_noise:
                    noise_pos_counter+=1
            else:
                # extract bounding box area of the image
                bbox_tensor = snip_bboxes(image,bboxes[bbox_counter],featureextractor)
                pos_noise_list.append([1,0,0])     # iou, movement x, movement y
            
            bbox_list.append(bbox_tensor)

            save_path = save_bboxes(save_settings, dataloader,bbox_tensor, bboxes, bbox_counter, imagecounter, path_setting, label)
            save_path_list.append(save_path)
        
        #save the label of overlapping bounding boxes
        overlap_label = overlap(overlap_label, bboxes, label)

    return bbox_list, save_path_list, pos_noise_list, overlap_label


def check_existance_extracted(path_setting):
    return os.path.isdir(path_setting['path_save_boundingboxes'])

def snip_noisy_bboxes(image, bbox, featureextractor, setting, bbox_counter, bboxes, label):
    # moving the bounding box by randomly choosing an angle and moving the box in the direction till iou is reached
    target_iou = setting['pos_noise_strenght']

    img_w = np.shape(image)[1]
    img_h = np.shape(image)[0]

    x_min, y_min, x_max, y_max = bbox
    box_w, box_h = x_max - x_min, y_max - y_min
    cx, cy = (x_min + x_max) / 2, (y_min + y_max) / 2  # center

    # redo multiple times if angle is chosen poorly
    for _ in range(5):
        diff=1
        angle = np.random.uniform(0, 2 * np.pi)  # random direction

        # Conservative estimate: go only as far as image bounds allow
        max_radius = min(img_w, img_h)

        # Binary search over radius to find correct IoU
        r_low, r_high = 0, max_radius
        best_box = [-1,-1,-1,-1]
        best_iou_diff = float('inf')

        for _ in range(20):  # 20 iterations should be precise enough
            r = (r_low + r_high) / 2        #positioning the box between min and max setting
            new_cx = cx + r * np.cos(angle)
            new_cy = cy + r * np.sin(angle)

            new_box = [
                int(round(new_cx - box_w / 2)),
                int(round(new_cy - box_h / 2)),
                int(round(new_cx + box_w / 2)),
                int(round(new_cy + box_h / 2)),
            ]

            # test if bounding box is inside the image
            #if not ((0 <= x_min < x_max <= img_w) and (0 <= y_min < y_max <= img_h)):
            if new_box[0]<=0 or img_w<=new_box[2] or new_box[1]<=0 or img_h<=new_box[3]:
                r_high = r  # too far, shrink radius
                #continue
            else:
                # calculate iou
                iou = compute_iou(bbox, new_box)
                diff = abs(iou - target_iou)

                # recalibrate the borders
                if iou > target_iou:
                    r_low = r
                else:
                    r_high = r

                if diff < best_iou_diff:
                    best_iou_diff = diff
                    best_box = new_box

            #break if the difference is smaller than 1%
            if diff < 0.01:
                break
        #break if the difference is smaller than 1%
        if diff < 0.01:
            break
    
    # check if the box has been moved onto another box of the same class
    overlap_same_class = False
    for idx2, bbox2 in enumerate(bboxes):
        #blocking overlap with itself, overlap with elementes of the same kind (group of x) and overlap with labels already existent
        if bbox_counter!=idx2 and label[idx2]==label[bbox_counter]:
            iou = compute_iou(best_box, bbox2)
            if iou>0:
                overlap_same_class = True
                break

    
    if diff > 0.01 or new_box[0]<=0 or img_w<=new_box[2] or new_box[1]<=0 or img_h<=new_box[3] or overlap_same_class:
        # returns the ture bounding box - guarantees that the next bbox will be noisy
        bbox_tensor = snip_bboxes(image, bbox, featureextractor)
        #print("0 bbox_tensor.sum(): ", bbox_tensor.sum(), "  overlap_same_class: ", overlap_same_class)         # remove
        apply_next_noise = True
        return bbox_tensor, 1, 0, 0, apply_next_noise
    else:
        bbox_tensor = snip_bboxes(image, best_box, featureextractor)
        #print("1 bbox_tensor.sum(): ", bbox_tensor.sum(), "  iou: ", iou)         # remove
        movementx = cx-new_cx
        movementy = cy-new_cy

        return bbox_tensor, iou, movementx, movementy, False

def snip_bboxes(image, bbox, featureextractor):
    # snip bounding box
    x_min, y_min, x_max, y_max = map(int, bbox)
    bbox_image = image[y_min:y_max,x_min:x_max]
    bbox_tensor = featureextractor.transform_bbox(bbox_image)
    return bbox_tensor
    

def save_bboxes(save_settings, dataloader,bbox_tensor, bboxes, bbox_counter, imagecounter, path_setting, label):
    # save the bounding boxes if save_boundingboxes is set
    x_min, y_min, x_max, y_max = map(int, bboxes[bbox_counter])
    image_name = dataloader.get_image_name(imagecounter)

    # all object specific data is stored by using: label_class/image_path_x_min_y_min_x_max_y_max
    os.makedirs(os.path.join(path_setting['path_save_boundingboxes'], label[bbox_counter]), exist_ok=True)
    save_path = os.path.join(path_setting['path_save_boundingboxes'],label[bbox_counter],
                                image_name+'_'+str(x_min)+'_'+str(y_min)+'_'+str(x_max)+'_'+str(y_max)+'.pt')
    
    if save_settings['save_boundingboxes']:
        torch.save(bbox_tensor,save_path)
    
    return save_path

def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    unionArea = areaA + areaB - interArea
    return interArea / unionArea if unionArea > 0 else 0.0


def overlap(overlap_label, bboxes, label):
    # test if a bounding boxes overlap with one another
    for idx1, bbox1 in enumerate(bboxes):
        helperlist = []
        label_list = [label[idx1]]

        for idx2, bbox2 in enumerate(bboxes):
            #blocking overlap with itself, overlap with elementes of the same kind (group of x) and overlap with labels already existent
            if idx1!=idx2 and label[idx2] not in label_list:
                iou = compute_iou(bbox1, bbox2)
                if iou>0:
                    helperlist.append(label[idx2])
                    label_list.append(label[idx2])
        overlap_label.append(helperlist)
    return overlap_label
        
