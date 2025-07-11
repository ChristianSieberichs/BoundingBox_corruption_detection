import os
import logging

import xml.etree.ElementTree as ET

from utils._logging import start_logging, log_without_format, exception_handler


def load_dataloader(dataset_name):
    log_without_format("\nload dataloader")

    if dataset_name == "kitti":
        return kitti_loader()
    elif dataset_name== "reduced_kitti":
        return reduced_kitti_loader()
    elif dataset_name == "VOC2012":
        return VOC2012_loader()
    elif dataset_name == "controlled_VOC2012_loader":
        return controlled_VOC2012_loader()
    elif dataset_name == "controlled_removed_VOC2012_loader":
        return controlled_removed_VOC2012_loader()
    elif dataset_name == "VOC2012_testset_CatsDogs":
        return VOC2012_testset_CatsDogs()
    else:
        print("No dataloader was set")
        logging.info('No dataloader was set - program ended early')
        exit()



class kitti_loader():
    def __init__(self):
        # change to correct path
        self.img_dir = "/Datasets/KITTI/data_object_image_2/training/image_2"
        self.label_dir = "/Datasets/KITTI/data_object_label_2/training/label_2"

        self.image_path_list = os.listdir(self.img_dir)
        self.label_path_list = [image_path.replace('png', 'txt') for image_path in self.image_path_list]

    def __len__(self):
        # returning the number of existing images
        return len(self.image_path_list)
    
    def get_image_name(self, imagecounter):
        # returning a single image-name without path or file information
        return self.image_path_list[imagecounter].replace('.png', '')

    def get_image_path(self, imagecounter):
        # returning a single image-path based on a given number between 0 and __len__()
        return os.path.join(self.img_dir, self.image_path_list[imagecounter])

    def get_label_path(self, imagecounter):
        return os.path.join(self.label_dir, self.label_path_list[imagecounter])
    
    def get_bboxes(self, imagecounter):
        # load all bounding boxes and label for a chosen image
        bboxes= []
        label = []

        # open the label file, save class name and bounding box in list
        with open(os.path.join(self.label_dir,self.label_path_list[imagecounter]), "r") as file:
            for line in file:
                elements = line.split()
                class_name = elements[0]
                bbox = list(map(float, elements[4:8]))  # x_min, y_min, x_max, y_max

                label.append(class_name)
                bboxes.append(bbox)
        
        return label, bboxes

    def save_path_to_image(self, save_path): 
        # used during the validation - given the save path of the object, the imagecounter and the bbox is calculated
        # example save path: "saves/boundingboxes/kitti/car/000001_387_181_423_203.pt"
        
        image_name = save_path.split('/')[-1].split('_')[0]+'.png'
        bbox=[int(save_path.split('/')[-1].split('_')[1]),
              int(save_path.split('/')[-1].split('_')[2]),
              int(save_path.split('/')[-1].split('_')[3]),
              int(save_path.split('/')[-1].split('_')[4].replace('.pt', ''))]
        
        imagecounter = self.image_path_list.index(image_name)
        return imagecounter, bbox   


class reduced_kitti_loader():
    def __init__(self):
        # change to correct path
        self.img_dir = "/Datasets/KITTI/data_object_image_2/training/image_2"
        self.label_dir = "/Datasets/KITTI/data_object_label_2/training/label_2"

        self.image_path_list = os.listdir(self.img_dir)
        self.label_path_list = [image_path.replace('png', 'txt') for image_path in self.image_path_list]

    def __len__(self):
        # returning the number of existing images
        return len(self.image_path_list)
    
    def get_image_name(self, imagecounter):
        # returning a single image-name without path or file information
        return self.image_path_list[imagecounter].replace('.png', '')

    def get_image_path(self, imagecounter):
        # returning a single image-path based on a given number between 0 and __len__()
        return os.path.join(self.img_dir, self.image_path_list[imagecounter])

    def get_label_path(self, imagecounter):
        return os.path.join(self.label_dir, self.label_path_list[imagecounter])
    
    def get_bboxes(self, imagecounter):
        # load all bounding boxes and label for a chosen image
        bboxes= []
        label = []

        # open the label file, save class name and bounding box in list
        with open(os.path.join(self.label_dir,self.label_path_list[imagecounter]), "r") as file:
            for line in file:
                elements = line.split()
                class_name = elements[0]
                bbox = list(map(float, elements[4:8]))  # x_min, y_min, x_max, y_max

                if class_name!="DontCare" and class_name!="Misc":
                    label.append(class_name)
                    bboxes.append(bbox)
        
        return label, bboxes

    def save_path_to_image(self, save_path): 
        # used during the validation - given the save path of the object, the imagecounter and the bbox is calculated
        # example save path: "saves/boundingboxes/reduced_kitti/car/000001_387_181_423_203.pt"
        
        image_name = save_path.split('/')[-1].split('_')[0]+'.png'
        bbox=[int(save_path.split('/')[-1].split('_')[1]),
              int(save_path.split('/')[-1].split('_')[2]),
              int(save_path.split('/')[-1].split('_')[3]),
              int(save_path.split('/')[-1].split('_')[4].replace('.pt', ''))]
        
        imagecounter = self.image_path_list.index(image_name)
        return imagecounter, bbox
    



class VOC2012_loader():
    def __init__(self):
        # change to correct path
        self.img_dir = "/Datasets/VOC2012/JPEGImages"
        self.label_dir = "/Datasets/VOC2012/Annotations"
        
        # list of all data points and their annotations in identical order
        self.image_path_list = os.listdir(self.img_dir)
        self.label_path_list = [image_path.replace('jpg', 'xml') for image_path in self.image_path_list]
    
    def __len__(self):
        return len(self.image_path_list)
    
    def get_image_name(self, imagecounter):
        # returning a single image-name without path or file information
        return self.image_path_list[imagecounter].replace('.jpg', '')

    def get_image_path(self, imagecounter):
        # returning a single image-path based on a given number between 0 and __len__()
        return os.path.join(self.img_dir, self.image_path_list[imagecounter])

    def get_label_path(self, imagecounter):
        return os.path.join(self.label_dir, self.label_path_list[imagecounter])
    
    def get_bboxes(self, imagecounter):
        bboxes= []
        label = []

        annotation_path = os.path.join(self.label_dir,  self.label_path_list[imagecounter])

        # opening the xml-annotation file
        tree = ET.parse(annotation_path)
        root = tree.getroot()

        for obj in root.findall("object"):
            name = obj.find("name").text
            bbox = obj.find("bndbox")

            # bounding box coordinates
            x_min = int(round(float(bbox.find("xmin").text)))
            y_min = int(round(float(bbox.find("ymin").text)))
            x_max = int(round(float(bbox.find("xmax").text)))
            y_max = int(round(float(bbox.find("ymax").text)))
            bbox = [x_min, y_min, x_max, y_max]


            label.append(name)
            bboxes.append(bbox)

        return label, bboxes
    
    def save_path_to_image(self, save_path):
        # used during the validation - given the save path of the object, the imagecounter and the bbox is calculated
        # example save path: "saves/boundingboxes/VOC2012/tvmonitor/2009_001809_337_11_412_87.pt"

        image_name = save_path.split('/')[-1].split('_')[0]+'_'+save_path.split('/')[-1].split('_')[1]+'.jpg'
        bbox=[int(save_path.split('/')[-1].split('_')[2]),
              int(save_path.split('/')[-1].split('_')[3]),
              int(save_path.split('/')[-1].split('_')[4]),
              int(save_path.split('/')[-1].split('_')[5].replace('.pt', ''))]
        
        imagecounter = self.image_path_list.index(image_name)
        return imagecounter, bbox

class controlled_VOC2012_loader():
    def __init__(self):
        # change to correct path
        self.img_dir = "/Datasets/VOC2012/JPEGImages"
        self.label_dir = "/Datasets/VOC2012/Clean_PASCAL_PASCAL_VOC_Format"
        
        # list of all data points and their annotations in identical order
        self.label_path_list = os.listdir(self.label_dir)
        self.image_path_list = [label_path.replace('xml','jpg').replace('true_','') for label_path in self.label_path_list]
    
    def __len__(self):
        return len(self.image_path_list)
    
    def get_image_name(self, imagecounter):
        # returning a single image-name without path or file information
        return self.image_path_list[imagecounter].replace('.jpg', '')

    def get_image_path(self, imagecounter):
        # returning a single image-path based on a given number between 0 and __len__()
        return os.path.join(self.img_dir, self.image_path_list[imagecounter])

    def get_label_path(self, imagecounter):
        return os.path.join(self.label_dir, self.label_path_list[imagecounter])
    
    def get_bboxes(self, imagecounter):
        bboxes= []
        label = []

        annotation_path = os.path.join(self.label_dir,  self.label_path_list[imagecounter])

        # opening the xml-annotation file
        tree = ET.parse(annotation_path)
        root = tree.getroot()

        for obj in root.findall("object"):
            name = obj.find("name").text
            bbox = obj.find("bndbox")

            # bounding box coordinates
            x_min = int(round(float(bbox.find("xmin").text)))
            y_min = int(round(float(bbox.find("ymin").text)))
            x_max = int(round(float(bbox.find("xmax").text)))
            y_max = int(round(float(bbox.find("ymax").text)))
            bbox = [x_min, y_min, x_max, y_max]


            label.append(name)
            bboxes.append(bbox)

        return label, bboxes
    
    def save_path_to_image(self, save_path):
        # used during the validation - given the save path of the object, the imagecounter and the bbox is calculated
        # example save path: "saves/boundingboxes/VOC2012/tvmonitor/2009_001809_337_11_412_87.pt"

        image_name = save_path.split('/')[-1].split('_')[0]+'_'+save_path.split('/')[-1].split('_')[1]+'.jpg'
        bbox=[int(save_path.split('/')[-1].split('_')[2]),
              int(save_path.split('/')[-1].split('_')[3]),
              int(save_path.split('/')[-1].split('_')[4]),
              int(save_path.split('/')[-1].split('_')[5].replace('.pt', ''))]
        
        imagecounter = self.image_path_list.index(image_name)
        return imagecounter, bbox
    
                    

class controlled_removed_VOC2012_loader():
    def __init__(self):
        # change to correct path
        self.img_dir = "Datasets/VOC2012/JPEGImages"
        self.label_dir = "Datasets/VOC2012/Clean_PASCAL_PASCAL_VOC_Format"

        self.removed_data={
            "2011_003094": [34,184,200,282],
            "2010_006116": [366,195,383,269],
            "2010_006822": [254,314,500,340],
            "2011_003094": [185,287,426,373],
            "2011_003419": [308,240,375,485],
            "2010_006174": [83,172,216,250],
            "2011_006867": [128,74,476,343],
            "2008_006394": [430,181,495,193],
            "2011_006605": [264,99,294,141],
            "2012_001164": [0,137,103,375],
            "2012_001368": [0,189,191,308],
            "2008_006394": [435,189,498,205],
            "2010_002638": [299,166,473,197],
            "2011_001081": [409,93,420,97],
            "2009_004323": [203,0,500,350],
            "2011_006982": [101,202,102,207],
            "2012_003431": [187,96,189,110],
            "2010_006464": [161,242,345,371],
            "2008_005976": [36,37,485,347],
            "2011_005667": [446,152,500,243],
            "2012_004085": [214,131,277,176],
            "2011_005667": [389,146,458,214],
            "2012_004085": [0,130,27,189],
            "2012_002431": [0,157,318,500],
            "2008_002036": [82,116,97,131],
            "2010_001966": [130,250,133,256],
            "2012_001689": [221,44,231,46],
            "2009_004175": [132,154,147,176],
            "2012_003818": [174,240,301,339],
            "2012_002493": [101,195,111,224],
            "2010_001966": [127,249,129,256],
            "2008_005976": [47,0,220,14],
            "2011_003465": [253,2,255,8],
            "2011_001941": [5,237,40,264],
            "2010_004805": [139,162,240,290],
            "2007_003581": [0,162,500,375],
            "2007_004998": [52,76,500,374],
            "2008_007404": [1,4,400,300],
            "2007_003581": [277,16,369,76],
            "2011_006846": [0,227,68,302],
            "2012_000015": [180,69,288,398],
            "2012_000174": [0,46,408,360],
            "2011_006846": [0,162,42,226],
            "2011_005664": [223,159,224,160],
            "2012_004018": [134,210,210,279],
            "2010_006182": [454,275,460,375],
            "2008_005467": [42,119,363,319],
            "2009_004213": [437,200,466,233],
            "2012_003213": [1,95,103,168],
            "2012_002221": [423,180,497,358],
            "2010_001966": [122,250,128,255],
            "2011_004290": [237,73,384,292],
            "2007_005074": [188,165,303,225],
            "2010_004021": [354,85,500,223],
            "2010_005596": [38,47,360,294],
        }
        
        # list of all data points and their annotations in identical order
        self.label_path_list = os.listdir(self.label_dir)
        self.image_path_list = [label_path.replace('xml','jpg').replace('true_','') for label_path in self.label_path_list]
    
    def __len__(self):
        return len(self.image_path_list)
    
    def get_image_name(self, imagecounter):
        # returning a single image-name without path or file information
        return self.image_path_list[imagecounter].replace('.jpg', '')

    def get_image_path(self, imagecounter):
        # returning a single image-path based on a given number between 0 and __len__()
        return os.path.join(self.img_dir, self.image_path_list[imagecounter])

    def get_label_path(self, imagecounter):
        return os.path.join(self.label_dir, self.label_path_list[imagecounter])
    
    def get_bboxes(self, imagecounter):
        bboxes= []
        label = []

        annotation_path = os.path.join(self.label_dir,  self.label_path_list[imagecounter])

        image_name = self.image_path_list[imagecounter].replace(".jpg", "")
        if image_name in self.removed_data:
            xmin, ymin, xmax, ymax = self.removed_data[image_name]
        else:
            xmin, ymin, xmax, ymax = 0,0,0,0

        # opening the xml-annotation file
        tree = ET.parse(annotation_path)
        root = tree.getroot()

        for obj in root.findall("object"):
            name = obj.find("name").text
            bbox = obj.find("bndbox")

            # bounding box coordinates
            x_min = int(round(float(bbox.find("xmin").text)))
            y_min = int(round(float(bbox.find("ymin").text)))
            x_max = int(round(float(bbox.find("xmax").text)))
            y_max = int(round(float(bbox.find("ymax").text)))
            bbox = [x_min, y_min, x_max, y_max]

            if x_min==xmin and y_min==ymin and x_max==xmax and y_max==ymax:
                continue
            else:
                label.append(name)
                bboxes.append(bbox)

        return label, bboxes
    
    def save_path_to_image(self, save_path):
        # used during the validation - given the save path of the object, the imagecounter and the bbox is calculated
        # example save path: "saves/boundingboxes/VOC2012/tvmonitor/2009_001809_337_11_412_87.pt"

        image_name = save_path.split('/')[-1].split('_')[0]+'_'+save_path.split('/')[-1].split('_')[1]+'.jpg'

        bbox=[int(save_path.split('/')[-1].split('_')[2]),
              int(save_path.split('/')[-1].split('_')[3]),
              int(save_path.split('/')[-1].split('_')[4]),
              int(save_path.split('/')[-1].split('_')[5].replace('.pt', ''))]
        
        imagecounter = self.image_path_list.index(image_name)
        return imagecounter, bbox
    

class VOC2012_testset_CatsDogs():
    def __init__(self):
        # change to correct path
        self.img_dir = "Datasets/VOC2012_testset_CatsDogs/images"
        self.label_dir = "Datasets/VOC2012_testset_CatsDogs/label"
        
        # list of all data points and their annotations in identical order
        self.label_path_list = os.listdir(self.label_dir)
        self.image_path_list = [label_path.replace('xml','jpg').replace('true_','') for label_path in self.label_path_list]
    
    def __len__(self):
        return len(self.image_path_list)
    
    def get_image_name(self, imagecounter):
        # returning a single image-name without path or file information
        return self.image_path_list[imagecounter].replace('.jpg', '')

    def get_image_path(self, imagecounter):
        # returning a single image-path based on a given number between 0 and __len__()
        return os.path.join(self.img_dir, self.image_path_list[imagecounter])

    def get_label_path(self, imagecounter):
        return os.path.join(self.label_dir, self.label_path_list[imagecounter])
    
    def get_bboxes(self, imagecounter):
        bboxes= []
        label = []

        annotation_path = os.path.join(self.label_dir,  self.label_path_list[imagecounter])

        # opening the xml-annotation file
        tree = ET.parse(annotation_path)
        root = tree.getroot()

        for obj in root.findall("object"):
            name = obj.find("name").text
            bbox = obj.find("bndbox")

            # bounding box coordinates
            x_min = int(round(float(bbox.find("xmin").text)))
            y_min = int(round(float(bbox.find("ymin").text)))
            x_max = int(round(float(bbox.find("xmax").text)))
            y_max = int(round(float(bbox.find("ymax").text)))
            bbox = [x_min, y_min, x_max, y_max]


            label.append(name)
            bboxes.append(bbox)

        return label, bboxes
    
    def save_path_to_image(self, save_path):
        # used during the validation - given the save path of the object, the imagecounter and the bbox is calculated
        # example save path: "saves/boundingboxes/VOC2012/dog/2007_000063_123_115_379_275.pt"

        image_name = save_path.split('/')[-1].split('_')[0]+'_'+save_path.split('/')[-1].split('_')[1]+'.jpg'
        bbox=[int(save_path.split('/')[-1].split('_')[2]),
              int(save_path.split('/')[-1].split('_')[3]),
              int(save_path.split('/')[-1].split('_')[4]),
              int(save_path.split('/')[-1].split('_')[5].replace('.pt', ''))]
        
        imagecounter = self.image_path_list.index(image_name)
        return imagecounter, bbox
