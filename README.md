This GitHub contains the code of the paper "WORK TITLE".

The project is inspired by SimiFeat's approach in corruption detection without training, presented in "[Detecting Corruptesd Labels Without Training a Model to Predict](https://arxiv.org/abs/2110.06283)", and addapts the approach to bounding-box based detctions. During the validation, a quality controlled version of the [VOC2012](https://www.edge-ai-vision.com/2022/08/how-we-cleaned-up-pascal-and-improved-map-by-13/), provided by Hasty, and [KITTI's](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d) “2D object detection evaluation” were used. Due to their size, the datasets are not provided in this GitHub, but the validation of the datasets can be found [here](https://drive.google.com/drive/folders/15MyMmQz-57SOFgb3E6Fv0T0VfuHoTEaZ?usp=drive_link).

When you plan to execute the program, please check the following steps:
1. Have a look at the configuration-file "config.yaml".
   - Choose the wanted dataset
   - Choose the use of noise, the kind of noise and the noise rate
   - If set, the program will try to save and load data from previous executions to save time, but this will cost memory. If enough memory is present the varialbes at 'save_settings' and 'loadifpossible' can be set to True
2. A dataloader, provided at 'programs/dataloader.py', is needed for execution. Dataloader for KITTI and VOC are provided.
   - When executing the program for KITTI or VOC2012, set the dataloaders path towards the data and the label
   - When introducing a new dataset, a new dataloader must also be created
     1. list all image and annotation files in the same order in the variables "self.image_path_list" and "self.label_path_list"
     2. recreate the function "get_image_name(self, imagecounter)" by returning the name of the image (used for loading and saving data)
     3. recreate the function "get_image_path(self, imagecounter)" by returning a chosen image-path
     4. recreate the function "get_label_path(self, imagecounter)" by returning a chosen annotation-path
     5. recreate the function "get_bboxes(self, imagecounter)" by listing all bounding boxes and labels in the image. Make sure that the boundgin boxes are saved in the correct format "[x_min, y_min, x_max, y_max]".
     6. "save_path_to_image(self, save_path)" can be recreated and is used during validation. Given the path name, which is structed '/Dataset_name/label/image_name+bbox.pt', the position in the "self.image_path_list" needs to be returned.
     7. include the new dataset in the function "def load_dataloader(dataset_name)" and set it in the config-file
3. The program can be started by "main.py".
4. After running the program, the detected, possibly corrupted, bounding boxes, are saved at "save/highlighted/"+dataset_name in a json-dictonary containing the bounding box-pathes, the scores, the label and the number of the bounding box
5. During validation (validation_main.py), the cofig-settings are used
   - When noise was applied, the validation is done in an automatic fashion, testing every bounding box and saving if the bounding box was and should have been detected. The results are saved for every data point in a file called "summarydict" at "save/highlighted/"+dataset_name.
   - When noise was not applied, the validation needs to be done manually. In this case every highlighted bounding box is presented to the user, by pressing one of the following numbers, the user can classify the data:
       - "0" - "false label"
       - "1" - "badly located"
       - "2" - "correct" bounding box / no errors
       - "3" - truncated / covered
       - "4" - "other" / errors which are not covered by the previous
       - additional error cases can be added in "validate_scores.py"
       - results are saved in two dictionaries ("manual_dict" and manual_summary") containing the classification on a general and an individual basis
