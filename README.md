# Training-Free Identification of Annotation Corruptions in Object Detection Datasets

This GitHub contains the code of the paper "Training-Free Identification of Annotation Corruptions in Object Detection Datasets".

With this project we provide a lightweight, training-free method for the identification of corruptions in object detection datasets. Instead of relying on model training, the approach projects data into a CLIP-based feature space and assigns a consistency-based score to each bounding box.
Building on the SimiFeat framework—originally designed for classification and presented in "[Detecting Corrupted Labels Without Training a Model to Predict](https://arxiv.org/abs/2110.06283)"—we adapt the method for object detection and evaluate it under realistic noise settings (~5%) as well as on real-world datasets such as a cleaned version of the [VOC2012](https://www.edge-ai-vision.com/2022/08/how-we-cleaned-up-pascal-and-improved-map-by-13/) [second link](https://drive.google.com/file/d/1PB_c_rJSp0VynzJRfcqn5ap7cuZOAz-j/view) and [KITTI's](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d). The method achieves high recall on label-level corruption and enables fast, scalable dataset auditing without the need for retraining or model fine-tuning.

Due to their size, the datasets VOC2012 and KITTI are not provided in this GitHub, but our validation of both can be found [here](https://drive.google.com/drive/folders/1uwUc5C-yMlQd96rn6HIy1Dil92fZvyCi). For a testcase we provide an example subset containing all images and annotations for the cat and dog classes from VOC2012.

## ✅ Environment & Requirements

This code was tested with Python 3.12.11.
Other Python versions will likely work, but some packages may have version-specific constraints.  

All required dependencies are listed in `requirements.txt`.

### Quick Setup

You can create a clean virtual environment and install everything as follows:

```bash
# (Optional) Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate     # Linux/macOS
# venv\Scripts\activate.ps1  # Windows PowerShell

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# The script can be started using
python main.py
```

## Repository Structure
```
BoundingBox_corruption_detection/
├── Datasets/                 # contains datasets in subfolders, the format of the dataset as to be alignd with the dataloader.py
├── log/                      # logs the program execution for error identification
├── programs/                 # contains the programs for the most important steps of the main program
    └── HOC_programs/         # copied program of the HOC, originally from (https://arxiv.org/abs/2102.05291)
├── saves/                    # data saved during execution of the program
├── utils/                    # contains utility-programs 
├── config.yaml               # configuration file for execution of the program
├── main.py                   # main program for starting the corruption detection
├── validatqaion_main.py      # main program for validating the corruption detection (not started automatically after main)
├── requirements.txt
└── README.md
```

## Program execution
This GitHub contains an example dataset intended for the first time use of the software. This dataset can be found in the folder `Datasets/VOC2012_testset_CatsDogs` in which all `images` and `label` from the cleaned VOC2012 (no corruptions) are provided which contain a cat or a dog. The entire program is preset to execude this dataset using 5% symmetric label noise.

The program can be started by executing `main.py`, which results in the following steps:
1. Settings are loaded from `config.yaml` are loaded and tested. The settings contain the used dataset, feature extractor, adding of noise, save settings, etc.
2. Dataloader and featureloader are loaded
3. Check if save-files from previous runs exist to safe time
4. Iteration over all images, extracting the bounding boxes, adding positional noise (if set) and transformation into the feature space
5. Application of label noise (if set)
6. Calculation of scores for every bounding box
7. Calculation of label specific thresholds using the HOC and application of the thresholds
8. Saving all highlighted bounding boxes

The validation of the detected corruptions is not executed automatically but can be started by executing `validataion_main.py`, which follows the steps:
1. Settings are loaded from `config.yaml`
2. Test if neccessary data (label, detected corruptions, etc.) exist
3. Validation depending on the adding of noise
   1. Automatic validation if noise was added
   2. Manual validation if no noise was added
The validation saves the corruption and detection of every bounding box. When automatic validation is applied it will also print the performance of the program for every class.

## Program usage
When you plan to execute the program with different settings or different data, please check the following steps:
1. Have a look at the configuration-file `config.yaml`. The file contains three dictionaries `save_settings` (controls the amount of saved data), `setting` (settings for the method execution) and `path_setting` (save and loading path). Using the setting dictionary you can:
   - choose the executed dataset
   - choose the use of noise (label and/or position), the noise rate and for the label also the noise type
   - set used metric and neighborhood size
   - set a random seed
   - set if the program should load data from previous runs (`loadifpossible=True`) which saves time but also costs memory space
2. When exchangeing the used dataset a dataloader must be provided at `programs/dataloader.py`
   - Dataloaders for KITTI and VOC2012 are provided, to use them `dataset_name` must be set to 'kitti' or 'VOC2012' and the dataloaders path towards the data and the label must be set (`programs/dataloader.py`: line 34+35 for KITTI, 147+148 for VOC)
   - When introducing a new dataset, a new dataloader must also be created and provide the following functions (`imagecounter` used for a fix image/annotation-combination):
      1. `get_image_name(self, imagecounter)`: returns the name of the image - only used for loading and saveing data
      2. `get_image_path(self, imagecounter)`: returns the path to the image - used for loading image data
      3. `get_label_path(self, imagecounter)`: returns the path to the annotation - used for loading annotations
      4. `get_bboxes(self, imagecounter)`: returns all bounding boxes (format `[x_min, y_min, x_max, y_max]`) and there label from an image - used to snip the bounding boxes and save there label
      5. `save_path_to_image(self, save_path)`: given the name of the bounding box the function returns the `imagecounter` - used only during manual validation to get the image to a detected bounding box
   - When the dataloader is complete include the new dataset in the function `def load_dataloader(dataset_name)` and set it in the config-file.
3. Programs which might also be of interest are:
   - `noise.py`: contains the applied label noise. New noise types can be added and included in `def label_noise_main` to be used during program execution
   - `metrics.py`: contains the metrics usable for neighbor calculation in the feature space (for the CLIP feature extractor cosine-similarity works best)
   - `feature_extractor`: contains the choseable feature extractors (which is currently only CLIP)
4. After the execution of the program, detected corrupted bounding boxes are saved at `save/highlighted/`+dataset_name in a json-dictonary containing the bounding box-pathes, the scores, the label and the number of the bounding box in the dataset
5. During validation (`validation_main.py`), the config-settings are used
   - When noise was applied, the validation is done in an automatic fashion, testing every bounding box and saving if the bounding box was and should have been detected. The results are saved for every data point in a file called `summarydict` at `save/highlighted/`+dataset_name and are printed for the entire class.
   - When noise was not applied, the validation needs to be done manually. In this case every detected bounding box is presented to the user, by pressing one of the following numbers, the user can classify the data manually:
       - "0" - "false label"
       - "1" - "badly located"
       - "2" - "correct" bounding box / no errors
       - "3" - truncated / covered
       - "4" - "other" / errors which are not covered by the previous numbers
       - additional error cases can be added in `validate_scores.py`
       - results are saved in two dictionaries (`manual_dict` and `manual_summary`) containing the corruptions on bounding box based and class based

## Result Summary & Limitations
When applied on real world noise rates our method achieves:

- Recall: Up to 99% for label-level corruption under realistic noise rates (5% symmetric or asymmetric).
- Speed: Full pipeline completes in under 12 minutes on VOC2012 (43,000+ bounding boxes).
- Training-free: No need to train or fine-tune a network—ideal for quick dataset auditing.

Our method has two known limitations we highlight in our paper:
- Low Precision at Realistic Noise Rates: While the method identifies nearly all corruptions, it also flags a large number of clean samples, especially at low noise levels.
- Weakness to Positional Corruptions: Due to CLIP's robustness to spatial variation, bounding boxes that include enough object-feature are still correctly mapped in the feature space and not detected as being corrupted.

## Citation
This work is currently under review. Please reach out before citing.
