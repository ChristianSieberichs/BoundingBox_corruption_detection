import clip
import torch
import logging

from torchvision import transforms
from utils._logging import start_logging, log_without_format, exception_handler


def load_featureextractor(setting):
    log_without_format("load feature extractor")

    if setting['feature_extractor'] == "CLIP":
        return CLIP(setting['device'])
    else:
        print("No feature extractor_name was set")
        print("setting['feature_extractor']: ",setting['feature_extractor'] )
        logging.info('No feature extractor was set - program ended early')
        exit()

class CLIP():
    def __init__(self, device, image_size=(224,224)):
        self.device = device

        self.model, self.preprocess = clip.load("ViT-B/32", device=device)
        self.model.eval()

        #transofrmation of bounding box data given in plt.imread
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(image_size),
            transforms.ToTensor()
        ])

    def transform_bbox(self, bbox):
        #transformation of bounding box data given in plt.imread into a torch tensor of correct size
        return self.transform(bbox)

    def process_image(self, bbox):
        image_pil = transforms.ToPILImage()(bbox)  # Convert tensor to PIL Image
        image_preprocessed = self.preprocess(image_pil).unsqueeze(0).to(self.device)

        # Extract features using CLIP
        with torch.no_grad():
            feature = self.model.encode_image(image_preprocessed).squeeze().cpu()  # Get image features

        return feature