import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import pandas as pd
import os

class RockfishModel(nn.Module):
    def __init__(self, num_classes):
        super(RockfishModel, self).__init__()
        self.base_neuralnet = models.efficientnet_b3(weights='EfficientNet_B3_Weights.IMAGENET1K_V1')
        
        self.base_neuralnet.classifier = nn.Sequential(
            nn.Linear(1536, 512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.base_neuralnet(x)

# Constants
IMAGE_SIZE = (512, 512)
BASIC_PATH = '../NEWDATASET/finalDataset'
TEST_FOLDER = os.path.join(BASIC_PATH, 'test')

# Load labels
def load_labels():
    df = pd.read_excel(os.path.join(TEST_FOLDER, 'image_labels.xlsx'))
    return df.columns[1:].tolist()

# Create an instance of the model
labels = load_labels()
num_classes = len(labels)
model = RockfishModel(num_classes)

# Load the state dictionary
model_state_dict = torch.load('../models/trained_rockfish_model_1.pth', map_location=torch.device('cpu'))

# Load the state dictionary into the model
model.load_state_dict(model_state_dict)

# Set the model to evaluation mode
model.eval()

# Define a function to preprocess the input image
def preprocess_image(image_path):
    try:
        transform = transforms.Compose([
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        image = Image.open(image_path).convert('RGB')
        image = transform(image)
        return image.unsqueeze(0)
    except Exception as e:
        print(f"Error opening image file: {e}")
        return None

# Define a function to make predictions
def make_prediction(image_path):
    image = preprocess_image(image_path)
    if image is None:
        return None
    with torch.no_grad():
        output = model(image)
    probabilities = torch.sigmoid(output)
    return probabilities

# Define a function to display the prediction
def display_prediction(image_path):
    prediction = make_prediction(image_path)
    if prediction is None:
        print("Error making prediction")
        return
    prediction = prediction.squeeze()
    
    # Sort predictions by confidence
    sorted_indices = torch.argsort(prediction, descending=True)
    
    print(f"Predictions for {image_path}:")
    for i, idx in enumerate(sorted_indices):
        label = labels[idx]
        confidence = prediction[idx].item()
        print(f"{i+1}. {label} - Confidence: {confidence:.2%}")

# Test the inference function
if __name__ == "__main__":
    image_path = '../test_images/quillback_rockfish.jpg'
    display_prediction(image_path)