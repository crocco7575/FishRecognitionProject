import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torchvision.models import efficientnet_b3
import pandas as pd
import numpy as np
import os
from PIL import Image
import logging

# Set up logging
logging.basicConfig(format='%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S', level=logging.INFO)

# Constants
BASIC_PATH = '../NEWDATASET/finalDataset'
TRAIN_FOLDER = os.path.join(BASIC_PATH, 'train')
VALID_FOLDER = os.path.join(BASIC_PATH, 'valid')
TEST_FOLDER = os.path.join(BASIC_PATH, 'test')

# Hyperparameters
IMAGE_SIZE = (512, 512)
BATCH_SIZE = 8
EPOCHS = 1
LR_STEP_SIZE = 15
LR = 1e-5
WEIGHT_DECAY = 1e-4
MODEL_NUM = 1
# Transform function
image_transformer = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Custom dataset class
class RockfishImageDataset(torch.utils.data.Dataset):
    def __init__(self, image_folder, labels, image_transformer):
        self.image_folder = image_folder
        self.labels = labels
        self.image_transformer = image_transformer
        self.images = [img for img in os.listdir(image_folder) if img.endswith('.jpg')]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_path = os.path.join(self.image_folder, self.images[index])
        image = Image.open(image_path).convert('RGB')
        image = self.image_transformer(image)
        
        label = torch.tensor(self.labels[index], dtype=torch.float32)
        
        return image, label

    def __repr__(self):
        return f"RockfishImageDataset(num_images={len(self.images)}, label_shape={self.labels.shape})"

# Custom model
class RockfishModel(nn.Module):
    def __init__(self, num_classes):
        super(RockfishModel, self).__init__()
        self.base_neuralnet = efficientnet_b3(weights='EfficientNet_B3_Weights.IMAGENET1K_V1')
        
        # Freeze base model layers
        for param in self.base_neuralnet.parameters():
            param.requires_grad = False
        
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

# Load and preprocess data
def load_data(folder):
    df = pd.read_excel(os.path.join(folder, 'image_labels.xlsx'))
    labels = df.iloc[:, 1:].replace({'X': 1, '': 0, np.nan: 0}).values.astype(np.float32)
    return labels

train_labels = load_data(TRAIN_FOLDER)
valid_labels = load_data(VALID_FOLDER)
test_labels = load_data(TEST_FOLDER)

print("Train labels sample:")
print(train_labels[:5])

# Create datasets and dataloaders
train_dataset = RockfishImageDataset(TRAIN_FOLDER, train_labels, image_transformer)
valid_dataset = RockfishImageDataset(VALID_FOLDER, valid_labels, image_transformer)
test_dataset = RockfishImageDataset(TEST_FOLDER, test_labels, image_transformer)

train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
valid_dataloader = torch.utils.data.DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Debugging information
print(f"Train dataset: {train_dataset}")
print(f"Valid dataset: {valid_dataset}")
print(f"Test dataset: {test_dataset}")

for i in range(3):
    image, label = train_dataset[i]
    print(f"Sample {i}:")
    print(f"  Image shape: {image.shape}, dtype: {image.dtype}")
    print(f"  Label shape: {label.shape}, dtype: {label.dtype}")
    print(f"  Label values: {label}")
    print()

print(f"Train labels shape: {train_labels.shape}")
print(f"Valid labels shape: {valid_labels.shape}")
print(f"Test labels shape: {test_labels.shape}")

# Initialize model, optimizer, and loss function
model = RockfishModel(num_classes=train_labels.shape[1])
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=LR_STEP_SIZE)
loss_function = nn.BCEWithLogitsLoss()

# Training loop
logging.info("Starting training...")
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    for step, (inputs, labels) in enumerate(train_dataloader, 1):
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = loss_function(outputs, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        if step % 10 == 0:  # Log every 10 steps
            logging.info(f"Epoch: {epoch+1}/{EPOCHS}, Step: {step}/{len(train_dataloader)}, Training Loss: {loss.item():.3f}")
    
    avg_train_loss = train_loss / len(train_dataloader)
    logging.info(f"Epoch: {epoch+1}/{EPOCHS}, Average Training Loss: {avg_train_loss:.3f}")
    
    # Validation
    model.eval()
    valid_loss = 0
    correct_predictions = 0
    total_predictions = 0
    with torch.no_grad():
        for inputs, labels in valid_dataloader:
            outputs = model(inputs)
            loss = loss_function(outputs, labels)
            valid_loss += loss.item()
            predicted = (outputs > 0).float()  # Threshold at 0 for sigmoid activation
            correct_predictions += (predicted == labels).sum().item()
            total_predictions += labels.numel()
    
    avg_valid_loss = valid_loss / len(valid_dataloader)
    accuracy = correct_predictions / total_predictions
    logging.info(f"Epoch: {epoch+1}/{EPOCHS}, Validation Loss: {avg_valid_loss:.3f}, Accuracy: {accuracy:.3f}")
    
    scheduler.step()

logging.info("Training complete.")

# Save the model
torch.save(model.state_dict(), f'../models/trained_rockfish_model_{MODEL_NUM}.pth')
logging.info(f"Model saved as trained_rockfish_model_{MODEL_NUM}.pth")

# Test the model
model.eval()
test_loss = 0
correct_predictions = 0
total_predictions = 0
with torch.no_grad():
    for inputs, labels in test_dataloader:
        outputs = model(inputs)
        loss = loss_function(outputs, labels)
        test_loss += loss.item()
        predicted = (outputs > 0).float()  # Threshold at 0 for sigmoid activation
        correct_predictions += (predicted == labels).sum().item()
        total_predictions += labels.numel()

avg_test_loss = test_loss / len(test_dataloader)
test_accuracy = correct_predictions / total_predictions
logging.info(f"Test Loss: {avg_test_loss:.3f}, Test Accuracy: {test_accuracy:.3f}")