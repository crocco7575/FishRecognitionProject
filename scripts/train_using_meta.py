import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b3
import pandas as pd
import os
from PIL import Image
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR


# Set up logging
import logging
logging.basicConfig(format='%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S', level=logging.INFO)

# Define constants
DATA_FOLDER = '../rockfish_dataset'
TRAIN_FOLDER = os.path.join(DATA_FOLDER, 'train')
VALID_FOLDER = os.path.join(DATA_FOLDER, 'valid')
TEST_FOLDER = os.path.join(DATA_FOLDER, 'test')
IMAGE_SIZE = (416, 416)
BATCH_SIZE = 10
EPOCHS = 2

# Load data
print("Loading Data...")
transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

train_df = pd.read_csv(os.path.join(TRAIN_FOLDER, 'train.csv'))
valid_df = pd.read_csv(os.path.join(VALID_FOLDER, 'valid.csv'))
test_df = pd.read_csv(os.path.join(TEST_FOLDER, 'test.csv'))

train_labels = train_df.drop('filename', axis=1).values
valid_labels = valid_df.drop('filename', axis=1).values
test_labels = test_df.drop('filename', axis=1).values
print("Done!")
# Define custom dataset class to handle multi-label classification
class RockfishDataset(torch.utils.data.Dataset):
    def __init__(self, image_folder, labels, transform):
        self.image_folder = image_folder
        self.labels = labels
        self.transform = transform
        self.images = [os.path.join(image_folder, img) for img in os.listdir(image_folder) if img.endswith('.jpg')]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_path = self.images[index]
        image = Image.open(image_path)
        image = self.transform(image)
        label = self.labels[index]
        return image, label

# Create custom datasets
train_custom_dataset = RockfishDataset(TRAIN_FOLDER, train_labels, transform)
valid_custom_dataset = RockfishDataset(VALID_FOLDER, valid_labels, transform)
test_custom_dataset = RockfishDataset(TEST_FOLDER, test_labels, transform)

# Create custom data loaders
train_custom_loader = torch.utils.data.DataLoader(train_custom_dataset, batch_size=BATCH_SIZE, shuffle=True)
valid_custom_loader = torch.utils.data.DataLoader(valid_custom_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_custom_loader = torch.utils.data.DataLoader(test_custom_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Define model
class RockfishModel(nn.Module):
    def __init__(self, num_classes):
        super(RockfishModel, self).__init__()
        self.base_model = efficientnet_b3(weights='EfficientNet_B3_Weights.IMAGENET1K_V1')
        self.base_model.classifier = nn.Sequential(
            nn.Linear(1536, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.base_model(x)
        return x
print("initializing model...")
# Initialize model, optimizer, and loss function
model = RockfishModel(num_classes=train_labels.shape[1])
optimizer = optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.BCEWithLogitsLoss()
print("Done!")
# Train model
print("Training!!")
# Train model
# Define the optimizer and scheduler
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = StepLR(optimizer, step_size=5, gamma=0.1)
# Train model
# Train model
for epoch in range(EPOCHS):
    model.train()
    step = 0
    for batch in train_custom_loader:
        inputs, labels = batch
        print(f"Inputs shape: {inputs.shape}")
        print(f"Labels shape: {labels.shape}")
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = loss_fn(outputs, labels.float())  # Pass one-hot encoded labels directly
        loss.backward()
        optimizer.step()
        logging.info(f'Epoch {epoch+1}, Step {step+1}/{len(train_custom_loader)}, Training Loss: {loss.item():.4f}')
        step += 1

    model.eval()
    with torch.no_grad():
        valid_loss = 0
        correct = 0
        step = 0
        for batch in valid_custom_loader:
            inputs, labels = batch
            # print(f"Inputs shape: {inputs.shape}")
            # print(f"Labels shape: {labels.shape}")
            outputs = model(inputs)
            loss = loss_fn(outputs, labels.float())  # Pass one-hot encoded labels directly
            valid_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == torch.argmax(labels, dim=1)).sum().item()  # Use argmax to compare predicted and actual labels
            logging.info(f'Epoch {epoch+1}, Step {step+1}/{len(valid_custom_loader)}, Validation Loss: {loss.item():.4f}')
            step += 1
        accuracy = correct / len(valid_custom_dataset)
        logging.info(f'Epoch {epoch+1}, Validation Accuracy: {accuracy:.2f}')

# Evaluate model on test set
model.eval()
with torch.no_grad():
    test_loss = 0
    correct = 0
    step = 0
    for batch in test_custom_loader:
        inputs, labels = batch
        print(f"Inputs shape: {inputs.shape}")
        print(f"Labels shape: {labels.shape}")
        outputs = model(inputs)
        loss = loss_fn(outputs, labels.float())  # Pass one-hot encoded labels directly
        test_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == torch.argmax(labels, dim=1)).sum().item()  # Use argmax to compare predicted and actual labels
        logging.info(f'Step {step+1}/{len(test_custom_loader)}, Test Loss: {loss.item():.4f}')
        step += 1
    accuracy = correct / len(test_custom_dataset)
    logging.info(f'Test Accuracy: {accuracy:.2f}')
# Save model
torch.save(model.state_dict(), '../models/my_model.pth')