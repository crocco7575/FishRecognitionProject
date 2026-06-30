import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils
import torch.utils.data
from torchvision import transforms
from torchvision.models import efficientnet_b7
import pandas as pd
import numpy as np
import os
from PIL import Image
import logging

#setting up logging config
logging.basicConfig(format='%(asctime)s --> %(message)s', datefmt='%Y-%m-%d %H:%M:%S', level= logging.INFO)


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

image_transformer = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class CustomRockfishImageDataset(torch.utils.data.Dataset):
    def __init__(self, image_folder, labels, image_transformer):
        self.image_folder = image_folder
        self.labels = labels
        self.image_transformer = image_transformer
        self.images = [img for img in os.listdir(image_folder) if img.endswith('.jpg')]
    def __len__(self):
        return len(self.images)
    def __getitem__(self, index):
        image_path = os.path.join(self.image_folder, self.images[index])
        image = Image.open(image_path).convert('JPG')
        image = self.image_transformer(image)
        label = torch.tensor(self.labels[index])
        return image, label
    def __repr__(self) -> str:
        return f"RockfishImageDataset(num_images={len(self.images)}, label_shape={self.labels.shape})"
    
class RockfishModel(nn.Module):
    def __init__(self, num_classes):
        super.__init__()
        self.base_neuralnet = efficientnet_b7(weights= "EfficientNet_B7_Weights.IMAGENET1K_V1")

        #freezing base model layers, in prep for additional neural net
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
def load_data(folder):
    df = pd.read_excel(os.path.join(folder, 'image_labels.xlsx'))
    # selecting all rows, all columns besides the first one. Then replaces Xs with ones and ''/NaN with 0. Lastly, converts the values to float32 type
    labels = df.iloc[:, 1:].replace({'X':1, '': 0, np.nan: 0}).values.astype(np.float32)
    return labels
#getting labels from train, test, and valid excels
train_labels = load_data(TRAIN_FOLDER)
valid_labels = load_data(VALID_FOLDER)
test_labels = load_data(TEST_FOLDER)

print("Test labels sample:")
print(train_labels[:5])

train_dataset = CustomRockfishImageDataset(TRAIN_FOLDER, train_labels, image_transformer)
valid_dataset = CustomRockfishImageDataset(VALID_FOLDER, valid_labels, image_transformer)
test_dataset = CustomRockfishImageDataset(TEST_FOLDER, test_labels, image_transformer)


train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
valid_dataloader = torch.utils.data.DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
#Number of classes = number of columns (1 per type of rockfish)

model = RockfishModel(num_classes=train_labels.shape[1])
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.StepLR(optimizer=optimizer, step_size=LR_STEP_SIZE)
loss_fn = nn.BCEWithLogitsLoss()
#Training loop
logging.info("Starting Training")

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    for step, (inputs, labels) in enumerate(train_dataloader, 1):
        #zero the gradients
        optimizer.zero_grad()
        # perform the forward pass through the model
        outputs = model(inputs)
        #calculate loss
        loss = loss_fn(outputs, labels)
        #perform back propagation
        '''
        Backpropagation uses the computed loss to determine how each parameter contributed to the error.
        It calculates partial derivatives of the loss with respect to each parameter, moving backwards through the network.
        '''
        loss.backward()
        #update the gradients using the back propagation
        optimizer.step()
        train_loss+=loss.item()
        if step % 10 ==0:
            logging.info(f"Epoch: {epoch+1}/{EPOCHS}, Step: {step}/{len(train_dataloader)}, Training Loss: {loss.item():.3f}")
    average_train_loss = train_loss / len(train_dataloader)
    logging.info(f"Done with Epoch: {epoch+1}/{EPOCHS}, Average Training Loss: {average_train_loss:.3f} ")

    #Validation

    model.eval()
    valid_loss = 0
    correct_predictions = 0
    total_predictions = 0
    with torch.no_grad():
        for inputs, labels in valid_dataloader:
            outputs = model(inputs)
            loss = loss_fn(outputs, labels)
            valid_loss+=loss.item()
            predicted = (outputs>0).float() 
    