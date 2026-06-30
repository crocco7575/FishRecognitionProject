#imports
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils
import torch.utils.data
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b3
import pandas as pd
import os
from PIL import Image
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
import logging

#set up logging
logging.basicConfig(format='%(asctime)s - %(message)s', datefmt= '%Y-%m-%d %H:%M:%S', level=logging.INFO)

#defining the dataset folders
BASIC_PATH = '../rockfish_dataset'
TRAIN_FOLDER = os.path.join(BASIC_PATH, 'train')
VALID_FOLDER = os.path.join(BASIC_PATH, 'valid')
TEST_FOLDER = os.path.join(BASIC_PATH, 'test')

#defining hyperparams and image size constant
IMAGE_SIZE = (416,416)
BATCH_SIZE = 24
EPOCHS = 100
LR_STEP_SIZE = 5
LR = 1e-5
WEIGHT_DECAY = 1e-4
MODEL_NUM = 1

#defining transform function for images: resizes them, converts them to tensors, and normalizes them
image_transformer = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    # what does this mean? why use those numbers
    #numbers are for RGB calculated across image net dataset
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
#gathering annotation CSVs --> storing in panda dataframes
train_df = pd.read_csv(os.path.join(TRAIN_FOLDER, 'train.csv'))
valid_df = pd.read_csv(os.path.join(VALID_FOLDER, 'valid.csv'))
test_df = pd.read_csv(os.path.join(TEST_FOLDER, 'test.csv'))

#gets rid of filename column, converts the df to a numpy version
train_labels = train_df.drop('filename', axis=1).values
valid_labels = valid_df.drop('filename', axis=1).values
test_labels = test_df.drop('filename', axis=1).values

#class to handle the multi-class dataset setup we have right now --> csv for label, folder for image

class RockfishImageDataset(torch.utils.data.Dataset):
    def __init__(self, image_folder, labels, image_transformer):
        self.image_folder = image_folder
        self.labels = labels
        self.image_transformer = image_transformer
        #SIMPLIFY: images are grabbed from the specified folder, only if they end in jpg... the result is a list of images
        self.images = [os.path.join(image_folder, img) for img in os.listdir(image_folder) if img.endswith('.jpg')]
    def __len__(self):
        return len(self.images)
    def __getitem__(self, index):
        image_path = self.images[index]
        image = Image.open(image_path)
        image = self.image_transformer(image)
        label = self.labels[index]
        return image, label
    
# creating custom datasets using the RockfishImageDataset class
train_dataset = RockfishImageDataset(TRAIN_FOLDER, train_labels, image_transformer)
valid_dataset = RockfishImageDataset(VALID_FOLDER, valid_labels, image_transformer)
test_dataset = RockfishImageDataset(TEST_FOLDER, test_labels, image_transformer)

train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
valid_dataloader = torch.utils.data.DataLoader(valid_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=True)

# creating custom model --> an efficientnetB3 model followed by a sequence of  a Linear layer, relu, dropout, and another linear layer for classification

class RockfishModel(nn.Module):
    def __init__(self, num_classes):
        super(RockfishModel, self).__init__()
        self.base_neuralnet = efficientnet_b3(weights = 'EfficientNet_B3_Weights.IMAGENET1K_V1')
        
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
        x = self.base_neuralnet(x)
        return x
# initializing our model, setting the number of classes
model = RockfishModel(num_classes=train_labels.shape[1])

#initializing our scheduler, optimizer, and loss calculation function
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = StepLR(optimizer, step_size=LR_STEP_SIZE)
loss_function = nn.CrossEntropyLoss()

#base training loop. Displays epoch, step, and loss for each step. Evaluates after each epoch to give accuracy
logging.info("All data loaded and everything initialized.")
logging.info("Training!!")

for epoch in range(EPOCHS):
    #model in train model
    model.train()
    step = 0
    for batch in train_dataloader:
        inputs, labels = batch
        #Resets the gradients
        optimizer.zero_grad()
        #get outputs in model given inputs
        outputs = model(inputs)
        #calculating loss
        loss = loss_function(outputs, labels.float())
        #calculating gradient descent
        loss.backward()
        #updating params using the calculations
        optimizer.step()
        logging.info(f"Epoch: {epoch+1}, Step: {step+1}/{len(train_dataloader)}, Training Loss = {loss.item():.3f}")
        step +=1
    #model in eval mode
    model.eval()
    #evaluation loop. Calculates accuracy. Triggered after each epoch
    with torch.no_grad():
        valid_loss = 0
        num_correct = 0
        step = 0
        for batch in test_dataloader:
            inputs, labels = batch
            outputs = model(inputs)
            loss = loss_function(outputs, labels.float())
            valid_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            #These lines are complex. The first one gathers the index of the max value in label tensors
            true_labels = torch.argmax(labels, dim=1)
            # The second line creates a tensor of Trues and Falses, matching the predicted and true labels together
            correct_mask = (predicted == true_labels)
            #This sums up the amount of "Trues", makes it a integer and adds it to num_correct
            num_correct += correct_mask.sum().item()
            logging.info(f"Step {step+1} / {len(test_dataloader)} Test Loss: {loss.item():.3f}")
            step += 1
        accuracy = num_correct / len(test_dataset)
        logging.info(f"Test Accuracy: {accuracy:.2f}")
logging.info("Training Complete.")
# saving model

torch.save(model.state_dict(), f'../models/trained_rockfish_model_{MODEL_NUM}')
logging.info("Saved model successfully.")




