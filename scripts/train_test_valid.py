import os
import pandas as pd
from sklearn.model_selection import train_test_split
import shutil

# Constants
final_dataset_path = '../NEWDATASET/finalDataset/'
folder_names = ['train', 'test', 'valid']

# Load Excel spreadsheet
df = pd.read_excel(os.path.join(final_dataset_path, 'image_labels.xlsx'))

# Scramble rows
df = df.sample(frac=1).reset_index(drop=True)

# Split data into train, test, and valid sets
train_df, remaining_df = train_test_split(df, test_size=0.4, random_state=42)
test_df, valid_df = train_test_split(remaining_df, test_size=0.5, random_state=42)

# Create folders
for folder in folder_names:
    os.makedirs(os.path.join(final_dataset_path, folder), exist_ok=True)

# Move images with existence check
def move_images(df, folder):
    for index, row in df.iterrows():
        src = os.path.join(final_dataset_path, row['Images'])
        dst = os.path.join(final_dataset_path, folder, row['Images'])
        if os.path.exists(src):
            shutil.move(src, dst)
        else:
            print(f"File not found: {src}")

move_images(train_df, 'train')
move_images(test_df, 'test')
move_images(valid_df, 'valid')

# Save Excel spreadsheets for each set
train_df.to_excel(os.path.join(final_dataset_path, 'train', 'image_labels.xlsx'), index=False)
test_df.to_excel(os.path.join(final_dataset_path, 'test', 'image_labels.xlsx'), index=False)
valid_df.to_excel(os.path.join(final_dataset_path, 'valid', 'image_labels.xlsx'), index=False)

print("Data scrambled and split into train, test, and valid sets.")