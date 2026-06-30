import os
import shutil
import pandas as pd

# Constants
augmented_path = '../NEWDATASET/augmented_web_images/'
final_dataset_path = '../NEWDATASET/finalDataset/'
folder_names = ['china', 'copper', 'quillback', 'silvergray', 'tiger', 'yelloweye']

# Create final dataset folder

# Initialize Excel spreadsheet data
data = {'Images': []}
for folder in folder_names:
    data[folder] = []

# Iterate through augmented images
for folder in folder_names:
    folder_path = os.path.join(augmented_path, folder)
    for file in os.listdir(folder_path):
        # Copy image to final dataset folder
        src = os.path.join(folder_path, file)
        dst = os.path.join(final_dataset_path, file)
        shutil.copy(src, dst)

        # Add image data to Excel spreadsheet
        data['Images'].append(file)
        for f in folder_names:
            if f == folder:
                data[f].append('X')  # Mark corresponding fish type
            else:
                data[f].append('')

# Create Excel spreadsheet
df = pd.DataFrame(data)
df.to_excel(os.path.join(final_dataset_path, 'image_labels.xlsx'), index=False)

print("Augmented images organized and Excel spreadsheet created.")