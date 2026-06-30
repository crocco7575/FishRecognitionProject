import cv2
import imgaug as ia
from imgaug import augmenters as iaa
import os
# Load the original image
#img = cv2.imread('../NEWDATASET/raw_web_images/yelloweye/yelloweye5.jpg')
old_path = '../NEWDATASET/raw_web_images/'
new_path = '../NEWDATASET/augmented_web_images/'
folders = ['china', 'copper', 'quillback', 'silvergray', 'tiger', 'yelloweye']
# Define the standard image size (adjust these values as needed)
std_width = 512
std_height = 512

# Define the augmentation sequence
seq = iaa.Sequential([
    iaa.Fliplr(0.5),  # horizontal flip
    iaa.Affine(
        scale={"x": (0.8, 1.2), "y": (0.8, 1.2)},
        translate_percent={"x": (-0.2, 0.2), "y": (-0.2, 0.2)},
        rotate=(-25, 25),
        shear=(-8, 8)
    ),
    iaa.GaussianBlur(sigma=(0, 3.0)),  # blur
    iaa.Dropout((0, 0.1)),  # dropout
], random_order=True)

# Generate 100 augmented images



for folder in folders:
    folder_path = os.path.join(old_path, folder)
    new_folder_path = os.path.join(new_path, folder)
    try:
        os.makedirs(new_folder_path, exist_ok=True)
    except OSError:
        print(f"Error creating folder {folder}")

    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)
        augmented_imgs = []

        # Check if file is an image
        if not file.endswith(('.jpg', '.png', '.jpeg', '.bmp')):
            continue

        img = cv2.imread(file_path)

        # Check if image is loaded correctly
        if img is None:
            print(f"Error loading image: {file_path}")
            continue

        for i in range(100):  # 100 iterations for each image
            img = cv2.imread(file_path)
            augmented_img = seq.augment_image(img)
            resized_img = cv2.resize(augmented_img, (std_width, std_height))
            augmented_imgs.append(resized_img)

        # Save augmented images
        for i, augmented_img in enumerate(augmented_imgs):
            cv2.imwrite(os.path.join(new_folder_path, f"augmented_{file[:-4]}_{i}.jpg"), augmented_img)

    print(f"Done with {folder}...")
