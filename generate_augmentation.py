import os
import shutil
import random
import numpy as np
from PIL import Image, ImageOps, ImageEnhance
from sklearn.model_selection import train_test_split

# Augmentation transformations
def random_horizontal_flip(image):
    """Random horizontal flip."""
    if random.random() > 0.5:
        return ImageOps.mirror(image)
    return image

def random_vertical_flip(image):
    """Random vertical flip."""
    if random.random() > 0.5:
        return ImageOps.flip(image)
    return image

def random_rotation(image, max_angle=30):
    """Random rotation within the range ±max_angle."""
    angle = random.uniform(-max_angle, max_angle)
    return image.rotate(angle)

def random_color_jitter(image, brightness=0.2, contrast=0.2, saturation=0.2):
    """Random adjustment of brightness, contrast, and saturation."""
    # Brightness
    enhancer = ImageEnhance.Brightness(image)
    image = enhancer.enhance(1 + random.uniform(-brightness, brightness))
    # Contrast
    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(1 + random.uniform(-contrast, contrast))
    # Saturation
    enhancer = ImageEnhance.Color(image)
    image = enhancer.enhance(1 + random.uniform(-saturation, saturation))
    return image

def apply_augmentations(image):
    """Applies augmentation transformations to an image."""
    image = random_horizontal_flip(image)
    image = random_vertical_flip(image)
    image = random_rotation(image)
    image = random_color_jitter(image)
    return image


# Divide the dataset
def split_dataset(dataset_dir, test_split, validation_split):
    images = []
    labels = []

    for class_name in os.listdir(dataset_dir):
        class_path = os.path.join(dataset_dir, class_name)
        if not os.path.isdir(class_path):
            continue

        for image_name in os.listdir(class_path):
            images.append(os.path.join(class_path, image_name))
            labels.append(class_name)

    train_images, test_images, train_labels, test_labels = train_test_split(
        images, labels, test_size=test_split, stratify=labels, random_state=42
    )

    train_images, val_images, train_labels, val_labels = train_test_split(
        train_images, train_labels, test_size=validation_split / (1 - test_split), stratify=train_labels, random_state=42
    )

    return (train_images, train_labels), (val_images, val_labels), (test_images, test_labels)


def copy_images(images, labels, save_dir):
    for img_path, label in zip(images, labels):
        class_dir = os.path.join(save_dir, label)
        os.makedirs(class_dir, exist_ok=True)
        shutil.copy(img_path, class_dir)


# Apply augmentations and save augmented images
def augment_train_images(save_dir, augmentation_rounds):
    """Applies augmentations in rounds to the training set."""
    classes = os.listdir(save_dir)
    for round_num in range(1, augmentation_rounds + 1):
        print(f"\nStarting augmentation round {round_num}...")
        for class_name in classes:
            class_dir = os.path.join(save_dir, class_name)
            image_names = [img for img in os.listdir(class_dir) if not img.startswith("aug_")]
            total_images = len(image_names)
            print(f"  - Class '{class_name}': {total_images} original images.")

            for idx, image_name in enumerate(image_names, 1):
                img_path = os.path.join(class_dir, image_name)
                try:
                    image = Image.open(img_path).convert("RGB")
                    augmented_image = apply_augmentations(image)
                    augmented_image_name = f"aug_r{round_num}_{image_name}"
                    augmented_image.save(os.path.join(class_dir, augmented_image_name))
                except Exception as e:
                    print(f"    Error processing {image_name}: {e}")
                
                if idx % 100 == 0 or idx == total_images:
                    print(f"    Processed {idx}/{total_images} images for class '{class_name}'.")

    print("\nAugmentation rounds completed.")


def count_images(directory):
    counts = {}
    for class_name in os.listdir(directory):
        class_path = os.path.join(directory, class_name)
        if not os.path.isdir(class_path):
            continue
        counts[class_name] = len([img for img in os.listdir(class_path) if os.path.isfile(os.path.join(class_path, img))])
    return counts

# Run the complete processing
def process_dataset_with_rounds(original_dataset_dir, augmented_dataset_dir, augmentation_rounds, test_split, validation_split):
    # Create train, val, and test directories
    train_dir = os.path.join(augmented_dataset_dir, "train")
    val_dir = os.path.join(augmented_dataset_dir, "val")
    test_dir = os.path.join(augmented_dataset_dir, "test")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    print("Splitting the dataset into train, val, and test...")
    (train_images, train_labels), (val_images, val_labels), (test_images, test_labels) = split_dataset(
        original_dataset_dir, test_split, validation_split
    )

    print("Copying images to the training directory...")
    copy_images(train_images, train_labels, train_dir)
    print("Copying images to the validation directory...")
    copy_images(val_images, val_labels, val_dir)
    print("Copying images to the test directory...")
    copy_images(test_images, test_labels, test_dir)

    print("\nApplying augmentations to the training set...")
    augment_train_images(train_dir, augmentation_rounds)

    # Count images in each set
    print("\nCounting images in each set:")
    train_counts = count_images(train_dir)
    val_counts = count_images(val_dir)
    test_counts = count_images(test_dir)

    # Final summary
    print("\nFinal summary:")
    print(f"  - Training samples:")
    print(f"    * Original images: {sum(train_counts.values())}")
    print(f"    * Augmented images: {sum(train_counts.values()) * (augmentation_rounds)}")
    print(f"  - Validation samples:")
    print(f"    * Original images: {sum(val_counts.values())}")
    print(f"    * New images: 0 (no augmentations for validation)")
    print(f"  - Test samples:")
    print(f"    * Original images: {sum(test_counts.values())}")
    print(f"    * New images: 0 (no augmentations for test)")

# Execution parameters
original_dataset_dir = "EuroSAT/2750" 
augmented_dataset_dir = "EuroSAT_Augmented"  
augmentation_rounds = 10  # Number of augmentation rounds
dataset_dir = original_dataset_dir
save_dir = augmented_dataset_dir
test_split = 0.15
validation_split = 0.15

# Run the processing
process_dataset_with_rounds(dataset_dir, save_dir, augmentation_rounds, test_split, validation_split)

