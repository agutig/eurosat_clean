import os
import shutil
import random
import numpy as np
from PIL import Image, ImageOps, ImageEnhance
from sklearn.model_selection import train_test_split

# Rutas base
original_dataset_dir = "EuroSAT/2750"  # Cambia por tu ruta original
augmented_dataset_dir = "EuroSAT_Augmented"  # Ruta para guardar el nuevo dataset

# Parámetros
augmentation_rounds = 3  # Número de rondas de augmentación
validation_split = 0.15  # Proporción para validación
test_split = 0.15  # Proporción para test

# Transformaciones de augmentación
def random_horizontal_flip(image):
    """Volteo horizontal aleatorio."""
    if random.random() > 0.5:
        return ImageOps.mirror(image)
    return image

def random_vertical_flip(image):
    """Volteo vertical aleatorio."""
    if random.random() > 0.5:
        return ImageOps.flip(image)
    return image

def random_rotation(image, max_angle=30):
    """Rotación aleatoria dentro del rango ±max_angle."""
    angle = random.uniform(-max_angle, max_angle)
    return image.rotate(angle)

def random_color_jitter(image, brightness=0.2, contrast=0.2, saturation=0.2):
    """Ajuste aleatorio de brillo, contraste y saturación."""
    # Brillo
    enhancer = ImageEnhance.Brightness(image)
    image = enhancer.enhance(1 + random.uniform(-brightness, brightness))
    # Contraste
    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(1 + random.uniform(-contrast, contrast))
    # Saturación
    enhancer = ImageEnhance.Color(image)
    image = enhancer.enhance(1 + random.uniform(-saturation, saturation))
    return image

def add_salt_and_pepper_noise(image, snr):
    """Añade ruido sal y pimienta a una imagen PIL según un SNR dado."""
    np_img = np.array(image)
    height, width, channels = np_img.shape
    total_pixels = height * width
    noise_pixels = int(total_pixels * (1 - snr / 10))  # Convertir SNR (1-10) a proporción

    for _ in range(noise_pixels // 2):
        # Coordenadas para sal (blanco)
        x = random.randint(0, height - 1)
        y = random.randint(0, width - 1)
        np_img[x, y, :] = 255

        # Coordenadas para pimienta (negro)
        x = random.randint(0, height - 1)
        y = random.randint(0, width - 1)
        np_img[x, y, :] = 0

    return Image.fromarray(np_img)

def apply_augmentations(image):
    """Aplica las transformaciones de augmentación a una imagen."""
    image = random_horizontal_flip(image)
    image = random_vertical_flip(image)
    image = random_rotation(image)
    image = random_color_jitter(image)
    #snr = random.uniform(1, 15)  # SNR aleatorio entre 1 y 10
    #image = add_salt_and_pepper_noise(image, snr)
    return image

# Dividir el dataset
def split_dataset(dataset_dir, test_split, validation_split):
    """Divide las imágenes en train, test y validación."""
    images = []
    labels = []

    for class_name in os.listdir(dataset_dir):
        class_path = os.path.join(dataset_dir, class_name)
        if not os.path.isdir(class_path):
            continue

        for image_name in os.listdir(class_path):
            images.append(os.path.join(class_path, image_name))
            labels.append(class_name)

    # División en train y test
    train_images, test_images, train_labels, test_labels = train_test_split(
        images, labels, test_size=test_split, stratify=labels, random_state=42
    )

    # División en validación a partir de train
    train_images, val_images, train_labels, val_labels = train_test_split(
        train_images, train_labels, test_size=validation_split / (1 - test_split), stratify=train_labels, random_state=42
    )

    return (train_images, train_labels), (val_images, val_labels), (test_images, test_labels)

# Copiar imágenes a los directorios correspondientes
def copy_images(images, labels, save_dir):
    """Copia las imágenes a carpetas organizadas por clases."""
    for img_path, label in zip(images, labels):
        class_dir = os.path.join(save_dir, label)
        os.makedirs(class_dir, exist_ok=True)
        shutil.copy(img_path, class_dir)

# Aplicar augmentaciones y guardar imágenes aumentadas
def augment_train_images(save_dir, augmentation_rounds):
    """Aplica augmentaciones en rondas al conjunto de entrenamiento."""
    classes = os.listdir(save_dir)
    for round_num in range(1, augmentation_rounds + 1):
        print(f"\nIniciando ronda de augmentación {round_num}...")
        for class_name in classes:
            class_dir = os.path.join(save_dir, class_name)
            image_names = [img for img in os.listdir(class_dir) if not img.startswith("aug_")]
            total_images = len(image_names)
            print(f"  - Clase '{class_name}': {total_images} imágenes originales.")

            for idx, image_name in enumerate(image_names, 1):
                img_path = os.path.join(class_dir, image_name)
                try:
                    image = Image.open(img_path).convert("RGB")
                    augmented_image = apply_augmentations(image)
                    augmented_image_name = f"aug_r{round_num}_{image_name}"
                    augmented_image.save(os.path.join(class_dir, augmented_image_name))
                except Exception as e:
                    print(f"    Error al procesar {image_name}: {e}")
                
                if idx % 100 == 0 or idx == total_images:
                    print(f"    Procesadas {idx}/{total_images} imágenes de la clase '{class_name}'.")

    print("\nRondas de augmentación completadas.")

# Contar imágenes en cada conjunto
def count_images(directory):
    """Cuenta el número de imágenes por clase en un directorio."""
    counts = {}
    for class_name in os.listdir(directory):
        class_path = os.path.join(directory, class_name)
        if not os.path.isdir(class_path):
            continue
        counts[class_name] = len([img for img in os.listdir(class_path) if os.path.isfile(os.path.join(class_path, img))])
    return counts

# Ejecutar el procesamiento completo
def process_dataset_with_rounds(original_dataset_dir, augmented_dataset_dir, augmentation_rounds, test_split, validation_split):
    # Crear directorios de train, val y test
    train_dir = os.path.join(augmented_dataset_dir, "train")
    val_dir = os.path.join(augmented_dataset_dir, "val")
    test_dir = os.path.join(augmented_dataset_dir, "test")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    print("Dividiendo el dataset en train, val y test...")
    (train_images, train_labels), (val_images, val_labels), (test_images, test_labels) = split_dataset(
        original_dataset_dir, test_split, validation_split
    )

    print("Copiando imágenes al directorio de entrenamiento...")
    copy_images(train_images, train_labels, train_dir)
    print("Copiando imágenes al directorio de validación...")
    copy_images(val_images, val_labels, val_dir)
    print("Copiando imágenes al directorio de test...")
    copy_images(test_images, test_labels, test_dir)

    print("\nAplicando augmentaciones al conjunto de entrenamiento...")
    augment_train_images(train_dir, augmentation_rounds)

    # Contar imágenes en cada conjunto
    print("\nContando imágenes en cada conjunto:")
    train_counts = count_images(train_dir)
    val_counts = count_images(val_dir)
    test_counts = count_images(test_dir)

    # Resumen final
    print("\nResumen final:")
    print(f"  - Training samples:")
    print(f"    * Imágenes originales: {sum(train_counts.values())}")
    print(f"    * Imágenes aumentadas: {sum(train_counts.values()) * (augmentation_rounds)}")
    print(f"  - Validation samples:")
    print(f"    * Imágenes originales: {sum(val_counts.values())}")
    print(f"    * Imágenes nuevas: 0 (sin augmentaciones en validación)")
    print(f"  - Test samples:")
    print(f"    * Imágenes originales: {sum(test_counts.values())}")
    print(f"    * Imágenes nuevas: 0 (sin augmentaciones en test)")
# Parámetros de ejecución
augmentation_rounds = 10  # Número de rondas de augmentación
dataset_dir = original_dataset_dir
save_dir = augmented_dataset_dir
test_split = 0.15
validation_split = 0.15

# Ejecutar el procesamiento
process_dataset_with_rounds(dataset_dir, save_dir, augmentation_rounds, test_split, validation_split)
