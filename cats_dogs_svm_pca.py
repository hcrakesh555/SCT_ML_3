import os
import sys
import zipfile
import shutil
import requests
import io
import random
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

DATA_URL = "https://download.microsoft.com/download/3/E/1/3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip"
DOWNLOAD_PATH = Path("kagglecatsanddogs_5340.zip")
EXTRACT_DIR = Path("PetImages")
IMAGE_SIZE = (32, 32)
GRAYSCALE = True
MAX_PER_CLASS = 200
TEST_SIZE = 0.2
RANDOM_STATE = 42
PCA_COMPONENTS = 50
SVM_C = 0.5
SVM_KERNEL = "linear"
SMALL_DATASET = True
SMALL_PER_CLASS = 100

def download_dataset(url: str, target_path: Path, chunk_size=1024*1024):
    if target_path.exists():
        print(f"Dataset archive already exists at {target_path}. Skipping download.")
        return
    print(f"Downloading dataset from {url} ...")
    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        total = int(r.headers.get('content-length', 0))
        with open(target_path, "wb") as f:
            downloaded = 0
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = downloaded / total * 100
                        print(f"\rDownloaded {downloaded // (1024*1024)} MB ({pct:.1f}%)", end="")
    if total:
        print("\nDownload complete.")
    else:
        print("Download complete (size unknown).")

def create_small_dataset(root_dir: Path, n_per_class=50, image_size=(32,32), seed=42):
    random.seed(seed)
    root_dir.mkdir(parents=True, exist_ok=True)
    cat_dir = root_dir / "Cat"
    dog_dir = root_dir / "Dog"
    cat_dir.mkdir(parents=True, exist_ok=True)
    dog_dir.mkdir(parents=True, exist_ok=True)
    from PIL import ImageDraw
    for i in range(n_per_class):
        img = Image.new('RGB', image_size, (200, 200, 200))
        draw = ImageDraw.Draw(img)
        w, h = image_size
        cx, cy = w // 2, h // 2
        r = min(w, h) // 3
        draw.ellipse((cx-r, cy-r, cx+r, cy+r), fill=(150,150,150))
        ear_offset = r // 2
        draw.polygon([(cx-r, cy-r), (cx-r-ear_offset, cy-r-ear_offset), (cx-r+ear_offset, cy-r)], fill=(120,120,120))
        draw.polygon([(cx+r, cy-r), (cx+r+ear_offset, cy-r-ear_offset), (cx+r-ear_offset, cy-r)], fill=(120,120,120))
        img.save(cat_dir / f"cat_{i}.jpg", quality=85)
    for i in range(n_per_class):
        img = Image.new('RGB', image_size, (210, 180, 140))
        draw = ImageDraw.Draw(img)
        w, h = image_size
        cx, cy = w // 2, h // 2
        draw.rectangle((cx-1, cy-1, cx+1, cy+1), fill=(80,40,40))
        draw.rectangle((cx-2, cy-4, cx+2, cy-2), fill=(100,50,50))
        draw.rectangle((cx-5, cy-2, cx-3, cy+2), fill=(100,50,50))
        draw.rectangle((cx+3, cy-2, cx+5, cy+2), fill=(100,50,50))
        img.save(dog_dir / f"dog_{i}.jpg", quality=85)

def extract_zip(zip_path: Path, extract_to: Path):
    if extract_to.exists():
        print(f"Extraction target {extract_to} already exists. Skipping extraction.")
        return
    print(f"Extracting {zip_path} to {extract_to} ...")
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall()
    print("Extraction complete.")

def remove_corrupt_images(root_dir: Path):
    print("Checking for corrupt images and removing them...")
    removed = 0
    checked = 0
    for subdir in ("Cat", "Dog"):
        folder = root_dir / subdir
        if not folder.exists():
            continue
        for filepath in folder.iterdir():
            if not filepath.is_file():
                continue
            checked += 1
            try:
                if filepath.stat().st_size == 0:
                    filepath.unlink()
                    removed += 1
                    continue
                with Image.open(filepath) as img:
                    img.verify()
            except (UnidentifiedImageError, OSError, IOError):
                try:
                    filepath.unlink()
                    removed += 1
                except Exception:
                    pass
    print(f"Checked {checked} files, removed {removed} corrupt/invalid files.")

def load_image_paths(root_dir: Path, max_per_class=None):
    data = []
    for label_name, label in (("Cat", 0), ("Dog", 1)):
        folder = root_dir / label_name
        if not folder.exists():
            continue
        files = [p for p in folder.iterdir() if p.is_file()]
        if max_per_class is not None:
            files = files[:max_per_class]
        data.extend([(p, label) for p in files])
    random.shuffle(data)
    return data

def preprocess_image(path: Path, size=(64,64), grayscale=True):
    with Image.open(path) as img:
        if img.size[0] == 0 or img.size[1] == 0:
            raise ValueError("Image has zero width or height")
        if grayscale:
            img = img.convert("L")
        else:
            img = img.convert("RGB")
        if hasattr(Image, 'Resampling'):
            resample = Image.Resampling.BILINEAR
        else:
            resample = getattr(Image, 'BILINEAR', 1)
        img = img.resize(size, resample)
        arr = np.asarray(img, dtype=np.float32)
        arr = arr / 255.0
        return arr.flatten()

def main():
    if SMALL_DATASET:
        create_small_dataset(EXTRACT_DIR, n_per_class=min(SMALL_PER_CLASS, MAX_PER_CLASS), image_size=IMAGE_SIZE, seed=RANDOM_STATE)
    else:
        download_dataset(DATA_URL, DOWNLOAD_PATH)
        extract_zip(DOWNLOAD_PATH, EXTRACT_DIR)
        remove_corrupt_images(EXTRACT_DIR)
    print("Collecting image paths...")
    data = load_image_paths(EXTRACT_DIR, max_per_class=MAX_PER_CLASS)
    print(f"Found {len(data)} images after limiting per class (if applied).")
    if len(data) == 0:
        print("No images found - exiting.")
        sys.exit(1)
    labels_only = [label for (_, label) in data]
    print("Class distribution:", Counter(labels_only))
    print("Preprocessing images (resize, grayscale, normalize, flatten)...")
    X = []
    y = []
    failed = 0
    for path, label in data:
        try:
            vec = preprocess_image(path, size=IMAGE_SIZE, grayscale=GRAYSCALE)
            X.append(vec)
            y.append(label)
        except Exception as e:
            failed += 1
    if failed:
        print(f"Failed to preprocess {failed} images; continuing with {len(X)} samples.")
    if len(X) == 0:
        print("No images were successfully preprocessed. Exiting.")
        sys.exit(1)
    X = np.vstack(X)
    y = np.array(y)
    print("Data matrix shape:", X.shape)
    print("Splitting data into train/test...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print("Train shape:", X_train.shape, "Test shape:", X_test.shape)
    n_samples = X_train.shape[0]
    n_components = min(PCA_COMPONENTS, n_samples - 1) if n_samples > 1 else 1
    print(f"Applying PCA to reduce dimensions to {n_components} components...")
    pca = PCA(n_components=n_components, svd_solver="randomized", whiten=True, random_state=RANDOM_STATE)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)
    print("PCA explained variance ratio sum:", np.sum(pca.explained_variance_ratio_))
    print("Training SVM classifier (this may take time depending on data size)...")
    svm = SVC(C=SVM_C, kernel=SVM_KERNEL, probability=False, random_state=RANDOM_STATE)
    svm.fit(X_train_pca, y_train)
    print("Training complete.")
    print("Evaluating on test set...")
    y_pred = svm.predict(X_test_pca)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Cat", "Dog"]))
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:\n", cm)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Cat", "Dog"])
    fig_cm, ax_cm = plt.subplots(figsize=(5,5))
    disp.plot(ax=ax_cm)
    ax_cm.set_title("Confusion Matrix")
    plt.tight_layout()
    plt.show()
    print("Plotting 5 random test images with predicted vs. actual labels...")
    num_show = 5
    idxs = list(range(X_test.shape[0]))
    random.seed(RANDOM_STATE)
    chosen = random.sample(idxs, min(num_show, len(idxs)))
    fig, axes = plt.subplots(1, len(chosen), figsize=(3*len(chosen), 3))
    if len(chosen) == 1:
        axes = [axes]
    for ax, idx in zip(axes, chosen):
        flat = X_test[idx]
        img_arr = (flat.reshape((IMAGE_SIZE[1], IMAGE_SIZE[0])) * 255.0).astype(np.uint8)
        ax.imshow(img_arr, cmap="gray")
        ax.axis("off")
        true_label = "Dog" if y_test[idx] == 1 else "Cat"
        pred_label = "Dog" if y_pred[idx] == 1 else "Cat"
        ax.set_title(f"True: {true_label}\nPred: {pred_label}")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
