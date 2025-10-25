"""
A3. Using LIME explainer, explain the outcomes of pipeline.

Dataset:
MiniImageNet (2 classes)
- n01532829 → Class 0 (Birds)
- n01749939 → Class 1 (Snakes)
Each folder contains 600 images.

References:
- https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html
- https://github.com/marcotcr/lime
"""

import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
from lime.lime_image import LimeImageExplainer
from skimage.segmentation import mark_boundaries
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")


# ==========================================
# 🧩 DATASET LOADER CLASS
# ==========================================

class MiniImageNetLoader:
    """
    Loads 2-class MiniImageNet dataset from given folder structure.
    Each folder = 1 class with 600 images.
    """

    def __init__(self, dataset_dir, img_size=(64, 64)):
        self.dataset_dir = dataset_dir
        self.img_size = img_size
        self.class_names = []
        self.X, self.y = [], []

    def load_images(self):
        """
        Loads all images, resizes, flattens, and creates labels.
        """
        print("📂 Loading images...")
        for idx, class_folder in enumerate(sorted(os.listdir(self.dataset_dir))):
            class_path = os.path.join(self.dataset_dir, class_folder)
            if not os.path.isdir(class_path):
                continue
            print(f"  ➤ Loading class {class_folder} as label {idx}")
            self.class_names.append(class_folder)
            for img_file in os.listdir(class_path):
                img_path = os.path.join(class_path, img_file)
                try:
                    img = Image.open(img_path).convert("RGB")
                    img = img.resize(self.img_size)
                    self.X.append(np.array(img))
                    self.y.append(idx)
                except Exception as e:
                    print(f"⚠️ Skipping {img_file}: {e}")

        self.X = np.array(self.X)
        self.y = np.array(self.y)
        print(f"✅ Loaded {len(self.X)} images, Classes: {self.class_names}")
        return self.X, self.y, self.class_names


# ==========================================
# 🧠 PIPELINE TRAINER CLASS
# ==========================================
class ImagePipelineTrainer:
    """
    Builds and trains a pipeline for image classification.
    """

    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.pipeline = None

    def preprocess(self):
        """
        Flattens images and performs train/test split with stratification.
        """
        # Flatten images for scikit-learn models
        X_flat = self.X.reshape(len(self.X), -1)
        X_train, X_test, y_train, y_test = train_test_split(
            X_flat, self.y, test_size=0.2, random_state=42, stratify=self.y
        )

        print("✅ Stratified Split Successful!")
        print("Train classes:", np.unique(y_train), "| Test classes:", np.unique(y_test))
        return X_train, X_test, y_train, y_test

    def build_pipeline(self):
        """
        Constructs a scikit-learn pipeline.
        """
        print("⚙️ Building pipeline...")
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000))
        ])
        return pipeline

    def train(self):
        """
        Trains the pipeline.
        """
        self.X_train, self.X_test, self.y_train, self.y_test = self.preprocess()
        self.pipeline = self.build_pipeline()

        print("🚀 Training model...")
        self.pipeline.fit(self.X_train, self.y_train)

        y_pred = self.pipeline.predict(self.X_test)
        acc = accuracy_score(self.y_test, y_pred)
        print(f"✅ Training complete. Accuracy: {acc:.4f}")
        print(classification_report(self.y_test, y_pred))
        return self.pipeline, self.X_test, self.y_test


# ==========================================
# 🧩 LIME EXPLAINER CLASS
# ==========================================
class LIMEExplainer:
    """
    Uses LIME to explain the pipeline predictions.
    """

    def __init__(self, model_pipeline, class_names):
        self.pipeline = model_pipeline
        self.class_names = class_names
        self.explainer = LimeImageExplainer()

    def explain_instance(self, image, index):
        """
        Explains one image instance using LIME.
        """
        print(f"🔍 Explaining image {index}...")

        # Define a prediction function for LIME
        def predict_fn(images):
            imgs_flat = np.array([img.reshape(-1) for img in images])
            return self.pipeline.predict_proba(imgs_flat)

        explanation = self.explainer.explain_instance(
            image,
            predict_fn,
            top_labels=1,
            hide_color=0,
            num_samples=1000
        )

        # Get the top label and mask
        temp, mask = explanation.get_image_and_mask(
            label=explanation.top_labels[0],
            positive_only=True,
            hide_rest=False,
            num_features=5,
            min_weight=0.0
        )

        plt.figure(figsize=(5, 5))
        plt.imshow(mark_boundaries(temp / 255.0, mask))
        plt.title(f"LIME Explanation for {self.class_names[explanation.top_labels[0]]}")
        plt.axis("off")
        plt.show()


# ==========================================
# 🚀 MAIN EXECUTION
# ==========================================
def main():
    dataset_path = r"C:\yaswanth\BTECH\Sem 5\Machine Learning\Lab\Dataset"

    # Step 1: Load dataset
    loader = MiniImageNetLoader(dataset_path)
    X, y, class_names = loader.load_images()

    # Step 2: Train pipeline
    trainer = ImagePipelineTrainer(X, y)
    pipeline, X_test, y_test = trainer.train()

    # Step 3: Use LIME to explain a few predictions
    explainer = LIMEExplainer(pipeline, class_names)
    for i in range(2):  # explain first 2 images
        img = X_test[i].reshape(64, 64, 3)
        explainer.explain_instance(img, i)


if __name__ == "__main__":
    main()
