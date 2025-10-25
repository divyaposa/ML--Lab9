"""
A1. Implement stacking classifier or regressor (depending on your project problem).
The base models should be the list of classifiers / regressors already implemented.
Experiment with various metamodels (final_estimator). Use above references 1 & 2.

Ref:
https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html
https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingRegressor.html

Dataset:
- Two classes from miniImageNet:
    n01532829 (bird) - 600 images
    n01749939 (snake) - 600 images
Path:
    C:\yaswanth\BTECH\Sem 5\Machine Learning\Lab\Dataset
"""

# ==========================
# Imports
# ==========================
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (
    StackingClassifier,
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.vgg16 import preprocess_input
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC
import warnings
warnings.filterwarnings("ignore")


# ==========================
# Step 1: Dataset Loader Class
# ==========================
class MiniImageNetLoader:
    """
    Loads and preprocesses miniImageNet dataset (two classes only).
    """

    def __init__(self, base_path, img_size=(64, 64)):
        self.base_path = base_path
        self.img_size = img_size
        self.class_labels = {'n01532829': 0, 'n01749939': 1}

    def load_images(self):
        """
        Loads all images, converts them to arrays, and assigns labels.
        """
        X, y = [], []

        for class_name, label in self.class_labels.items():
            folder = os.path.join(self.base_path, class_name)
            print(f"Loading images from: {folder}")
            for img_file in os.listdir(folder):
                img_path = os.path.join(folder, img_file)
                img = load_img(img_path, target_size=self.img_size)
                img_array = img_to_array(img)
                img_array = preprocess_input(img_array)
                X.append(img_array)
                y.append(label)

        X = np.array(X)
        y = np.array(y)
        print(f"✅ Loaded {len(X)} images in total.")
        return X, y

    def preprocess(self):
        """
        Flattens image arrays and normalizes features.
        """
        X, y = self.load_images()
        X_flat = X.reshape(X.shape[0], -1)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_flat)
        print("✅ Data preprocessed and scaled.")
        return X_scaled, y


# ==========================
# Step 2: Model Trainer Class
# ==========================

class StackingModelTrainer:
    """
    Builds base classifiers, stacking classifier, and evaluates results efficiently.
    """

    def __init__(self, X_train, X_test, y_train, y_test):
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test

    def build_base_models(self):
        """
        Define and return lightweight base classifiers.
        """
        base_models = [
            ('svm', LinearSVC(random_state=42, max_iter=5000)),
            ('rf', RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42)),
            ('gb', GradientBoostingClassifier(n_estimators=50, random_state=42))
        ]
        print("✅ Base models initialized.")
        return base_models

    def experiment_with_metamodels(self):
        """
        Try multiple meta-models (final estimators) and compare results.
        """
        meta_models = {
            'Logistic Regression': LogisticRegression(max_iter=2000),
            'Random Forest': RandomForestClassifier(n_estimators=50, max_depth=8, random_state=42)
        }

        base_models = self.build_base_models()

        for name, meta_model in meta_models.items():
            print(f"\n🔹 Training Stacking Classifier with meta-model: {name}")

            stacking_clf = StackingClassifier(
                estimators=base_models,
                final_estimator=meta_model,
                passthrough=False
            )

            stacking_clf.fit(self.X_train, self.y_train)
            y_pred = stacking_clf.predict(self.X_test)

            acc = accuracy_score(self.y_test, y_pred)
            print(f"✅ Accuracy with {name}: {acc * 100:.2f}%")
            print("Classification Report:")
            print(classification_report(self.y_test, y_pred, target_names=['Bird', 'Snake']))


def main():
    dataset_path = r"C:\yaswanth\BTECH\Sem 5\Machine Learning\Lab\Dataset"

    # Load and preprocess dataset
    loader = MiniImageNetLoader(dataset_path)
    X, y = loader.preprocess()

    # Optional: Subsample for speed (remove this if you want full dataset)
    X, y = X[:800], y[:800]

    # Apply PCA to reduce dimensionality for faster training
    print("🔹 Applying PCA for dimensionality reduction...")
    pca = PCA(n_components=100)
    X_pca = pca.fit_transform(X)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_pca, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"✅ Split dataset: {len(X_train)} train samples, {len(X_test)} test samples.")

    # Train and evaluate stacking classifiers
    trainer = StackingModelTrainer(X_train, X_test, y_train, y_test)
    trainer.experiment_with_metamodels()


# ==========================
# Script Entry Point
# ==========================
if __name__ == "__main__":
    main()
