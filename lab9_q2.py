"""
A2. Implement pipeline to allow multiple steps of data processing and classification to be executed
simultaneously. Use reference 3 above for pipeline construction and execution.

Reference:
https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html

Dataset:
- Two classes from miniImageNet:
    n01532829 (bird)
    n01749939 (snake)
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
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.vgg16 import preprocess_input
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
            print(f"📂 Loading images from: {folder}")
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
        Flattens image arrays for classical ML models.
        """
        X, y = self.load_images()
        X_flat = X.reshape(X.shape[0], -1)
        return X_flat, y


# ==========================
# Step 2: Pipeline Class
# ==========================
class ImageClassificationPipeline:
    """
    Builds and runs ML pipelines for image classification using scikit-learn.
    """

    def __init__(self, X_train, X_test, y_train, y_test):
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test

    def create_pipeline(self, model):
        """
        Constructs a pipeline with multiple steps:
        1. StandardScaler for normalization
        2. PCA for dimensionality reduction
        3. Classifier (SVM / Logistic Regression / Random Forest)
        """
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('pca', PCA(n_components=100)),
            ('classifier', model)
        ])
        return pipe

    def train_and_evaluate(self, model, model_name):
        """
        Fits pipeline on training data and evaluates on test data.
        """
        print(f"\n🔹 Training pipeline with {model_name} ...")
        pipeline = self.create_pipeline(model)
        pipeline.fit(self.X_train, self.y_train)

        y_pred = pipeline.predict(self.X_test)
        acc = accuracy_score(self.y_test, y_pred)

        print(f"✅ Accuracy ({model_name}): {acc * 100:.2f}%")
        print("Classification Report:")
        print(classification_report(self.y_test, y_pred, target_names=['Bird', 'Snake']))

    def experiment_with_models(self):
        """
        Runs pipeline with different classifiers.
        """
        models = {
            'Logistic Regression': LogisticRegression(max_iter=1000),
            'SVM (Linear)': SVC(kernel='linear'),
            'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
        }

        for name, model in models.items():
            self.train_and_evaluate(model, name)


# ==========================
# Step 3: Main Execution
# ==========================
def main():
    dataset_path = r"C:\yaswanth\BTECH\Sem 5\Machine Learning\Lab\Dataset"

    # Load and preprocess dataset
    loader = MiniImageNetLoader(dataset_path)
    X, y = loader.preprocess()

    # Optional: limit data for faster execution (demo)
    X, y = X[:800], y[:800]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"✅ Split dataset: {len(X_train)} train samples, {len(X_test)} test samples.")

    # Run pipelines with different models
    pipeline_runner = ImageClassificationPipeline(X_train, X_test, y_train, y_test)
    pipeline_runner.experiment_with_models()


# ==========================
# Script Entry Point
# ==========================
if __name__ == "__main__":
    main()