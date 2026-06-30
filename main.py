import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import joblib
import pathlib

# 🐱🐶 CAT vs DOG IMAGE CLASSIFIER USING SVM

dataset_path = "training_set"
categories = ["cats", "dogs"]

IMG_SIZE = 64
MAX_IMAGES = 100

data = []
labels = []

print("🔍 Loading Images...\n")

# 📥 Read Images
for category in categories:

    folder_path = os.path.join(dataset_path, category)
    label = categories.index(category)

    image_count = 0

    print(f"📁 Reading {category.upper()} images...")

    for img_name in os.listdir(folder_path):

        try:
            img_path = os.path.join(folder_path, img_name)

            img = cv2.imread(img_path)

            if img is None:
                continue

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            data.append(gray.flatten())
            labels.append(label)

            image_count += 1

            if image_count >= MAX_IMAGES:
                break

        except:
            continue

    print(f"✅ Loaded {image_count} images")

print("\n🎉 Images Loaded Successfully!")

# 🔄 Convert to Arrays
X = np.array(data)
y = np.array(labels)

print(f"📊 Total Samples: {len(X)}")

# ✂️ Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\n🧠 Training SVM Model...")

# 🤖 SVM Model
model = SVC(kernel='linear')
model.fit(X_train, y_train)

print("✅ Training Completed!")

# 🔮 Predictions
y_pred = model.predict(X_test)

# 📈 Results
accuracy = accuracy_score(y_test, y_pred)

print("\n" + "="*35)
print("📊 MODEL RESULTS")
print("="*35)

print(f"🎯 Accuracy: {accuracy * 100:.2f}%\n")

print("📝 Classification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=categories
))

print("="*35)
print("🚀 Project Completed!")
print("="*35)

# Save trained model and metadata
model_dir = pathlib.Path("models")
model_dir.mkdir(parents=True, exist_ok=True)
model_path = model_dir / "svm_model.joblib"
joblib.dump({"model": model, "categories": categories, "img_size": IMG_SIZE}, model_path)
print(f"💾 Saved trained model to: {model_path}")
print("="*35)