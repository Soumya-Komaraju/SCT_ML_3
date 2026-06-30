import argparse
import os
import cv2
import numpy as np
import joblib


def prepare_image(img_path, img_size):
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Cannot read image: {img_path}")
    img = cv2.resize(img, (img_size, img_size))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray.flatten()


def main():
    parser = argparse.ArgumentParser(description="Inference for saved SVM cat/dog model")
    parser.add_argument("paths", nargs='+', help="Image file(s) or a folder to predict")
    parser.add_argument("--model", default="models/svm_model.joblib", help="Path to saved model")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"Model not found at {args.model}. Run main.py to train and save a model first.")
        return

    data = joblib.load(args.model)
    model = data["model"]
    categories = data.get("categories", ["cats", "dogs"])
    img_size = data.get("img_size", 64)

    file_list = []

    for p in args.paths:
        if os.path.isdir(p):
            for fname in os.listdir(p):
                file_list.append(os.path.join(p, fname))
        else:
            file_list.append(p)

    for f in file_list:
        try:
            x = prepare_image(f, img_size)
            pred = model.predict([x])[0]
            label = categories[pred]
            print(f"{f} -> {label}")
        except Exception as e:
            print(f"Error processing {f}: {e}")


if __name__ == '__main__':
    main()
