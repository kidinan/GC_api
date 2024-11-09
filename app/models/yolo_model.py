import torch
import os
import urllib.request

def download_yolo_model(model_url, model_path):
    if not os.path.exists(model_path):
        print(f"Downloading YOLO model from {model_url} to {model_path}")
        urllib.request.urlretrieve(model_url, model_path)
        print("Download complete.")
    else:
        print("Model already exists, skipping download.")

def load_yolo_model():
    yolo_model_path = os.getenv('YOLO_MODEL_PATH', 'app/models/best.pt')  # Default to local path
    yolo_model_url = os.getenv('YOLO_MODEL_URL')  # URL for downloading the model

    if not yolo_model_path:
        raise ValueError("Environment variable YOLO_MODEL_PATH is not set.")
    if not yolo_model_url:
        raise ValueError("Environment variable YOLO_MODEL_URL is not set.")

    # Download the model if it doesn't exist
    download_yolo_model(yolo_model_url, yolo_model_path)
    
    print(f"Loading YOLO model from {yolo_model_path}")

    # Load YOLO model from local file
    yolo_model = torch.hub.load('ultralytics/yolov5', 'custom', path=yolo_model_path, trust_repo=True)
    
    return yolo_model
