import torch
import os
import urllib.request
import pickle

def download_yolo_model(model_url, model_path):
    if not os.path.exists(model_path):
        print(f"Downloading YOLO model from {model_url} to {model_path}")
        urllib.request.urlretrieve(model_url, model_path)
        print("Download complete.")
    else:
        print("Model already exists, skipping download.")

def custom_load(model_path):
    # Custom unpickler to handle the 'models' module and persistent load
    class CustomUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == 'models':
                module = 'app.models'
            return super().find_class(module, name)
        
        def persistent_load(self, pid):
            # Implement the function to handle persistent IDs
            raise pickle.UnpicklingError("Persistent ID not supported: {}".format(pid))

    with open(model_path, 'rb') as f:
        yolo_model = CustomUnpickler(f).load()
    
    return yolo_model

def load_yolo_model():
    yolo_model_path = os.getenv('YOLO_MODEL_PATH', 'app/models/yolo_model.pt')
    yolo_model_url = os.getenv('YOLO_MODEL_URL')

    if not yolo_model_path:
        raise ValueError("Environment variable YOLO_MODEL_PATH is not set.")
    if not yolo_model_url:
        raise ValueError("Environment variable YOLO_MODEL_URL is not set.")

    # Download the model if it doesn't exist
    download_yolo_model(yolo_model_url, yolo_model_path)
    
    print(f"Loading YOLO model from {yolo_model_path}")

    # Load YOLO model directly from local file
    yolo_model = custom_load(yolo_model_path)
    
    return yolo_model
