import torch
import gdown
import os

def load_yolo_model(weights_path):
    if not os.path.exists(weights_path):
        # Google Drive file ID
        file_id = '1r8CErVpjZdX58y1FzpV4admydQE4Th9a'
        # Create the download URL
        url = f'https://drive.google.com/uc?id={file_id}'
        gdown.download(url, weights_path, quiet=False)
    
    # Load the custom YOLOv5 model from the specified local path using torch.hub
    return torch.hub.load('ultralytics/yolov5', 'custom', path=weights_path, source='local')

def detect_lines(yolo_model, image):
    results = yolo_model(image)
    return results.xyxy[0].cpu().numpy()
