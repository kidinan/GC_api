import os
import torch
import gdown

def load_yolo_model(weights_path):
    if not os.path.exists(weights_path):
        # Google Drive file ID
        file_id = '1r8CErVpjZdX58y1FzpV4admydQE4Th9a'
        # Create the download URL
        url = f'https://drive.google.com/uc?id={file_id}'
        gdown.download(url, weights_path, quiet=False)
    
    # Load the YOLOv5 model from the local path using torch.hub with force_reload=True
    return torch.hub.load('app/models/yolov5', 'custom', path=weights_path, source='local', force_reload=True)

def detect_lines(yolo_model, image):
    results = yolo_model(image)
    return results.xyxy[0].cpu().numpy()
