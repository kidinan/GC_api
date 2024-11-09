import torch

def load_yolo_model(model_path):
    """Loads the YOLOv5 model."""
    return torch.hub.load('ultralytics/yolov5', 'custom', path=model_path)

def detect_lines(yolo_model, image):
    """Detects lines using the YOLOv5 model."""
    results = yolo_model(image)
    boxes = results.xyxy[0].cpu().numpy()
    return boxes
