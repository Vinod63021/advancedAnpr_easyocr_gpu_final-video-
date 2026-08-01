import os
import torch

class Config:
    # -------------------------------------------------------------------------
    # PATHS
    # -------------------------------------------------------------------------
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODELS_DIR = os.path.join(BASE_DIR, 'models')
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    
    VEHICLE_MODEL_PATH = "yolov8n.pt" 
    PLATE_MODEL_PATH = os.path.join(BASE_DIR, 'runs', 'detect', 'train', 'weights', 'best.pt') 
    
    # -------------------------------------------------------------------------
    # DEVICE SETTINGS
    # -------------------------------------------------------------------------
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    USE_HALF = DEVICE == "cuda"
    
    # -------------------------------------------------------------------------
    # VEHICLE DETECTION
    # -------------------------------------------------------------------------
    VEHICLE_CONF_THRESH = 0.25
    VEHICLE_IOU_THRESH = 0.45
    
    # -------------------------------------------------------------------------
    # TRACKING (BoT-SORT)
    # -------------------------------------------------------------------------
    TRACKER_CONFIG = "botsort.yaml"
    SESSION_TIMEOUT_FRAMES = 150 
    
    # -------------------------------------------------------------------------
    # PIPELINE SETTINGS
    # -------------------------------------------------------------------------
    VIDEO_QUEUE_SIZE = 128
    INFERENCE_BATCH_SIZE = 1  
