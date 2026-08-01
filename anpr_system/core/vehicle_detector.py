from ultralytics import YOLO
import torch
import cv2
from anpr_system.config import Config

class VehicleTracker:
    """
    Wrapper for YOLOv8 and BoT-SORT tracking.
    """
    def __init__(self):
        # In a real production system, this model should be exported to TensorRT.
        # We load the base model here.
        self.model = YOLO(Config.VEHICLE_MODEL_PATH)
        self.model.to(Config.DEVICE)
        
        # We only want to track vehicles. COCO classes for vehicles:
        # 2: car, 3: motorcycle, 5: bus, 7: truck
        self.vehicle_classes = [2, 3, 5, 7]
        
    def track(self, frame):
        """
        Runs BoT-SORT tracking on the given frame.
        :param frame: BGR image numpy array.
        :return: list of tracked objects (dictionaries with id, bbox, class).
        """
        # Run the integrated BoT-SORT tracker
        results = self.model.track(
            frame, 
            persist=True, 
            tracker=Config.TRACKER_CONFIG,
            classes=self.vehicle_classes,
            conf=Config.VEHICLE_CONF_THRESH,
            iou=Config.VEHICLE_IOU_THRESH,
            half=Config.USE_HALF,
            verbose=False
        )
        
        tracked_objects = []
        if results and results[0].boxes:
            boxes = results[0].boxes
            for box in boxes:
                # If tracker hasn't assigned an ID yet, skip
                if box.id is None:
                    continue
                    
                track_id = int(box.id[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                
                tracked_objects.append({
                    "track_id": track_id,
                    "bbox": (x1, y1, x2, y2),
                    "class_name": results[0].names[cls],
                    "conf": conf
                })
                
        return tracked_objects
