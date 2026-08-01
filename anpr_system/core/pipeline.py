import cv2
import time
from anpr_system.config import Config
from anpr_system.core.video_loader import AsyncVideoLoader
from anpr_system.core.vehicle_detector import VehicleTracker

def run_phase1_pipeline(video_source):
    """
    Executes Phase 1: Video Loading and BoT-SORT Vehicle Tracking.
    """
    print("[INFO] Initializing Phase 1 Pipeline...")
    loader = AsyncVideoLoader(video_source)
    loader.start()
    
    tracker = VehicleTracker()
    
    print("[INFO] Pipeline started. Press 'q' to quit.")
    
    fps_start_time = time.time()
    frame_count = 0
    
    try:
        while True:
            ret, frame = loader.read()
            if not ret:
                break
            if frame is None:
                continue # Still loading from queue
                
            frame_count += 1
            
            # Run BoT-SORT Tracking
            tracked_vehicles = tracker.track(frame)
            
            # Visualize the tracking
            for v in tracked_vehicles:
                x1, y1, x2, y2 = v["bbox"]
                track_id = v["track_id"]
                cls = v["class_name"]
                
                # Draw bounding box and ID
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{cls} ID:{track_id}", (x1, y1 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # FPS Calculation
            elapsed_time = time.time() - fps_start_time
            if elapsed_time > 1.0:
                fps = frame_count / elapsed_time
                cv2.putText(frame, f"FPS: {fps:.2f}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                fps_start_time = time.time()
                frame_count = 0
            
            # To simulate a headless production pipeline without GUI dependencies for now,
            # we will not use cv2.imshow if this is running purely backend.
            # But for testing, we can yield or save frames.
            # cv2.imshow("ANPR Pipeline - Phase 1", frame)
            # if cv2.waitKey(1) & 0xFF == ord('q'):
            #     break
                
    except KeyboardInterrupt:
        print("[INFO] Interrupted by user.")
    finally:
        loader.stop()
        # cv2.destroyAllWindows()
        print("[INFO] Pipeline stopped.")

if __name__ == "__main__":
    # Test execution
    test_video = Config.BASE_DIR + "/demo1.mp4"
    run_phase1_pipeline(test_video)
