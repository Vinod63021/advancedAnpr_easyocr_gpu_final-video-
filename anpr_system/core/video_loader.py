import cv2
import threading
import queue
import time
from anpr_system.config import Config

class AsyncVideoLoader:
    def __init__(self, source):
        """
        Initializes the asynchronous video loader.
        :param source: Video file path or camera ID.
        """
        self.source = source
        self.cap = cv2.VideoCapture(self.source)
        
        if not self.cap.isOpened():
            raise ValueError(f"Unable to open video source: {self.source}")
            
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        if self.fps == 0:
            self.fps = 30 # Default fallback
            
        self.frame_queue = queue.Queue(maxsize=Config.VIDEO_QUEUE_SIZE)
        self.stopped = False
        self.thread = threading.Thread(target=self._update, args=())
        self.thread.daemon = True
        
    def start(self):
        """Starts the thread to read frames from the video stream."""
        self.thread.start()
        return self
        
    def _update(self):
        """Continuously reads frames from the stream and puts them in the queue."""
        while not self.stopped:
            if not self.frame_queue.full():
                ret, frame = self.cap.read()
                if not ret:
                    self.stop()
                    break
                self.frame_queue.put(frame)
            else:
                time.sleep(0.01)  # Prevent CPU thrashing when queue is full
                
    def read(self):
        """
        Returns the next frame in the queue.
        """
        if self.frame_queue.empty() and self.stopped:
            return False, None
            
        try:
            frame = self.frame_queue.get(timeout=1.0)
            return True, frame
        except queue.Empty:
            if self.stopped:
                return False, None
            else:
                return True, None # Still loading

    def stop(self):
        """Stops the reader thread and releases resources."""
        self.stopped = True
        self.thread.join(timeout=1.0)
        self.cap.release()
