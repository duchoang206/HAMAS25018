import cv2
import json
import threading
import numpy as np
import time
from pathlib import Path
import sys
import os

# Optimize OpenCV for low-latency RTSP streams
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"

class CameraStream:
    def __init__(self, name, url, cell_width=640, cell_height=360):
        self.name = name
        self.url = url
        self.cell_width = cell_width
        self.cell_height = cell_height
        
        self.cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        self.ret = False
        self.processed_frame = None
        self.running = True
        self.lock = threading.Lock()
        
        # FPS calculation variables
        self.read_fps = 0.0
        self.frame_count = 0
        self.start_time = time.time()
        
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def update(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                # Update Read FPS
                self.frame_count += 1
                elapsed = time.time() - self.start_time
                if elapsed >= 1.0:
                    self.read_fps = self.frame_count / elapsed
                    self.frame_count = 0
                    self.start_time = time.time()

                # Process frame in the background thread (Resize + Text)
                resized = cv2.resize(frame, (self.cell_width, self.cell_height))
                
                cv2.putText(resized, self.name, (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(resized, f"FPS: {self.read_fps:.1f}", (self.cell_width - 150, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                
                with self.lock:
                    self.ret = True
                    self.processed_frame = resized
            else:
                with self.lock:
                    self.ret = False
                time.sleep(0.01)

    def read(self):
        with self.lock:
            if self.processed_frame is not None:
                return self.ret, self.processed_frame.copy()
            return False, None

    def stop(self):
        self.running = False
        self.thread.join()
        self.cap.release()


def main():
    config_path = Path(__file__).resolve().parents[1] / 'configs' / 'cameras.json'
    
    if not config_path.exists():
        print(f"Error: Could not find {config_path}")
        return

    with open(config_path, 'r') as f:
        configs = json.load(f)

    # Grid dimensions (2 rows x 3 cols = 6 cameras)
    grid_rows = 2
    grid_cols = 3
    cell_width = 640
    cell_height = 360

    streams = []
    # limit to first 6 enabled cameras
    count = 0
    for cfg in configs:
        if cfg.get('enabled', True) and count < 6:
            streams.append(CameraStream(cfg['name'], cfg['source_path'], cell_width, cell_height))
            count += 1

    print(f"Started {len(streams)} camera streams. Press 'q' to exit.")

    display_fps = 0.0
    display_frame_count = 0
    display_start_time = time.time()

    while True:
        grid_frame = np.zeros((grid_rows * cell_height, grid_cols * cell_width, 3), dtype=np.uint8)
        
        for idx, stream in enumerate(streams):
            ret, frame = stream.read()
            row = idx // grid_cols
            col = idx % grid_cols
            
            x = col * cell_width
            y = row * cell_height

            if ret and frame is not None:
                grid_frame[y:y+cell_height, x:x+cell_width] = frame
            else:
                # Blank screen with text
                cv2.putText(grid_frame, f"{stream.name} - No Signal", (x + 10, y + cell_height // 2), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Calculate Display FPS
        display_frame_count += 1
        elapsed = time.time() - display_start_time
        if elapsed >= 1.0:
            display_fps = display_frame_count / elapsed
            display_frame_count = 0
            display_start_time = time.time()

        cv2.putText(grid_frame, f"Display FPS: {display_fps:.1f}", (10, grid_rows * cell_height - 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)

        cv2.imshow("Multi-Camera Viewer", grid_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    for stream in streams:
        stream.stop()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
