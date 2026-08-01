import cv2
import json
import threading
import time
from pathlib import Path
from flask import Flask, render_template, Response, jsonify
import numpy as np
import os

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None
    print("Warning: ultralytics not installed. YOLO inference will be disabled.")

# Optimize OpenCV (Removed FFMPEG flags as they break HEVC RTSP streams)


import os

# Serve assets folder
PROJECT_ROOT = Path(__file__).resolve().parents[1]
app = Flask(__name__, static_folder=str(PROJECT_ROOT / 'assets'), static_url_path='/assets')

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / 'configs'

# Global YOLO model and lock
yolo_model = None
model_lock = threading.Lock()

def init_yolo():
    global yolo_model
    if YOLO is not None:
        model_path = PROJECT_ROOT / 'weights/best.pt'
        if model_path.exists():
            print(f"Loading YOLO model from {model_path}...")
            yolo_model = YOLO(str(model_path))
        else:
            print(f"YOLO weights not found at {model_path}")

class CameraStream:
    def __init__(self, camera_id, name, url, zone_config_path):
        self.camera_id = camera_id
        self.name = name
        self.url = url
        self.zone_config_path = PROJECT_ROOT / zone_config_path if zone_config_path else None
        self.zones = self._load_zones()
        
        self.cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        self.ret = False
        self.jpeg_bytes = None
        self.running = True
        self.lock = threading.Lock()
        
        # FPS calculation variables
        self.fps = 0.0
        self.frame_count = 0
        self.start_time = time.time()
        
        # YOLO state
        self.infer_skip = 5  # Run inference every 5 frames
        self.frame_idx = 0
        self.last_boxes = []
        self.last_accessed = 0
        
        # Zone States
        self.last_zone_mtime = 0
        if self.zone_config_path and self.zone_config_path.exists():
            self.last_zone_mtime = os.path.getmtime(self.zone_config_path)
            
        self.zone_states = {z.get('zone_id', f"Zone_{i}"): "Safe" for i, z in enumerate(self.zones)}
        self.zone_last_seen = {}
        self.zone_first_seen = {}

        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def _load_zones(self):
        zones = []
        if self.zone_config_path and self.zone_config_path.exists():
            try:
                with open(self.zone_config_path, 'r') as f:
                    data = json.load(f)
                    if 'zones' in data:
                        zones = data['zones']
            except Exception as e:
                print(f"Error loading zones for {self.name}: {e}")
        return zones

    def update(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                # Update FPS
                self.frame_count += 1
                elapsed = time.time() - self.start_time
                if elapsed >= 1.0:
                    self.fps = self.frame_count / elapsed
                    self.frame_count = 0
                    self.start_time = time.time()

                self.frame_idx += 1
                
                # Check for ROI updates (hot-reload)
                if self.frame_idx % 30 == 0 and self.zone_config_path and self.zone_config_path.exists():
                    current_mtime = os.path.getmtime(self.zone_config_path)
                    if current_mtime > self.last_zone_mtime:
                        print(f"Reloading zones for {self.name}...")
                        self.zones = self._load_zones()
                        self.zone_states = {z.get('zone_id', f"Zone_{i}"): "Safe" for i, z in enumerate(self.zones)}
                        self.last_zone_mtime = current_mtime
                
                # YOLO Inference (every N frames)
                if yolo_model is not None and self.frame_idx % self.infer_skip == 0:
                    with model_lock:
                        results = yolo_model(frame, verbose=False)
                    
                    if len(results) > 0:
                        boxes = results[0].boxes
                        current_boxes = []
                        for box in boxes:
                            conf = float(box.conf[0].cpu().numpy())
                            if conf > 0.15:  # Lower base threshold to allow zone-specific overrides
                                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                                cls_id = int(box.cls[0].cpu().numpy())
                                label = results[0].names[cls_id]
                                current_boxes.append((x1, y1, x2, y2, conf, label))
                        self.last_boxes = current_boxes

                # Draw YOLO bounding boxes for debugging (only draw if > 0.4 to avoid visual clutter)
                for (x1, y1, x2, y2, conf, label) in self.last_boxes:
                    if conf > 0.4:
                        color = (0, 165, 255) if label.lower() == 'pallet' else (255, 0, 255)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        text = f"{label} {conf:.2f}"
                        cv2.putText(frame, text, (x1, max(y1 - 10, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # Evaluate Zone States based on Bounding Boxes center points
                h, w = frame.shape[:2]
                new_zone_states = {}
                zone_polygons_display = []
                current_time = time.time()
                
                for i, zone in enumerate(self.zones):
                    z_id = zone.get('zone_id', f"Zone_{i}")
                    polygon = zone.get('polygon', [])
                    is_occupied = False
                    
                    if polygon:
                        pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in polygon], np.int32)
                        pts = pts.reshape((-1, 1, 2))
                        zone_polygons_display.append((z_id, pts))
                        
                        # Use the center of the floor ROI polygon
                        poly_cx = int(np.mean(pts[:, 0, 0]))
                        poly_cy = int(np.mean(pts[:, 0, 1]))
                        
                        # Check intersection
                        for (x1, y1, x2, y2, conf, label) in self.last_boxes:
                            if label.lower() in ['pallet', 'trolley']:
                                min_conf = zone.get('min_conf', 0.4)
                                if conf < min_conf:
                                    continue
                                
                                # If the ROI's floor center point is inside the tall vertical bounding box of the pallet,
                                # it means the pallet is physically standing on top of this ROI.
                                if x1 <= poly_cx <= x2 and y1 <= poly_cy <= y2:
                                    is_occupied = True
                                    # Also draw this specific low-conf bounding box if it triggered an occupation
                                    if conf <= 0.4:
                                        color = (0, 165, 255)
                                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                                        cv2.putText(frame, f"{label} {conf:.2f}", (x1, max(y1 - 10, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                                    break
                                    
                    prev_state = self.zone_states.get(z_id, "Safe")
                    enter_delay = zone.get('enter_delay', 0.0)

                    if is_occupied:
                        last = self.zone_last_seen.get(z_id, 0)
                        if current_time - last > 1.0:
                            self.zone_first_seen[z_id] = current_time
                        self.zone_last_seen[z_id] = current_time
                        
                        if prev_state == "Occupied":
                            new_zone_states[z_id] = "Occupied"
                        else:
                            first = self.zone_first_seen.get(z_id, current_time)
                            if current_time - first >= enter_delay:
                                new_zone_states[z_id] = "Occupied"
                            else:
                                new_zone_states[z_id] = "Safe"
                    else:
                        last_seen = self.zone_last_seen.get(z_id, 0)
                        if current_time - last_seen < 5.0:
                            new_zone_states[z_id] = "Occupied" # Hold state for 5s to prevent flickering
                        else:
                            new_zone_states[z_id] = "Safe"

                self.zone_states = new_zone_states

                # Draw ROIs (Yellow borders)
                for (z_id, pts) in zone_polygons_display:
                    state = self.zone_states[z_id]
                    # Color: Green if Safe, Red if Occupied, Orange if Unknown
                    if state == "Safe":
                        poly_color = (0, 255, 0)
                    elif state == "Occupied":
                        poly_color = (0, 0, 255)
                    else:
                        poly_color = (0, 165, 255)

                    cv2.polylines(frame, [pts], True, (0, 255, 255), 2) # Yellow borders as requested
                    # Draw text ID in the center
                    if len(pts) > 0:
                        cx = int(np.mean(pts[:, 0, 0]))
                        cy = int(np.mean(pts[:, 0, 1]))
                        cv2.putText(frame, str(z_id), (cx - 10, cy + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, poly_color, 2)

                # Draw FPS
                cv2.putText(frame, f"FPS: {self.fps:.1f}", (w - 150, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

                # Encode to JPEG in background thread
                encode_ret, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if encode_ret:
                    with self.lock:
                        self.ret = True
                        self.jpeg_bytes = buffer.tobytes()
                    
            else:
                with self.lock:
                    self.ret = False
                time.sleep(0.01)

    def read_jpeg(self):
        self.last_accessed = time.time()
        with self.lock:
            if not self.ret or self.jpeg_bytes is None:
                return None
            return self.jpeg_bytes

    def get_status(self):
        return self.zone_states

    def stop(self):
        self.running = False
        self.thread.join()
        self.cap.release()

# Global streams dictionary
streams = {}

def init_streams():
    global streams
    cam_config_path = CONFIG_DIR / 'cameras.json'
    if not cam_config_path.exists():
        print(f"Config not found at {cam_config_path}")
        return

    with open(cam_config_path, 'r') as f:
        configs = json.load(f)

    count = 0
    for cfg in configs:
        if cfg.get('enabled', True) and count < 6:
            cam_id = cfg.get('camera_id', str(count+1))
            streams[cam_id] = CameraStream(
                camera_id=cam_id,
                name=cfg.get('name', f'Camera {cam_id}'),
                url=cfg.get('source_path', ''),
                zone_config_path=cfg.get('zone_config', '')
            )
            count += 1

@app.route('/')
def index():
    cam_list = [{"id": cam_id, "name": s.name} for cam_id, s in streams.items()]
    return render_template('index.html', cameras=cam_list)

@app.route('/webrtc')
def webrtc_dashboard():
    dashboard_path = PROJECT_ROOT / 'tools' / 'webrtc_dashboard.html'
    if dashboard_path.exists():
        with open(dashboard_path, 'r', encoding='utf-8') as f:
            return f.read()
    return "Dashboard not found", 404


def gen_frames(camera_id):
    stream = streams.get(camera_id)
    if not stream:
        return
    while True:
        frame_bytes = stream.read_jpeg()
        if frame_bytes:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            time.sleep(0.03) # Cap streaming rate to ~33fps to save network
        else:
            time.sleep(0.1)

@app.route('/video_feed/<camera_id>')
def video_feed(camera_id):
    return Response(gen_frames(camera_id), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/cameras')
def get_cameras():
    cam_list = [{"id": cam_id, "name": s.name} for cam_id, s in streams.items()]
    return jsonify(cam_list)

@app.route('/api/status/<camera_id>')
def get_status(camera_id):
    stream = streams.get(camera_id)
    if not stream:
        return jsonify({"error": "Camera not found"}), 404
    return jsonify(stream.get_status())

if __name__ == '__main__':
    init_yolo()
    init_streams()
    app.run(host='0.0.0.0', port=5000, threaded=True)
