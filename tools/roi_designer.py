import sys
import json
from pathlib import Path
import argparse

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def resolve_project_path(path_str):
    p = Path(path_str)
    if p.is_absolute():
        return p
    return PROJECT_ROOT / p
class PolygonROIDesigner:
    def __init__(self, source_path: str, output_path: str, target_object: str, scale: float = 0.75):
        self.source_path = resolve_project_path(source_path)
        self.output_path = resolve_project_path(output_path)
        self.target_object = target_object
        self.scale = scale

        self.original_image = self._load_source(self.source_path)
        self.original_height, self.original_width = self.original_image.shape[:2]

        self.display_width = int(self.original_width * self.scale)
        self.display_height = int(self.original_height * self.scale)
        self.display_image = cv2.resize(self.original_image, (self.display_width, self.display_height))

        self.window_name = f"Polygon ROI Designer - {self.output_path.name}"
        self.current_polygon = []  # List of normalized (x,y)
        self.zones = []
        
        # Load existing zones if any
        self._load_existing_zones()

    def _load_existing_zones(self):
        if self.output_path.exists():
            try:
                with open(self.output_path, 'r') as f:
                    data = json.load(f)
                    if 'zones' in data:
                        self.zones = data['zones']
                        print(f"Loaded {len(self.zones)} existing zones from {self.output_path}")
            except Exception as e:
                print(f"Failed to load existing zones: {e}")

    def _load_source(self, source_path: Path) -> np.ndarray:
        if not source_path.exists():
            raise FileNotFoundError(f"Source file not found: {source_path}")

        if source_path.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]:
            image = cv2.imread(str(source_path))
            if image is None:
                raise RuntimeError(f"Cannot load image: {source_path}")
            return image

        cap = cv2.VideoCapture(str(source_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {source_path}")

        ret, frame = cap.read()
        cap.release()
        if not ret:
            raise RuntimeError(f"Cannot read first frame from video: {source_path}")
        return frame

    def _to_normalized(self, x_disp: int, y_disp: int) -> tuple[float, float]:
        x_orig = x_disp / self.scale
        y_orig = y_disp / self.scale
        return round(x_orig / self.original_width, 6), round(y_orig / self.original_height, 6)

    def _polygon_to_display_points(self, polygon):
        points = []
        for x_norm, y_norm in polygon:
            x = int(x_norm * self.original_width * self.scale)
            y = int(y_norm * self.original_height * self.scale)
            points.append([x, y])
        return np.array(points, dtype=np.int32)

    def _mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(self.current_polygon) < 4:
                point = self._to_normalized(x, y)
                self.current_polygon.append(point)
                print(f"Added point {len(self.current_polygon)}: ({point[0]:.6f}, {point[1]:.6f})")
                if len(self.current_polygon) == 4:
                    print("4 points collected! Press 'Enter' to save this zone.")
            else:
                print("You already have 4 points. Press 'Enter' to save, or 'C' to clear.")

    def _draw_saved_zones(self, canvas):
        for zone in self.zones:
            pts = self._polygon_to_display_points(zone["polygon"])
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [pts], (0, 180, 0))
            cv2.addWeighted(overlay, 0.15, canvas, 0.85, 0, canvas)
            cv2.polylines(canvas, [pts], True, (0, 255, 255), 2)  # Yellow border
            cv2.putText(canvas, zone["zone_id"], tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    def _draw_current_polygon(self, canvas):
        if not self.current_polygon:
            return
            
        pts = self._polygon_to_display_points(self.current_polygon)
        
        # Draw points
        for p in pts:
            cv2.circle(canvas, tuple(p), 4, (0, 0, 255), -1)
            
        # Draw lines
        if len(pts) > 1:
            cv2.polylines(canvas, [pts], isClosed=False, color=(0, 0, 255), thickness=2)
            
        # Draw closing line if 4 points are reached
        if len(pts) == 4:
            cv2.polylines(canvas, [pts], isClosed=True, color=(0, 0, 255), thickness=2)

    def _draw_help(self, canvas):
        lines = [
            "Left Click : add point to polygon (4 points per zone)",
            "Enter      : save current polygon",
            "C          : clear current polygon points",
            "R          : remove last saved zone",
            "S          : save JSON to file",
            "Q          : quit",
        ]
        y = 25
        for line in lines:
            cv2.putText(canvas, line, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y += 28

    def _save_current_polygon(self):
        if len(self.current_polygon) < 3:
            print("Need at least 3 points to form a polygon.")
            return

        # Close the polygon by appending the first point at the end (for consistency with old JSON format)
        closed_polygon = list(self.current_polygon)
        closed_polygon.append(closed_polygon[0])

        zone_id = input("Enter zone id (e.g. Zone 1, Zone 2): ").strip()
        if not zone_id:
            print("Zone id cannot be empty.")
            return

        self.zones.append(
            {
                "zone_id": zone_id,
                "target_object": self.target_object,
                "polygon": closed_polygon,
            }
        )
        self.current_polygon = []
        print(f"Saved zone: {zone_id}")

    def _remove_last_zone(self):
        if not self.zones:
            print("No saved zone to remove.")
            return
        removed = self.zones.pop()
        print(f"Removed zone: {removed['zone_id']}")

    def _save_json(self):
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "source": str(self.source_path),
            "target_object": self.target_object,
            "zones": self.zones,
        }
        self.output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved ROI config to: {self.output_path}")

    def run(self):
        cv2.namedWindow(self.window_name)
        cv2.setMouseCallback(self.window_name, self._mouse_callback)

        while True:
            canvas = self.display_image.copy()
            self._draw_saved_zones(canvas)
            self._draw_current_polygon(canvas)
            self._draw_help(canvas)
            cv2.imshow(self.window_name, canvas)

            key = cv2.waitKey(20) & 0xFF
            if key == 13: # Enter
                self._save_current_polygon()
            elif key == ord("c"):
                self.current_polygon = []
                print("Cleared current polygon points.")
            elif key == ord("r"):
                self._remove_last_zone()
            elif key == ord("s"):
                self._save_json()
            elif key == ord("q"):
                break

        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Polygon ROI Designer")
    parser.add_argument("--cam", type=int, default=1, help="Camera ID to design ROIs for (1-6)")
    args = parser.parse_args()
    
    cam_id = args.cam
    
    # We assume test images exist for Cam1, Cam2, etc.
    # Adjust paths as needed for actual images
    img_path = f"dataTest/imageTest/Cam{cam_id}/img.png"
    if not Path(img_path).exists():
        img_path = f"dataTest/imageTest/Cam{cam_id}/img.jpg"
        
    tool = PolygonROIDesigner(
        source_path=img_path,
        output_path=f"configs/zones_cam{cam_id}.json",
        target_object="pallet",
        scale=0.75,
    )
    tool.run()
