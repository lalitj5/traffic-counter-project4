#!/usr/bin/env python3
"""
Traffic Camera Analysis MVP
Monitors live traffic camera feed via screen capture, counts vehicles, and logs to CSV.
"""

import cv2
import mss
import numpy as np
import pandas as pd
from ultralytics import YOLO
from datetime import datetime, timedelta
import time
import os
import configparser

class TrafficAnalyzer:
    def __init__(self, config_file='config.txt'):
        """Initialize the traffic analyzer with configuration."""
        self.load_config(config_file)
        self.setup_screen_capture()
        self.load_yolo_model()
        self.setup_csv_logger()
        
        # Tracking variables
        self.vehicle_count = 0
        self.hourly_count = 0
        self.current_hour = datetime.now().hour
        self.previous_centroids = []
        self.recent_positions = []  # Prevent double counting
        self.jam_start_time = None
        self.jam_detected = False
        self.vehicle_classes = [2, 3, 5, 7]  # car, motorcycle, bus, truck
        self.detect_any_object = False  # Fallback mode for general object detection
        
        print(f"Traffic Analyzer initialized for {self.camera_id}")
        print(f"Monitoring screen region: {self.screen_region}")
        print(f"Detection line at Y={self.detection_line_y}")
        print(f"Target FPS: {self.target_fps}")
        
    def load_config(self, config_file):
        """Load configuration from text file."""
        config = {}
        try:
            with open(config_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line and '=' in line and not line.startswith('#'):
                        key, value = line.split('=', 1)
                        config[key.strip()] = value.strip()
            
            self.camera_id = config.get('CAMERA_ID', 'CAM_Unknown')
            
            # Parse screen region: x,y,width,height
            region_str = config.get('SCREEN_REGION', '100,100,800,600')
            region_parts = [int(x) for x in region_str.split(',')]
            self.screen_region = {
                'top': region_parts[1],
                'left': region_parts[0], 
                'width': region_parts[2],
                'height': region_parts[3]
            }
            
            self.detection_line_y = int(config.get('DETECTION_LINE_Y', '400'))
            self.target_fps = float(config.get('FPS', '5'))
            self.detect_any_object = config.get('DETECT_ANY_OBJECT', 'false').lower() == 'true'
            
        except Exception as e:
            print(f"Error loading config: {e}")
            print("Using default configuration")
            self.camera_id = 'CAM_Default'
            self.screen_region = {'top': 100, 'left': 100, 'width': 800, 'height': 600}
            self.detection_line_y = 400
            self.target_fps = 5.0
            self.detect_any_object = False
    
    def setup_screen_capture(self):
        """Initialize screen capture using mss."""
        self.sct = mss.mss()
        print("Screen capture initialized")
    
    def load_yolo_model(self):
        """Load YOLOv8 model."""
        print("Loading YOLOv8 model...")
        self.model = YOLO('yolov8n.pt')
        print("YOLO model loaded successfully")
    
    def setup_csv_logger(self):
        """Setup CSV logging."""
        os.makedirs('output', exist_ok=True)
        today = datetime.now().strftime('%Y-%m-%d')
        self.csv_filename = f'output/traffic_log_{self.camera_id}_{today}.csv'
        
        # Create CSV with headers if it doesn't exist
        if not os.path.exists(self.csv_filename):
            df = pd.DataFrame(columns=[
                'Camera_ID', 'Timestamp', 'Vehicle_Number', 'Hourly_Count', 'Status', 'Notes'
            ])
            df.to_csv(self.csv_filename, index=False)
            print(f"Created new CSV file: {self.csv_filename}")
        else:
            print(f"Using existing CSV file: {self.csv_filename}")
    
    def capture_screen(self):
        """Capture screen region and convert to OpenCV format."""
        screenshot = self.sct.grab(self.screen_region)
        img = np.array(screenshot)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img
    
    def detect_vehicles(self, frame):
        """Detect vehicles in frame using YOLO with enhanced night detection."""
        # Enhance frame for better night detection
        enhanced_frame = self.enhance_for_night(frame)
        
        # Use lower confidence threshold for night conditions
        conf_threshold = 0.3 if self.detect_low_light(frame) else 0.4
        
        results = self.model(enhanced_frame, conf=conf_threshold, verbose=False)
        vehicles = []
        
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    # Check if detected object is a vehicle OR if we're in fallback mode
                    if int(box.cls) in self.vehicle_classes or self.detect_any_object:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = float(box.conf[0])
                        
                        # Calculate centroid
                        centroid_x = int((x1 + x2) / 2)
                        centroid_y = int((y1 + y2) / 2)
                        
                        vehicles.append({
                            'bbox': (int(x1), int(y1), int(x2), int(y2)),
                            'centroid': (centroid_x, centroid_y),
                            'confidence': confidence,
                            'class': int(box.cls)
                        })
        
        return vehicles
    
    def detect_moving_objects(self, frame):
        """Fallback: Detect any moving objects using background subtraction."""
        if not hasattr(self, 'bg_subtractor'):
            # Initialize background subtractor
            self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
            self.frame_count = 0
            print("Initialized motion detection fallback mode")
        
        # Apply background subtraction
        fg_mask = self.bg_subtractor.apply(frame)
        
        # Remove noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        moving_objects = []
        for contour in contours:
            # Filter small contours (noise)
            area = cv2.contourArea(contour)
            if area > 100:  # Minimum area threshold
                x, y, w, h = cv2.boundingRect(contour)
                
                # Calculate centroid
                centroid_x = x + w // 2
                centroid_y = y + h // 2
                
                moving_objects.append({
                    'bbox': (x, y, x + w, y + h),
                    'centroid': (centroid_x, centroid_y),
                    'confidence': 0.8,  # Fixed confidence for motion detection
                    'class': 99  # Special class for motion-detected objects
                })
        
        return moving_objects
    
    def enhance_for_night(self, frame):
        """Enhance frame for better night/low-light detection."""
        # Convert to LAB color space
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to L channel
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        # Merge channels and convert back to BGR
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        return enhanced
    
    def detect_low_light(self, frame):
        """Detect if frame is in low-light conditions."""
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Calculate average brightness
        avg_brightness = np.mean(gray)
        
        # If average brightness is low, it's likely night/low-light
        return avg_brightness < 80
    
    def check_line_crossing(self, current_vehicles):
        """Check if vehicles crossed the detection line with improved night/low-light handling."""
        crossings = 0
        
        # For night/low-light conditions, use different logic
        if self.is_night_conditions(current_vehicles):
            crossings = self.check_night_crossings(current_vehicles)
        else:
            crossings = self.check_day_crossings(current_vehicles)
        
        return crossings
    
    def is_night_conditions(self, vehicles):
        """Detect if we're in night/low-light conditions."""
        # Check if most detections are small and bright (likely headlights)
        if len(vehicles) == 0:
            return False
            
        small_bright_count = 0
        for vehicle in vehicles:
            bbox = vehicle['bbox']
            width = bbox[2] - bbox[0]
            height = bbox[3] - bbox[1]
            area = width * height
            
            # Small area with high confidence suggests headlight
            if area < 500 and vehicle['confidence'] > 0.6:
                small_bright_count += 1
        
        # If more than 50% are small bright objects, it's likely night
        return (small_bright_count / len(vehicles)) > 0.5
    
    def check_day_crossings(self, current_vehicles):
        """Enhanced crossing logic for clear daylight conditions."""
        crossings = 0
        
        # Create a buffer zone around the detection line for fast vehicles
        line_buffer = 15  # 15 pixel buffer above and below the line
        
        for vehicle in current_vehicles:
            centroid = vehicle['centroid']
            centroid_y = centroid[1]
            
            # Check if vehicle crossed line from top to bottom
            crossed = False
            for prev_centroid in self.previous_centroids:
                prev_y = prev_centroid[1]
                
                # Enhanced crossing detection with buffer zone
                # Vehicle was above the line buffer and is now below the line buffer
                if (prev_y < (self.detection_line_y - line_buffer) and 
                    centroid_y > (self.detection_line_y + line_buffer)):
                    # Check if this is a new vehicle (not recently counted)
                    if not self.is_recently_counted(centroid):
                        crossed = True
                        break
                
                # Also check for vehicles that crossed the line directly
                elif (prev_y < self.detection_line_y and centroid_y > self.detection_line_y):
                    if not self.is_recently_counted(centroid):
                        crossed = True
                        break
            
            if crossed:
                crossings += 1
                self.recent_positions.append(centroid)
                # Keep only recent positions (last 60 frames for higher FPS)
                if len(self.recent_positions) > 60:
                    self.recent_positions.pop(0)
        
        return crossings
    
    def check_night_crossings(self, current_vehicles):
        """Improved crossing logic for night/low-light conditions."""
        crossings = 0
        
        # Group nearby detections (headlights of same vehicle)
        vehicle_groups = self.group_nearby_detections(current_vehicles)
        
        # Buffer zone for night conditions (larger due to blurriness)
        line_buffer = 20  # 20 pixel buffer for night conditions
        
        for group in vehicle_groups:
            # Use the center of the group
            group_center = self.calculate_group_center(group)
            group_y = group_center[1]
            
            # Check if group crossed line
            crossed = False
            for prev_group in getattr(self, 'previous_groups', []):
                prev_y = prev_group[1]
                
                # Enhanced crossing detection with buffer zone for night
                # Group was above the line buffer and is now below the line buffer
                if (prev_y < (self.detection_line_y - line_buffer) and 
                    group_y > (self.detection_line_y + line_buffer)):
                    # Check if this is a new vehicle (not recently counted)
                    if not self.is_recently_counted(group_center, threshold=100):
                        crossed = True
                        break
                
                # Also check for direct line crossing
                elif (prev_y < self.detection_line_y and group_y > self.detection_line_y):
                    if not self.is_recently_counted(group_center, threshold=100):
                        crossed = True
                        break
            
            if crossed:
                crossings += 1
                self.recent_positions.append(group_center)
                # Keep only recent positions (last 60 frames for higher FPS)
                if len(self.recent_positions) > 60:
                    self.recent_positions.pop(0)
        
        # Store current groups for next frame
        self.previous_groups = [self.calculate_group_center(group) for group in vehicle_groups]
        
        return crossings
    
    def group_nearby_detections(self, vehicles):
        """Group nearby detections that likely belong to the same vehicle."""
        if len(vehicles) <= 1:
            return [[v] for v in vehicles]
        
        groups = []
        used = set()
        
        for i, vehicle in enumerate(vehicles):
            if i in used:
                continue
                
            group = [vehicle]
            used.add(i)
            
            # Find nearby detections
            for j, other_vehicle in enumerate(vehicles):
                if j in used:
                    continue
                    
                distance = np.sqrt(
                    (vehicle['centroid'][0] - other_vehicle['centroid'][0])**2 +
                    (vehicle['centroid'][1] - other_vehicle['centroid'][1])**2
                )
                
                # If within 100 pixels, likely same vehicle
                if distance < 100:
                    group.append(other_vehicle)
                    used.add(j)
            
            groups.append(group)
        
        return groups
    
    def calculate_group_center(self, group):
        """Calculate the center point of a group of detections."""
        if not group:
            return (0, 0)
        
        x_sum = sum(v['centroid'][0] for v in group)
        y_sum = sum(v['centroid'][1] for v in group)
        
        return (int(x_sum / len(group)), int(y_sum / len(group)))
    
    def is_recently_counted(self, centroid, threshold=50):
        """Check if centroid is close to recently counted positions."""
        for pos in self.recent_positions:
            distance = np.sqrt((centroid[0] - pos[0])**2 + (centroid[1] - pos[1])**2)
            if distance < threshold:
                return True
        return False
    
    def check_traffic_jam(self, vehicle_count):
        """Check for traffic jam condition."""
        current_time = datetime.now()
        
        if vehicle_count > 10:
            if self.jam_start_time is None:
                self.jam_start_time = current_time
                self.jam_detected = False
            elif (current_time - self.jam_start_time).seconds >= 30:
                self.jam_detected = True
        else:
            self.jam_start_time = None
            self.jam_detected = False
        
        return self.jam_detected
    
    def check_hourly_reset(self):
        """Check if hour has changed and reset counter."""
        current_hour = datetime.now().hour
        if current_hour != self.current_hour:
            self.current_hour = current_hour
            self.hourly_count = 0
            print(f"Hour changed to {current_hour}:00, resetting hourly count")
    
    def log_to_csv(self, vehicle_number, status="Normal", notes=""):
        """Log vehicle detection to CSV."""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        new_row = {
            'Camera_ID': self.camera_id,
            'Timestamp': timestamp,
            'Vehicle_Number': vehicle_number,
            'Hourly_Count': self.hourly_count,
            'Status': status,
            'Notes': notes
        }
        
        # Append to CSV
        df = pd.DataFrame([new_row])
        df.to_csv(self.csv_filename, mode='a', header=False, index=False)
        print(f"Logged vehicle #{vehicle_number} at {timestamp}")
    
    def draw_overlays(self, frame, vehicles, jam_detected):
        """Draw detection overlays on frame."""
        # Check if night mode is active
        is_night = self.is_night_conditions(vehicles)
        
        # Draw detection line (different color for night mode)
        line_color = (0, 255, 255) if is_night else (0, 255, 0)  # Yellow for night, green for day
        cv2.line(frame, (0, self.detection_line_y), (frame.shape[1], self.detection_line_y), line_color, 2)
        
        # Draw vehicle bounding boxes
        for vehicle in vehicles:
            x1, y1, x2, y2 = vehicle['bbox']
            # Different colors for night vs day
            box_color = (0, 255, 255) if is_night else (0, 255, 0)  # Yellow for night, green for day
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
            cv2.circle(frame, vehicle['centroid'], 5, (0, 0, 255), -1)
        
        # Draw info text
        detection_mode = "MOTION" if self.detect_any_object else "YOLO"
        info_text = [
            f"Camera: {self.camera_id}",
            f"Light: {'NIGHT' if is_night else 'DAY'}",
            f"Detection: {detection_mode}",
            f"FPS: {self.target_fps}",
            f"Total Count: {self.vehicle_count}",
            f"Hourly Count: {self.hourly_count}",
            f"Hour: {self.current_hour}:00",
            f"Status: {'JAM' if jam_detected else 'Normal'}",
            f"Objects in Frame: {len(vehicles)}",
            "",
            "Controls: Q=Quit, R=Reset, M=Motion Mode, Y=YOLO Mode"
        ]
        
        for i, text in enumerate(info_text):
            y_pos = 30 + i * 25
            cv2.putText(frame, text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    
    def run(self):
        """Main monitoring loop."""
        print("Starting traffic monitoring...")
        print("Controls:")
        print("  Q = Quit")
        print("  R = Reset hourly count") 
        print("  M = Toggle Motion Detection mode")
        print("  Y = Switch to YOLO Vehicle Detection mode")
        
        # Show preview for 3 seconds
        print("Showing preview for 3 seconds...")
        for _ in range(3):
            frame = self.capture_screen()
            vehicles = self.detect_vehicles(frame)
            self.draw_overlays(frame, vehicles, self.jam_detected)
            
            cv2.imshow('Traffic Camera Monitor', frame)
            cv2.waitKey(1000)  # 1 second
            
            if cv2.getWindowProperty('Traffic Camera Monitor', cv2.WND_PROP_VISIBLE) < 1:
                return
        
        print("Starting continuous monitoring...")
        
        while True:
            start_time = time.time()
            
            # Capture and process frame
            frame = self.capture_screen()
            
            # Try YOLO detection first
            vehicles = self.detect_vehicles(frame)
            
            # If no vehicles detected, try motion detection
            if len(vehicles) == 0 and not self.detect_any_object:
                vehicles = self.detect_moving_objects(frame)
            
            # Check for line crossings
            crossings = self.check_line_crossing(vehicles)
            
            # Update counts
            if crossings > 0:
                self.vehicle_count += crossings
                self.hourly_count += crossings
                
                # Log to CSV
                for i in range(crossings):
                    vehicle_number = self.vehicle_count - crossings + i + 1
                    status = "JAM" if self.jam_detected else "Normal"
                    notes = "High density detected" if self.jam_detected else ""
                    self.log_to_csv(vehicle_number, status, notes)
            
            # Check for traffic jam
            jam_detected = self.check_traffic_jam(len(vehicles))
            
            # Check hourly reset
            self.check_hourly_reset()
            
            # Update tracking
            self.previous_centroids = [v['centroid'] for v in vehicles]
            
            # Draw overlays and display
            self.draw_overlays(frame, vehicles, jam_detected)
            cv2.imshow('Traffic Camera Monitor', frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q'):
                break
            elif key == ord('r') or key == ord('R'):
                self.hourly_count = 0
                print("Reset hourly count")
            elif key == ord('m') or key == ord('M'):
                # Toggle motion detection mode
                self.detect_any_object = not self.detect_any_object
                mode = "Motion Detection" if self.detect_any_object else "YOLO Vehicle Detection"
                print(f"Switched to: {mode}")
            elif key == ord('y') or key == ord('Y'):
                # Force YOLO mode
                self.detect_any_object = False
                print("Switched to: YOLO Vehicle Detection")
            
            # Maintain configured FPS for better detection
            elapsed = time.time() - start_time
            target_frame_time = 1.0 / self.target_fps
            if elapsed < target_frame_time:
                time.sleep(target_frame_time - elapsed)
        
        cv2.destroyAllWindows()
        print(f"Monitoring stopped. Final count: {self.vehicle_count} vehicles")
        print(f"Data saved to: {self.csv_filename}")

def main():
    """Main entry point."""
    try:
        analyzer = TrafficAnalyzer()
        analyzer.run()
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
