# Traffic Camera Analysis MVP

A simple Python application that monitors live traffic camera feeds via screen capture, counts vehicles crossing a detection line, and logs data to CSV files.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Setup Traffic Camera Feed
1. Open a traffic camera feed in your web browser (e.g., Marietta city traffic cams)
2. Make sure the camera feed is visible on your screen
3. Note the position and size of the camera feed window

### 3. Configure Screen Region
Edit `config.txt` to match your camera feed location:
```
CAMERA_ID=CAM_Main_St_Roswell
SCREEN_REGION=100,100,800,600
DETECTION_LINE_Y=400
```

- `SCREEN_REGION`: x,y,width,height coordinates of camera feed on screen
- `DETECTION_LINE_Y`: Y coordinate where the detection line should be drawn (across the road)

### 4. Run the Application
```bash
python main.py
```

### 5. Monitor and Control
- The program shows a preview window with vehicle detections
- Press 'Q' to quit
- Press 'R' to reset hourly count
- Data is automatically saved to `output/traffic_log_[CAMERA_ID]_[DATE].csv`

## Output CSV Format

| Camera_ID | Timestamp | Vehicle_Number | Hourly_Count | Status | Notes |
|-----------|-----------|----------------|--------------|--------|-------|
| CAM_Main_St_Roswell | 2025-10-13 08:00:15 | 1 | 1 | Normal | |
| CAM_Main_St_Roswell | 2025-10-13 08:00:42 | 2 | 2 | Normal | |
| CAM_Main_St_Roswell | 2025-10-13 08:15:30 | 45 | 45 | JAM | High density detected |

## Features

- **Screen Capture**: Monitors any traffic camera feed visible on your screen
- **Vehicle Detection**: Uses YOLOv8 to detect cars, trucks, buses, and motorcycles
- **Line Crossing**: Counts vehicles crossing a virtual detection line
- **Traffic Jam Detection**: Identifies congestion (>10 vehicles for >30 seconds)
- **CSV Logging**: Automatic data logging with timestamps
- **Hourly Counts**: Tracks vehicle counts per hour with automatic reset

## Configuration Options

- `CAMERA_ID`: Unique identifier for the camera
- `SCREEN_REGION`: Coordinates of camera feed on screen (x,y,width,height)
- `DETECTION_LINE_Y`: Y coordinate for the detection line

## Troubleshooting

1. **No vehicles detected**: Check that the screen region captures the road area
2. **False counts**: Adjust the detection line Y coordinate
3. **Poor performance**: Reduce screen region size or lower detection frequency

## Multiple Cameras

To monitor multiple cameras, run separate instances with different configurations:
1. Copy `config.txt` to `config_cam2.txt`
2. Modify the camera ID and screen region
3. Run: `python main.py config_cam2.txt`
