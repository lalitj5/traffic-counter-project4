#!/usr/bin/env python3
"""
Interactive Detection Line Selector
Click on the image to set where the detection line should be
"""

import cv2
import mss
import numpy as np

def select_detection_line():
    """Interactive line selection."""
    print("Detection Line Selector")
    print("=" * 30)
    print("Instructions:")
    print("1. Click where you want the detection line to be")
    print("2. Press ENTER to confirm")
    print("3. Press ESC to cancel")
    
    # Read config to get screen region
    config = {}
    try:
        with open('config.txt', 'r') as f:
            for line in f:
                line = line.strip()
                if line and '=' in line and not line.startswith('#'):
                    key, value = line.split('=', 1)
                    config[key.strip()] = value.strip()
    except:
        print("Could not read config.txt")
        return
    
    # Parse screen region
    region_str = config.get('SCREEN_REGION', '61,837,530,298')
    region_parts = [int(x) for x in region_str.split(',')]
    region = {
        'top': region_parts[1],
        'left': region_parts[0], 
        'width': region_parts[2],
        'height': region_parts[3]
    }
    
    # Capture screen
    with mss.mss() as sct:
        screenshot = sct.grab(region)
        img = np.array(screenshot)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    
    # Mouse callback
    selected_y = None
    
    def mouse_callback(event, x, y, flags, param):
        nonlocal selected_y
        if event == cv2.EVENT_LBUTTONDOWN:
            selected_y = y
            print(f"Selected Y position: {y}")
    
    # Show image
    cv2.namedWindow('Select Detection Line', cv2.WINDOW_NORMAL)
    cv2.setMouseCallback('Select Detection Line', mouse_callback)
    
    # Current line position
    current_y = int(config.get('DETECTION_LINE_Y', '149'))
    
    while True:
        display_img = img.copy()
        
        # Draw current line
        cv2.line(display_img, (0, current_y), (img.shape[1], current_y), (0, 255, 0), 2)
        cv2.putText(display_img, f"Current Line: Y={current_y}", 
                   (10, current_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Draw selected line
        if selected_y is not None:
            cv2.line(display_img, (0, selected_y), (img.shape[1], selected_y), (0, 255, 255), 3)
            cv2.putText(display_img, f"New Line: Y={selected_y}", 
                       (10, selected_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # Add instructions
        cv2.putText(display_img, "Click to set detection line", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(display_img, "Press ENTER to confirm, ESC to cancel", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        cv2.imshow('Select Detection Line', display_img)
        
        key = cv2.waitKey(1) & 0xFF
        if key == 13:  # ENTER
            if selected_y is not None:
                break
        elif key == 27:  # ESC
            selected_y = None
            break
    
    cv2.destroyAllWindows()
    
    if selected_y is not None:
        # Update config file
        try:
            with open('config.txt', 'r') as f:
                lines = f.readlines()
            
            updated = False
            for i, line in enumerate(lines):
                if line.strip().startswith('DETECTION_LINE_Y='):
                    lines[i] = f"DETECTION_LINE_Y={selected_y}\n"
                    updated = True
                    break
            
            if not updated:
                lines.append(f"DETECTION_LINE_Y={selected_y}\n")
            
            with open('config.txt', 'w') as f:
                f.writelines(lines)
            
            print(f"\nSuccessfully updated detection line to Y={selected_y}")
            print("Run 'python main.py' to start monitoring with new line position!")
            
        except Exception as e:
            print(f"Error updating config: {e}")
    else:
        print("Line selection cancelled.")

if __name__ == "__main__":
    select_detection_line()
