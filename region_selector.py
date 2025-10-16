#!/usr/bin/env python3
"""
Interactive Screen Region Selector
Click and drag to select the area for traffic monitoring
"""

import cv2
import numpy as np
import mss
import tkinter as tk
from tkinter import messagebox
import json

class RegionSelector:
    def __init__(self):
        self.start_point = None
        self.end_point = None
        self.drawing = False
        self.selection = None
        
    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse events for region selection."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_point = (x, y)
            
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                self.end_point = (x, y)
                
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.end_point = (x, y)
            if self.start_point and self.end_point:
                # Ensure we have a valid rectangle
                x1, y1 = self.start_point
                x2, y2 = self.end_point
                if x1 != x2 and y1 != y2:
                    self.selection = {
                        'left': min(x1, x2),
                        'top': min(y1, y2),
                        'width': abs(x2 - x1),
                        'height': abs(y2 - y1)
                    }

    def select_region(self):
        """Interactive region selection."""
        print("Starting region selector...")
        print("Instructions:")
        print("1. Click and drag to select the traffic camera area")
        print("2. Press ENTER to confirm selection")
        print("3. Press ESC to cancel")
        
        # Capture full screen
        with mss.mss() as sct:
            # Get primary monitor
            monitor = sct.monitors[1]  # Primary monitor
            
            # Capture screenshot
            screenshot = sct.grab(monitor)
            img = np.array(screenshot)
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            
            # Create window
            cv2.namedWindow('Select Traffic Camera Region', cv2.WINDOW_NORMAL)
            cv2.setMouseCallback('Select Traffic Camera Region', self.mouse_callback)
            
            # Scale down if image is too large
            height, width = img.shape[:2]
            if width > 1920:
                scale = 1920 / width
                new_width = int(width * scale)
                new_height = int(height * scale)
                img = cv2.resize(img, (new_width, new_height))
                self.scale_factor = scale
            else:
                self.scale_factor = 1.0
            
            cv2.resizeWindow('Select Traffic Camera Region', img.shape[1], img.shape[0])
            
            while True:
                # Create display image
                display_img = img.copy()
                
                # Draw current selection
                if self.start_point and self.end_point and self.drawing:
                    cv2.rectangle(display_img, self.start_point, self.end_point, (0, 255, 0), 2)
                    
                # Draw confirmed selection
                if self.selection:
                    x = int(self.selection['left'] / self.scale_factor)
                    y = int(self.selection['top'] / self.scale_factor)
                    w = int(self.selection['width'] / self.scale_factor)
                    h = int(self.selection['height'] / self.scale_factor)
                    cv2.rectangle(display_img, (x, y), (x + w, y + h), (0, 255, 0), 3)
                    
                    # Add text
                    cv2.putText(display_img, f"Region: {x},{y} ({w}x{h})", 
                               (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Add instructions
                cv2.putText(display_img, "Click and drag to select region", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.putText(display_img, "Press ENTER to confirm, ESC to cancel", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                
                cv2.imshow('Select Traffic Camera Region', display_img)
                
                key = cv2.waitKey(1) & 0xFF
                if key == 13:  # ENTER
                    if self.selection:
                        break
                elif key == 27:  # ESC
                    self.selection = None
                    break
            
            cv2.destroyAllWindows()
            
            if self.selection:
                # Convert back to original coordinates
                self.selection['left'] = int(self.selection['left'] / self.scale_factor)
                self.selection['top'] = int(self.selection['top'] / self.scale_factor)
                self.selection['width'] = int(self.selection['width'] / self.scale_factor)
                self.selection['height'] = int(self.selection['height'] / self.scale_factor)
                
                return self.selection
            else:
                return None

def update_config_with_region(region):
    """Update config.txt with the selected region."""
    try:
        # Read existing config
        config_lines = []
        try:
            with open('config.txt', 'r') as f:
                config_lines = f.readlines()
        except:
            pass
        
        # Update or add SCREEN_REGION
        updated = False
        for i, line in enumerate(config_lines):
            if line.strip().startswith('SCREEN_REGION='):
                config_lines[i] = f"SCREEN_REGION={region['left']},{region['top']},{region['width']},{region['height']}\n"
                updated = True
                break
        
        if not updated:
            config_lines.append(f"SCREEN_REGION={region['left']},{region['top']},{region['width']},{region['height']}\n")
        
        # Write updated config
        with open('config.txt', 'w') as f:
            f.writelines(config_lines)
            
        print(f"Updated config.txt with region: {region}")
        return True
        
    except Exception as e:
        print(f"Error updating config: {e}")
        return False

def main():
    """Main function to run region selector."""
    print("Traffic Camera Region Selector")
    print("=" * 40)
    
    selector = RegionSelector()
    region = selector.select_region()
    
    if region:
        print(f"\nSelected region:")
        print(f"  Left: {region['left']}")
        print(f"  Top: {region['top']}")
        print(f"  Width: {region['width']}")
        print(f"  Height: {region['height']}")
        
        # Ask about detection line
        print(f"\nNow set the detection line Y coordinate.")
        print(f"This should be across the road where vehicles will cross.")
        print(f"Valid range: 0 to {region['height']-1}")
        
        try:
            detection_y = int(input(f"Enter detection line Y (0-{region['height']-1}): "))
            if detection_y < 0 or detection_y >= region['height']:
                detection_y = region['height'] // 2
                print(f"Invalid input, using middle: {detection_y}")
        except:
            detection_y = region['height'] // 2
            print(f"Invalid input, using middle: {detection_y}")
        
        # Update config
        if update_config_with_region(region):
            # Also update detection line
            try:
                with open('config.txt', 'r') as f:
                    lines = f.readlines()
                
                updated = False
                for i, line in enumerate(lines):
                    if line.strip().startswith('DETECTION_LINE_Y='):
                        lines[i] = f"DETECTION_LINE_Y={detection_y}\n"
                        updated = True
                        break
                
                if not updated:
                    lines.append(f"DETECTION_LINE_Y={detection_y}\n")
                
                with open('config.txt', 'w') as f:
                    f.writelines(lines)
                    
                print(f"Updated detection line to Y={detection_y}")
                
            except Exception as e:
                print(f"Error updating detection line: {e}")
        
        print("\nConfiguration updated successfully!")
        print("You can now run: python main.py")
        
    else:
        print("Region selection cancelled.")

if __name__ == "__main__":
    main()
