# can be run with ttt3r conda environment

import cv2
import numpy as np
import sys

PATH = "../data/session_20260202_142323_e62b3e07/frame/"

def check_alignment(rgb_path, depth_path, alpha=0.5):
    window_name = "RGB-Depth Alignment Check"
    
    try:
        rgb = cv2.imread(rgb_path)
        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)

        if rgb is None or depth is None:
            print(f"ERROR: Could not read files.\n  RGB: {rgb_path}\n  Depth: {depth_path}")
            return

        # Depth Pre-processing
        if depth.dtype == np.uint16:
            max_val = depth.max() if depth.max() > 0 else 1
            depth_vis = (depth / max_val * 255).astype(np.uint8)
        else:
            depth_vis = depth

        depth_colormap = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)

        # Resize if necessary
        if rgb.shape[:2] != depth_colormap.shape[:2]:
            print(f"Resizing depth from {depth.shape[:2]} to {rgb.shape[:2]}")
            depth_colormap = cv2.resize(depth_colormap, (rgb.shape[1], rgb.shape[0]))

        blended = cv2.addWeighted(rgb, alpha, depth_colormap, 1 - alpha, 0)
        
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 800, 600)

        print(">>> Preview active. Controls:")
        print("    - Press 'ESC' or click 'X' to close current image")
        print("    - Press 'Ctrl+C' in terminal to force quit")

        while True:
            cv2.imshow(window_name, blended)
            
            # Listen for 10ms
            key = cv2.waitKey(10) & 0xFF
            
            # ESC key or Window 'X' clicked
            if key == 27:
                print(">>> Window closed via ESC.")
                break
            
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                print(">>> Window closed via 'X'.")
                break

    except KeyboardInterrupt:
        print("\n[TERMINATED] Ctrl+C detected. Exiting...")
        cv2.destroyAllWindows()
        sys.exit(0)
    finally:
        cv2.destroyAllWindows()
        # Brief wait to ensure UI thread cleans up
        cv2.waitKey(1)

# Execution
RGB_PATH = PATH + "000000_rgb.jpg"
DEPTH_PATH = PATH + "000000_depth.png"
check_alignment(RGB_PATH, DEPTH_PATH)