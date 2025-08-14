import cv2
import numpy as np
import os
import csv

# --- Patch ROI extraction function for grid-based patches ---
def get_patch_rois(image, top_left, bottom_right, rows=4, cols=6, roi_frac=0.5):
    x0, y0 = top_left
    x1, y1 = bottom_right
    patch_w = (x1 - x0) / cols
    patch_h = (y1 - y0) / rows
    rois = []
    for r in range(rows):
        for c in range(cols):
            px = x0 + c * patch_w
            py = y0 + r * patch_h
            cx = px + patch_w / 2
            cy = py + patch_h / 2
            roi_w = patch_w * roi_frac
            roi_h = patch_h * roi_frac
            x_start = int(cx - roi_w / 2)
            x_end = int(cx + roi_w / 2)
            y_start = int(cy - roi_h / 2)
            y_end = int(cy + roi_h / 2)
            roi = image[y_start:y_end, x_start:x_end]
            mean = np.mean(roi, axis=(0, 1))
            std = np.std(roi, axis=(0, 1))
            rois.append({'roi': roi, 'mean': mean, 'std': std, 'rect': (x_start, y_start, x_end, y_end)})
    return rois

# --- Manual patch ROI extraction function ---
def get_manual_patch_rois(image, patch_rectangles, roi_frac=0.8):
    """
    Extract ROIs from manually defined rectangles
    patch_rectangles: list of (x1, y1, x2, y2) tuples defining patch boundaries
    roi_frac: fraction of the patch to use as ROI (0.8 = 80% of patch area)
    """
    rois = []
    for rect in patch_rectangles:
        x1, y1, x2, y2 = rect
        # Ensure coordinates are in correct order
        x_start, x_end = min(x1, x2), max(x1, x2)
        y_start, y_end = min(y1, y2), max(y1, y2)
        
        # Calculate ROI as a fraction of the patch
        patch_w = x_end - x_start
        patch_h = y_end - y_start
        roi_w = int(patch_w * roi_frac)
        roi_h = int(patch_h * roi_frac)
        
        # Center the ROI within the patch
        roi_x_start = x_start + (patch_w - roi_w) // 2
        roi_y_start = y_start + (patch_h - roi_h) // 2
        roi_x_end = roi_x_start + roi_w
        roi_y_end = roi_y_start + roi_h
        
        roi = image[roi_y_start:roi_y_end, roi_x_start:roi_x_end]
        if roi.size > 0:  # Check if ROI is valid
            mean = np.mean(roi, axis=(0, 1))
            std = np.std(roi, axis=(0, 1))
            rois.append({
                'roi': roi, 
                'mean': mean, 
                'std': std, 
                'rect': (roi_x_start, roi_y_start, roi_x_end, roi_y_end),
                'patch_rect': rect
            })
    return rois

# --- Mouse callback for selecting corners ---
points = []
current_rect = None
drawing = False

def click_event(event, x, y, flags, param):
    global points, current_rect, drawing
    if event == cv2.EVENT_LBUTTONDOWN:
        if not drawing:
            drawing = True
            current_rect = [x, y, x, y]
        else:
            current_rect[2] = x
            current_rect[3] = y
            points.append(tuple(current_rect))
            drawing = False
            current_rect = None

# --- Main script ---
def main():
    global points, current_rect, drawing
    
    import sys
    if len(sys.argv) < 2:
        print("Usage: python manual_patch_stats.py <image_path> [mode]")
        print("Modes:")
        print("  grid    - Select 2 corners for grid-based patches (default)")
        print("  manual  - Manually select individual patches")
        return
    
    img_path = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "grid"
    
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: Could not load image {img_path}")
        return
        
    display_scale = 0.25  # Change this value to fit your screen (e.g., 0.2, 0.3, etc.)
    disp = cv2.resize(img, (0, 0), fx=display_scale, fy=display_scale)
    
    if mode == "grid":
        # Original grid-based mode
        cv2.namedWindow('Select 2 corners: TL then BR')
        cv2.setMouseCallback('Select 2 corners: TL then BR', click_event)
        print("Click TOP-LEFT then BOTTOM-RIGHT corner of the colorchecker, then press any key.")
        
        while True:
            temp = disp.copy()
            for pt in points:
                cv2.circle(temp, (pt[0], pt[1]), 5, (0, 0, 255), -1)
            cv2.imshow('Select 2 corners: TL then BR', temp)
            if len(points) >= 2:
                cv2.rectangle(temp, points[0][:2], points[1][:2], (0, 255, 0), 2)
                cv2.imshow('Select 2 corners: TL then BR', temp)
            key = cv2.waitKey(1)
            if key != -1 and len(points) >= 2:
                break
        cv2.destroyAllWindows()
        
        # Map display points back to original image coordinates
        top_left_disp, bottom_right_disp = points[0][:2], points[1][:2]
        top_left = (int(top_left_disp[0] / display_scale), int(top_left_disp[1] / display_scale))
        bottom_right = (int(bottom_right_disp[0] / display_scale), int(bottom_right_disp[1] / display_scale))
        rois = get_patch_rois(img, top_left, bottom_right)
        
    elif mode == "manual":
        # New manual patch selection mode
        cv2.namedWindow('Manual Patch Selection')
        cv2.setMouseCallback('Manual Patch Selection', click_event)
        print("Manual patch selection mode:")
        print("- Click and drag to draw rectangles around patches")
        print("- Press 'r' to reset all patches")
        print("- Press 'd' to delete last patch")
        print("- Press 'Enter' or 'Space' to finish")
        print("- Press 'q' to quit")
        
        while True:
            temp = disp.copy()
            
            # Draw completed patches
            for i, rect in enumerate(points):
                x1, y1, x2, y2 = rect
                cv2.rectangle(temp, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(temp, str(i+1), (x1+5, y1+20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Draw current rectangle being drawn
            if drawing and current_rect:
                cv2.rectangle(temp, (current_rect[0], current_rect[1]), 
                            (current_rect[2], current_rect[3]), (0, 0, 255), 2)
            
            cv2.imshow('Manual Patch Selection', temp)
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                cv2.destroyAllWindows()
                return
            elif key == ord('r'):
                points.clear()
                current_rect = None
                drawing = False
            elif key == ord('d') and points:
                points.pop()
            elif key in [13, 32]:  # Enter or Space
                break
        
        cv2.destroyAllWindows()
        
        if not points:
            print("No patches selected. Exiting.")
            return
        
        # Map display coordinates back to original image coordinates
        original_coords = []
        for rect in points:
            x1, y1, x2, y2 = rect
            orig_x1 = int(x1 / display_scale)
            orig_y1 = int(y1 / display_scale)
            orig_x2 = int(x2 / display_scale)
            orig_y2 = int(y2 / display_scale)
            original_coords.append((orig_x1, orig_y1, orig_x2, orig_y2))
        
        rois = get_manual_patch_rois(img, original_coords)
        
    else:
        print(f"Unknown mode: {mode}")
        return
    
    # Draw ROI grid overlay for confirmation
    overlay = img.copy()
    for i, roi in enumerate(rois):
        x0, y0, x1, y1 = roi['rect']
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (255, 0, 0), 2)
        cv2.putText(overlay, str(i+1), (x0+5, y0+20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    
    overlay_disp = cv2.resize(overlay, (0, 0), fx=display_scale, fy=display_scale)
    cv2.imshow('ROI Overlay', overlay_disp)
    print("Press any key to continue...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    # Print stats
    csv_rows = []
    for idx, roi in enumerate(rois):
        mean = roi['mean']
        std = roi['std']
        print(f"Patch {idx+1:2d}: Mean (B,G,R) = {mean.round(2)}, Std (B,G,R) = {std.round(2)}")
        csv_rows.append([
            idx+1,
            float(mean[0]), float(mean[1]), float(mean[2]),
            float(std[0]), float(std[1]), float(std[2])
        ])
    
    # Save to CSV
    base = os.path.splitext(os.path.basename(img_path))[0]
    csv_path = os.path.join(os.path.dirname(img_path), f"{base}_patch_stats.csv")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Patch', 'mean_1', 'mean_2', 'mean_3', 'std_1', 'std_2', 'std_3'])
        writer.writerows(csv_rows)
    print(f"Saved patch stats to {csv_path}")

if __name__ == '__main__':
    main() 