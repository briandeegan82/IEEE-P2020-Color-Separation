import cv2
import numpy as np
import os
import csv
from align_compound_subimages import align_compound_subimages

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

# --- Mouse callback for selecting corners ---
points = []
def click_event(event, x, y, flags, param):
    global points
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))

def select_roi_on_display(img, display_scale=0.25):
    global points
    points = []
    disp = cv2.resize(img, (0, 0), fx=display_scale, fy=display_scale)
    cv2.namedWindow('Select 2 corners: TL then BR')
    cv2.setMouseCallback('Select 2 corners: TL then BR', click_event)
    print("Click TOP-LEFT then BOTTOM-RIGHT corner of the colorchecker, then press any key.")
    while True:
        temp = disp.copy()
        for pt in points:
            cv2.circle(temp, pt, 5, (0, 0, 255), -1)
        cv2.imshow('Select 2 corners: TL then BR', temp)
        if len(points) >= 2:
            cv2.rectangle(temp, points[0], points[1], (0, 255, 0), 2)
            cv2.imshow('Select 2 corners: TL then BR', temp)
        key = cv2.waitKey(1)
        if key != -1 and len(points) >= 2:
            break
    cv2.destroyAllWindows()
    # Map display points back to original image coordinates
    top_left_disp, bottom_right_disp = points[0], points[1]
    top_left = (int(top_left_disp[0] / display_scale), int(top_left_disp[1] / display_scale))
    bottom_right = (int(bottom_right_disp[0] / display_scale), int(bottom_right_disp[1] / display_scale))
    return top_left, bottom_right, display_scale

def show_roi_grid_overlay(img, rois, display_scale=0.25):
    overlay = img.copy()
    for roi in rois:
        x0, y0, x1, y1 = roi['rect']
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (255, 0, 0), 2)
    overlay_disp = cv2.resize(overlay, (0, 0), fx=display_scale, fy=display_scale)
    cv2.imshow('ROI Grid Overlay', overlay_disp)
    print("Press any key to continue...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def main():
    import sys
    if len(sys.argv) < 2:
        print("Usage: python compound_colorchecker_workflow.py <image_path>")
        return
    img_path = sys.argv[1]
    # Step 1: Align compound subimages
    aligned_subimages, composite = align_compound_subimages(img_path)
    # Step 2: Let user select ROI on composite
    top_left, bottom_right, display_scale = select_roi_on_display(composite)
    # Step 3: For each aligned subimage, extract patch ROIs and calculate stats
    all_stats = []
    for idx, subimg in enumerate(aligned_subimages):
        rois = get_patch_rois(subimg, top_left, bottom_right)
        # Show overlay for first subimage only
        if idx == 0:
            show_roi_grid_overlay(subimg, rois, display_scale)
        for patch_idx, roi in enumerate(rois):
            mean = roi['mean']
            std = roi['std']
            for chan in range(3):
                all_stats.append([
                    idx+1, patch_idx+1, chan+1, float(mean[chan]), float(std[chan])
                ])
    # Step 4: Save to CSV
    base = os.path.splitext(os.path.basename(img_path))[0]
    csv_path = os.path.join(os.path.dirname(img_path), f"{base}_compound_patch_stats.csv")
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['subimage', 'patch', 'channel', 'mean', 'std'])
        writer.writerows(all_stats)
    print(f"Saved patch stats to {csv_path}")

if __name__ == '__main__':
    main() 