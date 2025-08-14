import cv2
import numpy as np
from typing import List, Tuple, Union

def split_subimages(img: np.ndarray, grid_shape=(2, 3)) -> List[np.ndarray]:
    """Split an image into subimages based on a grid shape (rows, cols)."""
    h, w = img.shape[:2]
    rows, cols = grid_shape
    sub_h, sub_w = h // rows, w // cols
    subimages = []
    for r in range(rows):
        for c in range(cols):
            sub = img[r*sub_h:(r+1)*sub_h, c*sub_w:(c+1)*sub_w]
            subimages.append(sub)
    return subimages

def align_to_reference(subimages: List[np.ndarray], ref_idx: int = 2) -> List[np.ndarray]:
    """Align all subimages to the reference subimage using ORB + RANSAC + warpAffine."""
    aligned = []
    ref = subimages[ref_idx]
    ref_gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(1000)
    kp_ref, des_ref = orb.detectAndCompute(ref_gray, None)
    for idx, img in enumerate(subimages):
        if idx == ref_idx:
            aligned.append(ref)
            continue
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kp, des = orb.detectAndCompute(img_gray, None)
        if des is None or des_ref is None or len(kp) < 4 or len(kp_ref) < 4:
            aligned.append(img)
            continue
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = matcher.match(des, des_ref)
        if len(matches) < 4:
            aligned.append(img)
            continue
        src_pts = np.float32([kp[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp_ref[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        M, mask = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC)
        if M is not None:
            warped = cv2.warpAffine(img, M, (ref.shape[1], ref.shape[0]))
            aligned.append(warped)
        else:
            aligned.append(img)
    return aligned

def composite_average(aligned_subimages: List[np.ndarray]) -> np.ndarray:
    """Compute the average composite of aligned subimages."""
    stack = np.stack(aligned_subimages, axis=0).astype(np.float32)
    avg = np.mean(stack, axis=0)
    return np.clip(avg, 0, 255).astype(np.uint8)

def align_compound_subimages(
    img: Union[str, np.ndarray],
    grid_shape: Tuple[int, int] = (2, 3),
    ref_idx: int = 2
) -> Tuple[List[np.ndarray], np.ndarray]:
    """
    Split a compound optic image into subimages, align them to the center, and return both the aligned list and a composite average.
    Args:
        img: File path or loaded image (BGR, np.ndarray)
        grid_shape: (rows, cols) of subimage grid
        ref_idx: Index of reference subimage (default: center)
    Returns:
        (aligned_subimages, composite_image)
    """
    if isinstance(img, str):
        img = cv2.imread(img)
    subimages = split_subimages(img, grid_shape)
    aligned = align_to_reference(subimages, ref_idx)
    composite = composite_average(aligned)
    return aligned, composite

# Example usage
def main():
    import sys
    import matplotlib.pyplot as plt
    if len(sys.argv) < 2:
        print("Usage: python align_compound_subimages.py <image_path>")
        return
    img_path = sys.argv[1]
    aligned, composite = align_compound_subimages(img_path)
    # Show results
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for i, ax in enumerate(axes.flat):
        ax.imshow(cv2.cvtColor(aligned[i], cv2.COLOR_BGR2RGB))
        ax.set_title(f'Aligned {i+1}')
        ax.axis('off')
    plt.figure()
    plt.imshow(cv2.cvtColor(composite, cv2.COLOR_BGR2RGB))
    plt.title('Composite Average')
    plt.axis('off')
    plt.show()

if __name__ == '__main__':
    main() 