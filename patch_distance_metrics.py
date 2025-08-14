import numpy as np
import csv
import os
import tkinter as tk
from tkinter import filedialog

def load_patch_stats(csv_path):
    """Load patch stats from CSV into a dict: {(subimage, patch, channel): (mean, std)}"""
    stats = {}
    with open(csv_path, 'r', newline='') as f:
        reader = csv.DictReader(f)
        # Check if this is a format with subimages or without
        first_row = next(reader)
        f.seek(0)  # Reset file pointer
        reader = csv.DictReader(f)  # Recreate reader
        
        if 'subimage' in first_row:
            # Format with subimages: subimage,patch,channel,mean,std
            for row in reader:
                key = (int(row['subimage']), int(row['patch']), int(row['channel']))
                stats[key] = (float(row['mean']), float(row['std']))
        else:
            # Format without subimages: Patch,mean_1,mean_2,mean_3,std_1,std_2,std_3
            for row in reader:
                patch = int(row['Patch'])
                # For files without subimages, we'll use subimage=0 to indicate no subimage
                for channel in [1, 2, 3]:
                    key = (0, patch, channel)  # subimage=0 for no subimage
                    mean_key = f'mean_{channel}'
                    std_key = f'std_{channel}'
                    stats[key] = (float(row[mean_key]), float(row[std_key]))
    
    return stats

def get_patch_vector(stats, subimage, patch, channels):
    """Return mean vector for given subimage, patch, and list of channels."""
    return np.array([stats[(subimage, patch, ch)][0] for ch in channels])

def get_patch_cov(stats, subimage, patch, channels):
    """Return diagonal covariance matrix for given subimage, patch, and channels (using std)."""
    stds = np.array([stats[(subimage, patch, ch)][1] for ch in channels])
    return np.diag(stds**2)

def compare_all_patches(stats, subimage, channels, output_path):
    """Compare every patch with every other patch and save results to CSV."""
    keys = list(stats.keys())
    patches = sorted(set(k[1] for k in keys if k[0] == subimage))
    
    results = []
    
    for i, patch1 in enumerate(patches):
        for j, patch2 in enumerate(patches):
            if i < j:  # Only compare each pair once (avoid duplicates and self-comparisons)
                # Get vectors
                v1 = get_patch_vector(stats, subimage, patch1, channels)
                v2 = get_patch_vector(stats, subimage, patch2, channels)
                
                # Calculate distances
                euclidean = np.linalg.norm(v1 - v2)
                absdiff = np.abs(v1 - v2)
                
                # Mahalanobis distance
                try:
                    cov1 = get_patch_cov(stats, subimage, patch1, channels)
                    cov2 = get_patch_cov(stats, subimage, patch2, channels)
                    S_pooled = (cov1 + cov2) / 2
                    invS = np.linalg.inv(S_pooled)
                    mahal = np.sqrt((v1 - v2).T @ invS @ (v1 - v2))
                except np.linalg.LinAlgError:
                    mahal = float('nan')
                
                # Store results
                result = {
                    'patch1': patch1,
                    'patch2': patch2,
                    'euclidean_distance': euclidean,
                    'mahalanobis_distance': mahal
                }
                
                # Add per-channel differences
                for ch_idx, ch in enumerate(channels):
                    result[f'channel_{ch}_abs_diff'] = absdiff[ch_idx]
                
                results.append(result)
    
    # Save to CSV
    if results:
        with open(output_path, 'w', newline='') as f:
            fieldnames = ['patch1', 'patch2', 'euclidean_distance', 'mahalanobis_distance']
            # Add channel difference columns
            for ch in channels:
                fieldnames.append(f'channel_{ch}_abs_diff')
            
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        
        print(f"Results saved to: {output_path}")
        print(f"Total comparisons: {len(results)}")
    else:
        print("No comparisons to save.")

def main():
    # File dialog to select CSV
    root = tk.Tk()
    root.withdraw()
    print("Select a patch stats CSV file...")
    csv_path = filedialog.askopenfilename(filetypes=[('CSV files', '*.csv')])
    if not csv_path:
        print("No file selected.")
        return
    
    stats = load_patch_stats(csv_path)
    
    # Get available subimages, patches, channels
    keys = list(stats.keys())
    subimages = sorted(set(k[0] for k in keys))
    patches = sorted(set(k[1] for k in keys))
    channels = sorted(set(k[2] for k in keys))
    
    # Check if this is a file without subimages
    if subimages == [0]:
        print("No subimages detected - this file contains single image data")
        subimage = 0
    else:
        print(f"Available subimages: {subimages}")
        print(f"Available patches: {patches}")
        print(f"Available channels: {channels}")
        # User selects subimage
        subimage = int(input(f"Select subimage number {subimages}: "))
    
    # Ask user what they want to do
    print("\nOptions:")
    print("1. Compare two specific patches")
    print("2. Compare all patches with each other (save to CSV)")
    
    choice = input("Enter your choice (1 or 2): ").strip()
    
    if choice == "1":
        # Original functionality
        patch1 = int(input(f"Select first patch number {patches}: "))
        patch2 = int(input(f"Select second patch number {patches}: "))
        
        ch_input = input(f"Select channels to compare (comma separated, or 'all'): ")
        if ch_input.strip().lower() == 'all':
            chs = channels
        else:
            chs = [int(x) for x in ch_input.split(',')]
        
        # Get vectors
        v1 = get_patch_vector(stats, subimage, patch1, chs)
        v2 = get_patch_vector(stats, subimage, patch2, chs)
        print(f"Patch {patch1} mean: {v1}")
        print(f"Patch {patch2} mean: {v2}")
        
        # Euclidean distance
        euclidean = np.linalg.norm(v1 - v2)
        print(f"Euclidean distance: {euclidean:.4f}")
        
        # Per-channel absolute difference
        absdiff = np.abs(v1 - v2)
        print(f"Per-channel absolute difference: {absdiff}")
        
        # Mahalanobis distance (if possible)
        cov1 = get_patch_cov(stats, subimage, patch1, chs)
        cov2 = get_patch_cov(stats, subimage, patch2, chs)
        S_pooled = (cov1 + cov2) / 2
        try:
            invS = np.linalg.inv(S_pooled)
            mahal = np.sqrt((v1 - v2).T @ invS @ (v1 - v2))
            print(f"Mahalanobis distance: {mahal:.4f}")
        except np.linalg.LinAlgError:
            print("Mahalanobis distance: Covariance matrix not invertible (try different channels or check data)")
    
    elif choice == "2":
        # New functionality - compare all patches
        ch_input = input(f"Select channels to compare (comma separated, or 'all'): ")
        if ch_input.strip().lower() == 'all':
            chs = channels
        else:
            chs = [int(x) for x in ch_input.split(',')]
        
        # Get output file path
        base_name = os.path.splitext(os.path.basename(csv_path))[0]
        output_path = f"{base_name}_patch_comparisons.csv"
        
        print(f"Comparing all patches using channels: {chs}")
        compare_all_patches(stats, subimage, chs, output_path)
    
    else:
        print("Invalid choice. Please run the program again.")

if __name__ == '__main__':
    main() 