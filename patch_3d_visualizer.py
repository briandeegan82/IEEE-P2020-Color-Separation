import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import tkinter as tk
from tkinter import filedialog
import os

def load_patch_data(csv_path):
    """Load patch data from CSV file."""
    try:
        df = pd.read_csv(csv_path)
        print(f"Loaded data with {len(df)} rows")
        print(f"Columns: {list(df.columns)}")
        return df
    except Exception as e:
        print(f"Error loading file: {e}")
        return None

def detect_file_type(df):
    """Detect the type of CSV file based on its columns."""
    if 'patch1' in df.columns and 'patch2' in df.columns:
        return 'comparison'
    elif 'subimage' in df.columns and 'patch' in df.columns and 'channel' in df.columns:
        return 'compound_patch'
    elif 'Patch' in df.columns and any(col.startswith('mean_') for col in df.columns):
        return 'simple_patch'
    else:
        return 'unknown'

def create_3d_patch_plot(df, plot_type='scatter'):
    """
    Create 3D visualization of patch data.
    
    Parameters:
    df: DataFrame with patch data
    plot_type: 'scatter' for scatter plot, 'surface' for surface plot
    """
    file_type = detect_file_type(df)
    print(f"Detected file type: {file_type}")
    
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    if file_type == 'comparison':
        create_comparison_3d_plot(df, ax)
    elif file_type == 'compound_patch':
        create_compound_patch_3d_plot(df, ax)
    elif file_type == 'simple_patch':
        create_simple_patch_3d_plot(df, ax)
    else:
        create_generic_3d_plot(df, ax)
    
    plt.tight_layout()
    return fig, ax

def create_compound_patch_3d_plot(df, ax):
    """Create 3D plot from compound patch data (subimage, patch, channel format)."""
    # Group by subimage and patch to get mean values for each channel
    patch_data = {}
    
    for _, row in df.iterrows():
        subimage = row['subimage']
        patch = row['patch']
        channel = row['channel']
        mean_val = row['mean']
        
        if (subimage, patch) not in patch_data:
            patch_data[(subimage, patch)] = {}
        patch_data[(subimage, patch)][channel] = mean_val
    
    # Extract coordinates for 3D plot
    x_data, y_data, z_data = [], [], []
    colors = []
    
    for (subimage, patch), channels in patch_data.items():
        if len(channels) >= 3:  # Need at least 3 channels for 3D
            x_data.append(channels.get(1, 0))
            y_data.append(channels.get(2, 0))
            z_data.append(channels.get(3, 0))
            colors.append(subimage)  # Color by subimage
    
    if x_data:
        scatter = ax.scatter(x_data, y_data, z_data, 
                           c=colors, 
                           cmap='viridis', 
                           s=50, 
                           alpha=0.7)
        
        ax.set_xlabel('Channel 1')
        ax.set_ylabel('Channel 2')
        ax.set_zlabel('Channel 3')
        ax.set_title('3D Color Space - Compound Patch Data')
        
        # Set axis limits to 0-255
        ax.set_xlim(0, 255)
        ax.set_ylim(0, 255)
        ax.set_zlim(0, 255)
        
        # Add colorbar
        plt.colorbar(scatter, ax=ax, shrink=0.5, aspect=20, label='Subimage')
        
        # Add patch labels for some points
        for i, (subimage, patch) in enumerate(patch_data.keys()):
            if i % 5 == 0:  # Label every 5th point to avoid clutter
                ax.text(x_data[i], y_data[i], z_data[i], f'P{patch}', 
                       fontsize=8, ha='center', va='bottom')
    else:
        print("No valid 3-channel data found")

def create_simple_patch_3d_plot(df, ax):
    """Create 3D plot from simple patch data (Patch, mean_1, mean_2, mean_3 format)."""
    # Extract mean values for each channel
    mean_cols = [col for col in df.columns if col.startswith('mean_')]
    
    if len(mean_cols) >= 3:
        x_data = df[mean_cols[0]].values
        y_data = df[mean_cols[1]].values
        z_data = df[mean_cols[2]].values
        patch_numbers = df['Patch'].values
        
        scatter = ax.scatter(x_data, y_data, z_data, 
                           c=patch_numbers, 
                           cmap='viridis', 
                           s=50, 
                           alpha=0.7)
        
        ax.set_xlabel(mean_cols[0])
        ax.set_ylabel(mean_cols[1])
        ax.set_zlabel(mean_cols[2])
        ax.set_title('3D Color Space - Simple Patch Data')
        
        # Set axis limits to 0-255
        ax.set_xlim(0, 255)
        ax.set_ylim(0, 255)
        ax.set_zlim(0, 255)
        
        # Add colorbar
        plt.colorbar(scatter, ax=ax, shrink=0.5, aspect=20, label='Patch Number')
        
        # Add patch labels
        for i, patch_num in enumerate(patch_numbers):
            if i % 3 == 0:  # Label every 3rd point
                ax.text(x_data[i], y_data[i], z_data[i], f'P{patch_num}', 
                       fontsize=8, ha='center', va='bottom')
    else:
        print("Not enough mean columns found for 3D visualization")

def create_comparison_3d_plot(df, ax):
    """Create 3D plot from comparison data."""
    # Look for channel columns to determine the color space
    channel_cols = [col for col in df.columns if col.startswith('channel_') and 'abs_diff' in col]
    
    if len(channel_cols) >= 3:
        # We have channel data, let's try to reconstruct patch positions
        print(f"Found channel columns: {channel_cols}")
        
        # For now, let's create a visualization based on the comparison distances
        # We'll use the first three channels as coordinates
        x_data = df['euclidean_distance'].values
        y_data = df['mahalanobis_distance'].values if 'mahalanobis_distance' in df.columns else df['euclidean_distance'].values
        z_data = df[channel_cols[0]].values if len(channel_cols) > 0 else df['euclidean_distance'].values
        
        scatter = ax.scatter(x_data, y_data, z_data, 
                           c=df['euclidean_distance'], 
                           cmap='viridis', 
                           s=50, 
                           alpha=0.7)
        
        ax.set_xlabel('Euclidean Distance')
        ax.set_ylabel('Mahalanobis Distance' if 'mahalanobis_distance' in df.columns else 'Euclidean Distance')
        ax.set_zlabel(f'Channel {channel_cols[0].split("_")[1]} Difference' if len(channel_cols) > 0 else 'Euclidean Distance')
        ax.set_title('3D Patch Comparison Visualization')
        
        # Add colorbar
        plt.colorbar(scatter, ax=ax, shrink=0.5, aspect=20)
        
    else:
        print("No channel data found. Creating basic distance plot...")
        x_data = df['patch1'].values
        y_data = df['patch2'].values
        z_data = df['euclidean_distance'].values
        
        scatter = ax.scatter(x_data, y_data, z_data, 
                           c=df['euclidean_distance'], 
                           cmap='viridis', 
                           s=50, 
                           alpha=0.7)
        
        ax.set_xlabel('Patch 1')
        ax.set_ylabel('Patch 2')
        ax.set_zlabel('Euclidean Distance')
        ax.set_title('3D Patch Comparison Visualization')

def create_generic_3d_plot(df, ax):
    """Create 3D plot from generic data."""
    # Try to find columns that might represent color channels
    possible_channels = []
    for col in df.columns:
        if any(keyword in col.lower() for keyword in ['mean', 'channel', 'r', 'g', 'b', 'h', 's', 'v']):
            possible_channels.append(col)
    
    if len(possible_channels) >= 3:
        x_col, y_col, z_col = possible_channels[:3]
        x_data = df[x_col].values
        y_data = df[y_col].values
        z_data = df[z_col].values
        
        scatter = ax.scatter(x_data, y_data, z_data, 
                           c=df[x_col], 
                           cmap='viridis', 
                           s=50, 
                           alpha=0.7)
        
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_zlabel(z_col)
        ax.set_title('3D Patch Color Space Visualization')
        
        # Set axis limits to 0-255
        ax.set_xlim(0, 255)
        ax.set_ylim(0, 255)
        ax.set_zlim(0, 255)
        
        plt.colorbar(scatter, ax=ax, shrink=0.5, aspect=20)
    else:
        print("Could not identify color channel columns. Using first three numeric columns...")
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) >= 3:
            x_col, y_col, z_col = numeric_cols[:3]
            x_data = df[x_col].values
            y_data = df[y_col].values
            z_data = df[z_col].values
            
            scatter = ax.scatter(x_data, y_data, z_data, 
                               c=df[x_col], 
                               cmap='viridis', 
                               s=50, 
                               alpha=0.7)
            
            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)
            ax.set_zlabel(z_col)
            ax.set_title('3D Patch Data Visualization')
            
            # Set axis limits to 0-255
            ax.set_xlim(0, 255)
            ax.set_ylim(0, 255)
            ax.set_zlim(0, 255)
            
            plt.colorbar(scatter, ax=ax, shrink=0.5, aspect=20)
        else:
            print("Not enough numeric columns for 3D visualization.")

def create_distance_matrix_plot(df):
    """Create separate 2D heatmaps for euclidean and mahalanobis distances."""
    if 'patch1' in df.columns and 'patch2' in df.columns and 'euclidean_distance' in df.columns:
        # Create a distance matrix
        patches = sorted(set(df['patch1'].unique()) | set(df['patch2'].unique()))
        n_patches = len(patches)
        
        # Create euclidean distance matrix
        euclidean_matrix = np.zeros((n_patches, n_patches))
        
        for _, row in df.iterrows():
            i = patches.index(row['patch1'])
            j = patches.index(row['patch2'])
            euclidean_matrix[i, j] = row['euclidean_distance']
            euclidean_matrix[j, i] = row['euclidean_distance']  # Symmetric
        
        # Create figure with subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot euclidean distance heatmap
        im1 = ax1.imshow(euclidean_matrix, cmap='viridis', aspect='auto')
        
        # Set tick labels for euclidean plot
        ax1.set_xticks(range(n_patches))
        ax1.set_yticks(range(n_patches))
        ax1.set_xticklabels(patches)
        ax1.set_yticklabels(patches)
        
        ax1.set_xlabel('Patch Number')
        ax1.set_ylabel('Patch Number')
        ax1.set_title('Euclidean Distance Matrix')
        
        # Add colorbar for euclidean plot
        plt.colorbar(im1, ax=ax1, shrink=0.8, aspect=20)
        
        # Check if mahalanobis distance exists
        if 'mahalanobis_distance' in df.columns:
            # Create mahalanobis distance matrix
            mahalanobis_matrix = np.zeros((n_patches, n_patches))
            
            for _, row in df.iterrows():
                i = patches.index(row['patch1'])
                j = patches.index(row['patch2'])
                mahalanobis_matrix[i, j] = row['mahalanobis_distance']
                mahalanobis_matrix[j, i] = row['mahalanobis_distance']  # Symmetric
            
            # Plot mahalanobis distance heatmap
            im2 = ax2.imshow(mahalanobis_matrix, cmap='plasma', aspect='auto')
            
            # Set tick labels for mahalanobis plot
            ax2.set_xticks(range(n_patches))
            ax2.set_yticks(range(n_patches))
            ax2.set_xticklabels(patches)
            ax2.set_yticklabels(patches)
            
            ax2.set_xlabel('Patch Number')
            ax2.set_ylabel('Patch Number')
            ax2.set_title('Mahalanobis Distance Matrix')
            
            # Add colorbar for mahalanobis plot
            plt.colorbar(im2, ax=ax2, shrink=0.8, aspect=20)
        else:
            # If no mahalanobis distance, show a message
            ax2.text(0.5, 0.5, 'No Mahalanobis Distance\nData Available', 
                    ha='center', va='center', transform=ax2.transAxes, 
                    fontsize=12, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
            ax2.set_title('Mahalanobis Distance Matrix')
            ax2.set_xticks([])
            ax2.set_yticks([])
        
        plt.tight_layout()
        return fig, (ax1, ax2)
    else:
        print("Cannot create distance matrix - missing required columns")
        return None, None

def create_multi_file_3d_plot(dataframes, file_names):
    """
    Create 3D visualization of multiple patch data files on the same graph.
    
    Parameters:
    dataframes: List of DataFrames with patch data
    file_names: List of file names for labeling
    """
    if not dataframes or not file_names:
        print("No data to plot")
        return None, None
    
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # Define colors and markers for different files
    colors = plt.cm.tab10(np.linspace(0, 1, len(dataframes)))
    markers = ['o', 's', '^', 'v', '<', '>', 'D', 'p', '*', 'h', 'H', '+', 'x', '|', '_']
    
    for i, (df, file_name) in enumerate(zip(dataframes, file_names)):
        file_type = detect_file_type(df)
        print(f"Processing {file_name} (type: {file_type})")
        
        # Get marker for this file (cycle through markers if more files than markers)
        marker = markers[i % len(markers)]
        
        if file_type == 'comparison':
            create_comparison_3d_plot_multi(df, ax, colors[i], file_name, marker)
        elif file_type == 'compound_patch':
            create_compound_patch_3d_plot_multi(df, ax, colors[i], file_name, marker)
        elif file_type == 'simple_patch':
            create_simple_patch_3d_plot_multi(df, ax, colors[i], file_name, marker)
        else:
            create_generic_3d_plot_multi(df, ax, colors[i], file_name, marker)
    
    # Set axis limits to 0-255 for consistent scaling
    ax.set_xlim(0, 255)
    ax.set_ylim(0, 255)
    ax.set_zlim(0, 255)
    
    ax.set_title('3D Color Space - Multiple Files Comparison')
    plt.tight_layout()
    return fig, ax

def create_compound_patch_3d_plot_multi(df, ax, color, file_name, marker):
    """Create 3D plot from compound patch data for multi-file visualization."""
    # Group by subimage and patch to get mean values for each channel
    patch_data = {}
    
    for _, row in df.iterrows():
        subimage = row['subimage']
        patch = row['patch']
        channel = row['channel']
        mean_val = row['mean']
        
        if (subimage, patch) not in patch_data:
            patch_data[(subimage, patch)] = {}
        patch_data[(subimage, patch)][channel] = mean_val
    
    # Extract coordinates for 3D plot
    x_data, y_data, z_data = [], [], []
    
    for (subimage, patch), channels in patch_data.items():
        if len(channels) >= 3:  # Need at least 3 channels for 3D
            x_data.append(channels.get(1, 0))
            y_data.append(channels.get(2, 0))
            z_data.append(channels.get(3, 0))
    
    if x_data:
        scatter = ax.scatter(x_data, y_data, z_data, 
                           c=[color] * len(x_data), 
                           s=50, 
                           alpha=0.7,
                           marker=marker,
                           label=file_name)
        
        ax.set_xlabel('Channel 1')
        ax.set_ylabel('Channel 2')
        ax.set_zlabel('Channel 3')

def create_simple_patch_3d_plot_multi(df, ax, color, file_name, marker):
    """Create 3D plot from simple patch data for multi-file visualization."""
    # Extract mean values for each channel
    mean_cols = [col for col in df.columns if col.startswith('mean_')]
    
    if len(mean_cols) >= 3:
        x_data = df[mean_cols[0]].values
        y_data = df[mean_cols[1]].values
        z_data = df[mean_cols[2]].values
        
        scatter = ax.scatter(x_data, y_data, z_data, 
                           c=[color] * len(x_data), 
                           s=50, 
                           alpha=0.7,
                           marker=marker,
                           label=file_name)
        
        ax.set_xlabel(mean_cols[0])
        ax.set_ylabel(mean_cols[1])
        ax.set_zlabel(mean_cols[2])

def create_comparison_3d_plot_multi(df, ax, color, file_name, marker):
    """Create 3D plot from comparison data for multi-file visualization."""
    # Look for channel columns to determine the color space
    channel_cols = [col for col in df.columns if col.startswith('channel_') and 'abs_diff' in col]
    
    if len(channel_cols) >= 3:
        x_data = df['euclidean_distance'].values
        y_data = df['mahalanobis_distance'].values if 'mahalanobis_distance' in df.columns else df['euclidean_distance'].values
        z_data = df[channel_cols[0]].values if len(channel_cols) > 0 else df['euclidean_distance'].values
        
        scatter = ax.scatter(x_data, y_data, z_data, 
                           c=[color] * len(x_data), 
                           s=50, 
                           alpha=0.7,
                           marker=marker,
                           label=file_name)
        
        ax.set_xlabel('Euclidean Distance')
        ax.set_ylabel('Mahalanobis Distance' if 'mahalanobis_distance' in df.columns else 'Euclidean Distance')
        ax.set_zlabel(f'Channel {channel_cols[0].split("_")[1]} Difference' if len(channel_cols) > 0 else 'Euclidean Distance')
    else:
        x_data = df['patch1'].values
        y_data = df['patch2'].values
        z_data = df['euclidean_distance'].values
        
        scatter = ax.scatter(x_data, y_data, z_data, 
                           c=[color] * len(x_data), 
                           s=50, 
                           alpha=0.7,
                           marker=marker,
                           label=file_name)
        
        ax.set_xlabel('Patch 1')
        ax.set_ylabel('Patch 2')
        ax.set_zlabel('Euclidean Distance')

def create_generic_3d_plot_multi(df, ax, color, file_name, marker):
    """Create 3D plot from generic data for multi-file visualization."""
    # Try to find columns that might represent color channels
    possible_channels = []
    for col in df.columns:
        if any(keyword in col.lower() for keyword in ['mean', 'channel', 'r', 'g', 'b', 'h', 's', 'v']):
            possible_channels.append(col)
    
    if len(possible_channels) >= 3:
        x_col, y_col, z_col = possible_channels[:3]
        x_data = df[x_col].values
        y_data = df[y_col].values
        z_data = df[z_col].values
        
        scatter = ax.scatter(x_data, y_data, z_data, 
                           c=[color] * len(x_data), 
                           s=50, 
                           alpha=0.7,
                           marker=marker,
                           label=file_name)
        
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_zlabel(z_col)
    else:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) >= 3:
            x_col, y_col, z_col = numeric_cols[:3]
            x_data = df[x_col].values
            y_data = df[y_col].values
            z_data = df[z_col].values
            
            scatter = ax.scatter(x_data, y_data, z_data, 
                               c=[color] * len(x_data), 
                               s=50, 
                               alpha=0.7,
                               marker=marker,
                               label=file_name)
            
            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)
            ax.set_zlabel(z_col)

def main():
    # File dialog to select CSV
    root = tk.Tk()
    root.withdraw()
    
    # Ask user what type of visualization they want
    print("\nVisualization Options:")
    print("1. 3D Scatter Plot (Single File)")
    print("2. Distance Matrix Heatmap")
    print("3. Both (Single File)")
    print("4. 3D Scatter Plot (Multiple Files)")
    print("5. Both (Multiple Files)")
    
    choice = input("Enter your choice (1-5): ").strip()
    
    if choice in ['4', '5']:
        # Multiple file selection
        print("Select multiple patch data CSV files...")
        csv_paths = filedialog.askopenfilenames(filetypes=[('CSV files', '*.csv')])
        
        if not csv_paths:
            print("No files selected.")
            return
        
        # Load all data
        dataframes = []
        file_names = []
        
        for csv_path in csv_paths:
            df = load_patch_data(csv_path)
            if df is not None:
                dataframes.append(df)
                file_names.append(os.path.splitext(os.path.basename(csv_path))[0])
        
        if not dataframes:
            print("No valid data loaded.")
            return
        
        # Create multi-file 3D plot
        fig_3d, ax_3d = create_multi_file_3d_plot(dataframes, file_names)
        
        # Add legend
        ax_3d.legend()
        
        # Save 3D plot
        base_name = "_".join(file_names[:3]) + "_multi_3d_plot.png"  # Use first 3 names
        plot_path = base_name
        plt.figure(fig_3d.number)
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Multi-file 3D plot saved to: {plot_path}")
        
        if choice == '5':
            # For multiple files, we can only create distance matrices for the first file
            print("Note: Distance matrix will be created for the first file only.")
            df = dataframes[0]
            file_name = file_names[0]
            
            # Create distance matrix
            fig_matrix, axes_matrix = create_distance_matrix_plot(df)
            if fig_matrix is not None:
                # Save distance matrix
                matrix_path = f"{file_name}_distance_matrix.png"
                plt.figure(fig_matrix.number)
                plt.savefig(matrix_path, dpi=300, bbox_inches='tight')
                print(f"Distance matrices saved to: {matrix_path}")
    
    else:
        # Single file selection
        print("Select a patch data CSV file...")
        csv_path = filedialog.askopenfilename(filetypes=[('CSV files', '*.csv')])
        
        if not csv_path:
            print("No file selected.")
            return
        
        # Load data
        df = load_patch_data(csv_path)
        if df is None:
            return
        
        if choice in ['1', '3']:
            # Create 3D plot
            fig_3d, ax_3d = create_3d_patch_plot(df, 'scatter')
            
            # Save 3D plot
            base_name = os.path.splitext(os.path.basename(csv_path))[0]
            plot_path = f"{base_name}_3d_plot.png"
            plt.figure(fig_3d.number)
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"3D plot saved to: {plot_path}")
        
        if choice in ['2', '3']:
            # Create distance matrix
            fig_matrix, axes_matrix = create_distance_matrix_plot(df)
            if fig_matrix is not None:
                # Save distance matrix
                base_name = os.path.splitext(os.path.basename(csv_path))[0]
                matrix_path = f"{base_name}_distance_matrix.png"
                plt.figure(fig_matrix.number)
                plt.savefig(matrix_path, dpi=300, bbox_inches='tight')
                print(f"Distance matrices saved to: {matrix_path}")
    
    # Show plots
    plt.show()

if __name__ == '__main__':
    main() 