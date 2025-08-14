import numpy as np
import os
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from align_compound_subimages import align_compound_subimages
import cv2

# Hardcoded channel mapping from user table, sorted by wavelength
CHANNEL_MAP = [
    {"channel": 6, "subimage": 3, "color": "blue", "wavelength": 405},
    {"channel": 9, "subimage": 4, "color": "blue", "wavelength": 430},
    {"channel": 3, "subimage": 2, "color": "green", "wavelength": 525},
    {"channel": 5, "subimage": 3, "color": "green", "wavelength": 570},
    {"channel": 8, "subimage": 4, "color": "green", "wavelength": 550},
    {"channel": 13, "subimage": 6, "color": "green", "wavelength": 560},
    {"channel": 11, "subimage": 5, "color": "blue", "wavelength": 490},
    {"channel": 14, "subimage": 6, "color": "blue", "wavelength": 450},
    {"channel": 2, "subimage": 2, "color": "red", "wavelength": 630},
    {"channel": 7, "subimage": 4, "color": "red", "wavelength": 650},
    {"channel": 12, "subimage": 6, "color": "red", "wavelength": 685},
    {"channel": 4, "subimage": 3, "color": "red", "wavelength": 710},
    {"channel": 10, "subimage": 5, "color": "red", "wavelength": 735},
    {"channel": 1, "subimage": 1, "color": "red", "wavelength": 850},
]
CHANNEL_MAP = sorted(CHANNEL_MAP, key=lambda x: x['wavelength'])
COLOR_IDX = {'red': 2, 'green': 1, 'blue': 0}  # 0-based for BGR
COLOR_LABEL = {'red': 'Red', 'green': 'Green', 'blue': 'Blue'}


def get_patch_rects(top_left, bottom_right, rows=4, cols=6, roi_frac=0.5):
    x0, y0 = top_left
    x1, y1 = bottom_right
    patch_w = (x1 - x0) / cols
    patch_h = (y1 - y0) / rows
    rects = []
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
            rects.append((x_start, y_start, x_end, y_end))
    return rects

class PatchDistanceGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Patch Distance Metrics GUI")
        self.img = None
        self.rects = None
        self.patch_count = 24
        self.patches = list(range(1, 25))
        self.aligned_subimages = None
        self.stats = None  # Will be filled after alignment and ROI selection
        self._build_gui()

    def _build_gui(self):
        frm = ttk.Frame(self.root)
        frm.pack(fill=tk.BOTH, expand=True)
        # File selection
        filefrm = ttk.Frame(frm)
        filefrm.pack(fill=tk.X, pady=2)
        ttk.Button(filefrm, text="Select Image", command=self.load_image).pack(side=tk.LEFT, padx=2)
        self.file_label = ttk.Label(filefrm, text="No file loaded")
        self.file_label.pack(side=tk.LEFT, padx=8)
        # Results (top right, large font)
        self.result_label = ttk.Label(filefrm, text="", anchor='e', justify='right', font=("Arial", 14, "bold"))
        self.result_label.pack(side=tk.RIGHT, padx=8, fill=tk.X, expand=True)
        # Controls
        ctrlfrm = ttk.Frame(frm)
        ctrlfrm.pack(fill=tk.X, pady=2)
        # Patch 1 controls
        ttk.Label(ctrlfrm, text="Patch 1: Patch").pack(side=tk.LEFT)
        self.patch1_cb = ttk.Combobox(ctrlfrm, width=4, state='readonly', values=self.patches)
        self.patch1_cb.pack(side=tk.LEFT, padx=2)
        # Patch 1 channel selection
        ttk.Label(ctrlfrm, text="Channel").pack(side=tk.LEFT)
        self.channel1_vars = []
        self.channel1_checks = []
        self.channel1_frame = ttk.Frame(ctrlfrm)
        self.channel1_frame.pack(side=tk.LEFT, padx=2)
        for i, ch in enumerate(CHANNEL_MAP):
            var = tk.IntVar()
            label = f"{ch['wavelength']} nm ({ch['color']}, sub {ch['subimage']})"
            cb = tk.Checkbutton(self.channel1_frame, text=label, variable=var)
            cb.pack(anchor='w')
            self.channel1_vars.append(var)
            self.channel1_checks.append(cb)
        # Patch 2 controls
        ttk.Label(ctrlfrm, text="Patch 2: Patch").pack(side=tk.LEFT)
        self.patch2_cb = ttk.Combobox(ctrlfrm, width=4, state='readonly', values=self.patches)
        self.patch2_cb.pack(side=tk.LEFT, padx=2)
        # Patch 2 channel selection
        ttk.Label(ctrlfrm, text="Channel").pack(side=tk.LEFT)
        self.channel2_vars = []
        self.channel2_checks = []
        self.channel2_frame = ttk.Frame(ctrlfrm)
        self.channel2_frame.pack(side=tk.LEFT, padx=2)
        for i, ch in enumerate(CHANNEL_MAP):
            var = tk.IntVar()
            label = f"{ch['wavelength']} nm ({ch['color']}, sub {ch['subimage']})"
            cb = tk.Checkbutton(self.channel2_frame, text=label, variable=var)
            cb.pack(anchor='w')
            self.channel2_vars.append(var)
            self.channel2_checks.append(cb)
        ttk.Button(ctrlfrm, text="Compute", command=self.compute_metrics).pack(side=tk.LEFT, padx=8)
        # Image and histogram display
        img_hist_frame = ttk.Frame(frm)
        img_hist_frame.pack(fill=tk.BOTH, expand=True)
        # Image display
        self.fig, self.ax = plt.subplots(figsize=(6, 4))
        self.canvas = FigureCanvasTkAgg(self.fig, master=img_hist_frame)
        self.canvas.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        # Histogram display
        self.hist_fig, self.hist_axes = plt.subplots(1, 1, figsize=(4, 3))
        self.hist_canvas = FigureCanvasTkAgg(self.hist_fig, master=img_hist_frame)
        self.hist_canvas.get_tk_widget().pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    def load_image(self):
        path = filedialog.askopenfilename(filetypes=[('Image files', '*.jpg;*.png;*.jpeg;*.bmp')])
        if not path:
            return
        aligned, composite = align_compound_subimages(path)
        self.img = composite
        self.aligned_subimages = aligned
        self.file_label.config(text=os.path.basename(path))
        self.result_label.config(text="Click two corners on the image window to define ROI.")
        self.show_image_and_get_roi()

    def show_image_and_get_roi(self):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.imshow(cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB))
        ax.set_title('Click TOP-LEFT then BOTTOM-RIGHT of colorchecker')
        ax.axis('off')
        pts = plt.ginput(2, timeout=0)
        plt.close(fig)
        self.ax.clear()
        self.ax.imshow(cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB))
        self.ax.set_title('ROI selected')
        self.ax.axis('off')
        if len(pts) == 2:
            top_left = (int(pts[0][0]), int(pts[0][1]))
            bottom_right = (int(pts[1][0]), int(pts[1][1]))
            self.rects = get_patch_rects(top_left, bottom_right)
            for idx, (x0, y0, x1, y1) in enumerate(self.rects):
                self.ax.add_patch(plt.Rectangle((x0, y0), x1-x0, y1-y0, fill=False, edgecolor='cyan', linewidth=1))
                self.ax.text(x0+2, y0+12, str(idx+1), color='yellow', fontsize=9, weight='bold', va='top', ha='left', bbox=dict(facecolor='black', alpha=0.3, edgecolor='none', boxstyle='round,pad=0.1'))
            self.ax.axis('off')
            self.fig.canvas.draw()
            self.result_label.config(text="ROI set. Calculating patch stats...")
            self.compute_patch_stats()
            self.result_label.config(text="ROI set. Now select patches and channels.")
        else:
            self.result_label.config(text="ROI selection cancelled.")

    def compute_patch_stats(self):
        # Compute mean and std for each subimage, patch, and channel
        self.stats = {}
        for sub_idx, subimg in enumerate(self.aligned_subimages):
            for patch_idx, (x0, y0, x1, y1) in enumerate(self.rects):
                roi = subimg[y0:y1, x0:x1]
                for ch in range(1, 4):  # 1-based for BGR
                    vals = roi[..., ch-1].ravel()
                    mean = float(np.mean(vals))
                    std = float(np.std(vals))
                    self.stats[(sub_idx+1, patch_idx+1, ch)] = (mean, std)

    def get_selected_channels(self, which):
        if which == 1:
            vars = self.channel1_vars
        else:
            vars = self.channel2_vars
        selected = [i for i, v in enumerate(vars) if v.get()]
        return selected

    def compute_metrics(self):
        if self.stats is None or self.rects is None or self.aligned_subimages is None:
            messagebox.showerror("Error", "Please load image and select ROI.")
            return
        try:
            patch1 = int(self.patch1_cb.get())
            patch2 = int(self.patch2_cb.get())
        except Exception:
            messagebox.showerror("Error", "Please select patch numbers.")
            return
        sel1 = self.get_selected_channels(1)
        sel2 = self.get_selected_channels(2)
        if len(sel1) == 0 or len(sel2) == 0:
            messagebox.showerror("Error", "Please select at least one channel for each patch.")
            return
        if len(sel1) != len(sel2):
            messagebox.showerror("Error", "Please select the same number of channels for each patch.")
            return
        vec1 = []
        vec2 = []
        std1s = []
        std2s = []
        labels = []
        separations = []
        for i1, i2 in zip(sel1, sel2):
            ch1 = CHANNEL_MAP[i1]
            ch2 = CHANNEL_MAP[i2]
            mean1, std1 = self.stats[(ch1['subimage'], patch1, COLOR_IDX[ch1['color']] + 1)]
            mean2, std2 = self.stats[(ch2['subimage'], patch2, COLOR_IDX[ch2['color']] + 1)]
            vec1.append(mean1)
            vec2.append(mean2)
            std1s.append(std1)
            std2s.append(std2)
            labels.append(f"{ch1['wavelength']} nm" if ch1['wavelength'] == ch2['wavelength'] else f"{ch1['wavelength']}|{ch2['wavelength']} nm")
            pooled_std = np.sqrt((std1 ** 2 + std2 ** 2) / 2)
            sep = abs(mean1 - mean2) / pooled_std if pooled_std > 0 else float('nan')
            separations.append(sep)
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        std1s = np.array(std1s)
        std2s = np.array(std2s)
        absdiff = np.abs(vec1 - vec2)
        euclidean = np.linalg.norm(vec1 - vec2)
        # Mahalanobis distance
        pooled_var = (std1s ** 2 + std2s ** 2) / 2
        try:
            inv_cov = np.diag(1.0 / pooled_var)
            mahalanobis = np.sqrt((vec1 - vec2).T @ inv_cov @ (vec1 - vec2))
            mahal_str = f"Mahalanobis distance: {mahalanobis:.4f}"
        except Exception:
            mahal_str = "Mahalanobis distance: N/A"
        # Overall noise-referred separation
        pooled_std_vec = np.sqrt(np.mean(pooled_var))
        overall_sep = euclidean / pooled_std_vec if pooled_std_vec > 0 else float('nan')
        result = f"Patch 1: {patch1}, Patch 2: {patch2}\n"
        for idx, (m1, s1, m2, s2, label, sep) in enumerate(zip(vec1, std1s, vec2, std2s, labels, separations)):
            result += f"  Channel {idx+1} ({label}): Patch1 Mean={m1:.2f}, Std={s1:.2f} | Patch2 Mean={m2:.2f}, Std={s2:.2f} | AbsDiff={absdiff[idx]:.2f} | Sep={sep:.2f}\n"
        result += f"Euclidean distance: {euclidean:.4f}\n{mahal_str}\nOverall noise-referred separation: {overall_sep:.2f}"
        self.result_label.config(text=result)
        match = all(CHANNEL_MAP[i1]['wavelength'] == CHANNEL_MAP[i2]['wavelength'] and CHANNEL_MAP[i1]['color'] == CHANNEL_MAP[i2]['color'] for i1, i2 in zip(sel1, sel2))
        if match:
            self.plot_patch_histograms_multi(patch1, patch2, sel1, sel2)
        else:
            self.hist_fig.clf()
            self.hist_canvas.draw()

    def plot_patch_histograms_multi(self, patch1, patch2, sel1, sel2):
        n = len(sel1)
        self.hist_fig.clf()
        fig, axes = plt.subplots(n, 1, figsize=(4, 3*n), num=self.hist_fig.number)
        if n == 1:
            axes = [axes]
        for idx, (i1, i2) in enumerate(zip(sel1, sel2)):
            ch = CHANNEL_MAP[i1]
            roi1 = self.rects[patch1-1]
            roi2 = self.rects[patch2-1]
            img1 = self.aligned_subimages[ch['subimage']-1]
            img2 = self.aligned_subimages[ch['subimage']-1] if ch == CHANNEL_MAP[i2] else self.aligned_subimages[CHANNEL_MAP[i2]['subimage']-1]
            patch1_img = img1[roi1[1]:roi1[3], roi1[0]:roi1[2]]
            patch2_img = img2[roi2[1]:roi2[3], roi2[0]:roi2[2]]
            color = {'red': 'r', 'green': 'g', 'blue': 'b'}[ch['color']]
            label = f"{ch['wavelength']} nm {ch['color']}"
            vals1 = patch1_img[..., COLOR_IDX[ch['color']]].ravel()
            vals2 = patch2_img[..., COLOR_IDX[ch['color']]].ravel()
            bin_edges = np.arange(0, 256, 5)
            axes[idx].hist(vals1, bins=bin_edges, alpha=0.5, color=color, label=f'Patch {patch1}')
            axes[idx].hist(vals2, bins=bin_edges, alpha=0.5, color=color, label=f'Patch {patch2}', histtype='step')
            axes[idx].set_title(f'{label} Histogram')
            axes[idx].set_xlim(0, 255)
            axes[idx].legend()
        self.hist_fig.tight_layout()
        self.hist_canvas.draw()

if __name__ == '__main__':
    root = tk.Tk()
    app = PatchDistanceGUI(root)
    def on_closing():
        plt.close('all')
        root.quit()
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop() 