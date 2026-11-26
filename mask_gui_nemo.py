#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Author: Dr Dwiyoga Nugroho, Research Center Oceanography BRIN
# Version: 26-Nov-2026
# Made in CERFACS-Toulouse, France
"""
NEMO INDO36 Mask Editor (Tkinter + Matplotlib)
Updated with:
- Strict Domain Clipping: Coastline only displays within grid limits
- Remove Trapped Seas (fills isolated water bodies)
- Remove Narrow Straits (plugs 1-cell wide water channels)
- Rectangle Fill: Select an area to set as all land or all sea
"""

import sys
import os
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox

from netCDF4 import Dataset
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.colors import ListedColormap
from matplotlib.widgets import RectangleSelector

# For advanced grid cleaning
from scipy.ndimage import label

# Optional speed-up for nearest-neighbor queries
try:
    from scipy.spatial import cKDTree  # type: ignore
except Exception:
    cKDTree = None  # noqa: N816

# Polygon point-in-polygon without shapely dependency
from matplotlib.path import Path


class NemoMaskEditor:
    def __init__(self, master, nc_path=None, coastline_path=None, auto_load_coastline=True):
        self.master = master
        self.master.title("NEMO INDO36 Mask Editor")

        self.mode_var = tk.StringVar(value="toggle")
        self.status_var = tk.StringVar(value="Ready")

        # Coastline state
        self.coast_polygons = []
        self.coastline_path = coastline_path

        # Grid state
        self.lon = None
        self.lat = None
        self._nn_tree = None
        self._nn_flat_ij = None

        # Matplotlib UI state
        self.nav_toolbar = None
        self.fig = None
        self.ax = None
        self.canvas = None
        self.im = None     
        self.mesh = None   
        self.rect_selector = None

        if nc_path is None:
            nc_path = filedialog.askopenfilename(
                title="Select NEMO mask NetCDF file",
                filetypes=[("NetCDF files", "*.nc")]
            )
            if not nc_path:
                master.destroy()
                return

        self.nc_path = nc_path

        try:
            self.ds = Dataset(self.nc_path, "r+")
        except Exception as e:
            messagebox.showerror("Error", str(e))
            master.destroy()
            return

        if "mask_rho" not in self.ds.variables:
            messagebox.showerror("Error", "mask_rho not found!")
            master.destroy()
            return

        self.mask_original = np.array(self.ds.variables["mask_rho"][:], dtype=int)
        self.mask = self.mask_original.copy()
        self.ny, self.nx = self.mask.shape

        self._load_lon_lat()
        self._build_nn_tree()
        self._build_gui()
        self._create_plot()
        self.master.protocol('WM_DELETE_WINDOW', self.on_quit)
        if auto_load_coastline and self.coastline_path:
            self.open_coastline_shapefile(self.coastline_path)

    # ---------------------------------------------------
    # GUI LAYOUT
    # ---------------------------------------------------
    def _build_gui(self):
        menubar = tk.Menu(self.master)
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Open NEMO temporary mask...", command=self.open_nc_file)
        file_menu.add_command(label="Open coastline shapefile...", command=self.open_coastline_shapefile)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.on_quit)
        menubar.add_cascade(label="File", menu=file_menu)

        tools_menu = tk.Menu(menubar, tearoff=0)
        tools_menu.add_command(label="Fill Trapped Seas", command=self.remove_trapped_seas)
        tools_menu.add_command(label="Remove 1-cell Straits", command=self.remove_narrow_straits)
        tools_menu.add_separator()
        tools_menu.add_command(label="Apply coastline → LAND", command=lambda: self.apply_coastline_to_mask("land_inside"))
        tools_menu.add_command(label="Apply coastline → OCEAN", command=lambda: self.apply_coastline_to_mask("ocean_inside"))
        menubar.add_cascade(label="Tools", menu=tools_menu)

        self.master.config(menu=menubar)

        self.toolbar = tk.Frame(self.master)
        self.toolbar.pack(side=tk.LEFT, fill=tk.Y)

        # Mode buttons
        tk.Radiobutton(self.toolbar, text="🌊 Toggle", variable=self.mode_var, value="toggle", indicatoron=False, width=14, pady=6, command=self.on_mode_change).pack(pady=4)
        tk.Radiobutton(self.toolbar, text="land → sea", variable=self.mode_var, value="land2sea", indicatoron=False, width=14, pady=6, command=self.on_mode_change).pack(pady=4)
        tk.Radiobutton(self.toolbar, text="sea → land", variable=self.mode_var, value="sea2land", indicatoron=False, width=14, pady=6, command=self.on_mode_change).pack(pady=4)
        tk.Radiobutton(self.toolbar, text="🔲 Rect Fill", variable=self.mode_var, value="rect_fill", indicatoron=False, width=14, pady=6, command=self.on_mode_change).pack(pady=4)

        tk.Label(self.toolbar, text="── View ──").pack(pady=6)
        tk.Button(self.toolbar, text="Zoom mode", width=14, command=self.activate_zoom).pack(pady=2)
        tk.Button(self.toolbar, text="Pan mode", width=14, command=self.activate_pan).pack(pady=2)
        tk.Button(self.toolbar, text="Reset view", width=14, command=self.reset_view).pack(pady=2)

        # CLEANING BUTTONS
        tk.Label(self.toolbar, text="── Cleaning ──").pack(pady=6)
        tk.Button(self.toolbar, text="Fill Trapped Seas", width=14, command=self.remove_trapped_seas, bg="#e1f5fe").pack(pady=2)
        tk.Button(self.toolbar, text="Block 1-cell Strait", width=14, command=self.remove_narrow_straits, bg="#e1f5fe").pack(pady=2)

        tk.Label(self.toolbar, text="── Coastline ──").pack(pady=6)
        tk.Button(self.toolbar, text="Load .shp", width=14, command=self.open_coastline_shapefile).pack(pady=2)

        tk.Label(self.toolbar, text="── Actions ──").pack(pady=6)
        tk.Button(self.toolbar, text="Save Mask", width=14, command=self.save_mask, fg="blue").pack(pady=4)
        tk.Button(self.toolbar, text="Reset Mask", width=14, command=self.reset_mask).pack(pady=4)
        tk.Button(self.toolbar, text="Exit", width=14, command=self.on_quit).pack(pady=4)

        tk.Label(self.toolbar, textvariable=self.status_var, wraplength=140, justify="left").pack(pady=10)

        self.frame_plot = tk.Frame(self.master)
        self.frame_plot.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    def on_mode_change(self):
        mode = self.mode_var.get()
        self.status_var.set(f"Mode: {mode}")
        if self.rect_selector:
            self.rect_selector.set_active(mode == "rect_fill")

    # ---------------------------------------------------
    # GRID CLEANING ALGORITHMS
    # ---------------------------------------------------
    def remove_trapped_seas(self):
        """Identify and fill isolated water bodies not connected to the main ocean."""
        structure = [[0,1,0], [1,1,1], [0,1,0]] 
        labeled_array, num_features = label(self.mask, structure=structure)
        
        if num_features <= 1:
            self.status_var.set("No isolated water found.")
            return

        counts = np.bincount(labeled_array.ravel())
        counts[0] = 0 
        main_ocean_idx = counts.argmax()

        self.mask = np.where(labeled_array == main_ocean_idx, 1, 0)
        self._update_mask_artist()
        self.canvas.draw_idle()
        self.status_var.set(f"Filled {num_features - 1} trapped basins.")

    def remove_narrow_straits(self):
        """Find and block 1-cell wide water channels."""
        new_mask = self.mask.copy()
        count = 0
        
        for i in range(1, self.ny - 1):
            for j in range(1, self.nx - 1):
                if self.mask[i, j] == 1:
                    if self.mask[i, j-1] == 0 and self.mask[i, j+1] == 0:
                        new_mask[i, j] = 0
                        count += 1
                    elif self.mask[i-1, j] == 0 and self.mask[i+1, j] == 0:
                        new_mask[i, j] = 0
                        count += 1
                        
        self.mask = new_mask
        self._update_mask_artist()
        self.canvas.draw_idle()
        self.status_var.set(f"Blocked {count} narrow straits.")

    # ---------------------------------------------------
    # LON/LAT LOADING
    # ---------------------------------------------------
    def _load_lon_lat(self):
        lon_candidates = ["lon_rho", "x_rho", "lon", "nav_lon"]
        lat_candidates = ["lat_rho", "y_rho", "lat", "nav_lat"]
        self.lon, self.lat = None, None

        for name in lon_candidates:
            if name in self.ds.variables:
                self.lon = np.array(self.ds.variables[name][:])
                break
        for name in lat_candidates:
            if name in self.ds.variables:
                self.lat = np.array(self.ds.variables[name][:])
                break

    def _build_nn_tree(self):
        self._nn_tree = None
        if self.lon is None or self.lat is None: return
        lonf, latf = np.asarray(self.lon).ravel(), np.asarray(self.lat).ravel()
        ok = np.isfinite(lonf) & np.isfinite(latf)
        ii, jj = np.indices(self.lon.shape)
        pts = np.column_stack([lonf[ok], latf[ok]])
        ij = np.column_stack([ii.ravel()[ok], jj.ravel()[ok]])
        if cKDTree: self._nn_tree = cKDTree(pts); self._nn_flat_ij = ij
        else: self._nn_tree = pts; self._nn_flat_ij = ij

    # ---------------------------------------------------
    # PLOT RENDER
    # ---------------------------------------------------
    def _create_plot(self):
        cmap = ListedColormap(["sandybrown", "steelblue"])
        self.fig = Figure(figsize=(7.5, 6.2), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self._draw_mask(cmap)
        self.ax.set_title("mask_rho (0=Land, 1=Ocean)")
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.frame_plot)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.nav_toolbar = NavigationToolbar2Tk(self.canvas, self.frame_plot)
        self.nav_toolbar.update()
        
        # Initialize Rectangle Selector
        self.rect_selector = RectangleSelector(
            self.ax, 
            self._on_rect_select,
            useblit=True,
            props=dict(facecolor='red', edgecolor='black', alpha=0.3, fill=True),
            interactive=True,
            button=[1]
        )
        self.rect_selector.set_active(False)

        self.fig.canvas.mpl_connect("button_press_event", self.on_click)

    def _on_rect_select(self, eclick, erelease):
        """Logic for Rectangle Fill mode."""
        if self.mode_var.get() != "rect_fill":
            return

        ext = self.rect_selector.extents # [xmin, xmax, ymin, ymax]
        
        choice = messagebox.askyesnocancel("Rectangle Fill", 
                                          "Set area to OCEAN (Yes), LAND (No), or Cancel?")
        
        if choice is None: return
        fill_val = 1 if choice is True else 0
        
        # Identify indices within the drawn rectangle
        mask_indices = (self.lon >= ext[0]) & (self.lon <= ext[1]) & \
                       (self.lat >= ext[2]) & (self.lat <= ext[3])
        
        self.mask[mask_indices] = fill_val
        self._update_mask_artist()
        self.canvas.draw_idle()
        self.status_var.set(f"Rectangle filled with {'Ocean' if fill_val==1 else 'Land'}.")

    def _draw_mask(self, cmap):
        self.ax.clear()
        if self.lon is not None and self.lat is not None:
            self.mesh = self.ax.pcolormesh(self.lon, self.lat, self.mask, shading="nearest", cmap=cmap, vmin=0, vmax=1)
            # Set initial view to grid limits
            self.ax.set_xlim(np.nanmin(self.lon), np.nanmax(self.lon))
            self.ax.set_ylim(np.nanmin(self.lat), np.nanmax(self.lat))
        else:
            self.im = self.ax.imshow(self.mask, origin="lower", interpolation="nearest", cmap=cmap, vmin=0, vmax=1)

    def _update_mask_artist(self):
        if self.mesh: self.mesh.set_array(self.mask.ravel())
        elif self.im: self.im.set_data(self.mask)

    # ---------------------------------------------------
    # HELPERS & ACTIONS
    # ---------------------------------------------------
    def activate_zoom(self): self.nav_toolbar.zoom()
    def activate_pan(self): self.nav_toolbar.pan()
    def reset_view(self): self.nav_toolbar.home()

    def open_nc_file(self):
        messagebox.showinfo('Current workflow', 'Edit the temporary mask opened by the bathymetry generator.')

    def open_coastline_shapefile(self, shp_path=None):
        """Load SEA.shp like the original GUI; filter features to grid extent.

        With no explicit path, display the shapefile chooser (Load .shp button).
        """
        import shapefile
        from pathlib import Path

        if not shp_path:
            shp_path = filedialog.askopenfilename(
                title="Open coastline shapefile",
                initialdir=str(Path(self.coastline_path).parent) if self.coastline_path else os.getcwd(),
                filetypes=[("ESRI Shapefile", "*.shp")]
            )
        if not shp_path:
            return
        if self.lon is None or self.lat is None:
            messagebox.showerror("Error", "Grid longitude/latitude missing.")
            return
        shp_path = str(Path(shp_path).expanduser())
        if not os.path.isfile(shp_path):
            messagebox.showerror("Shapefile missing", f"Cannot find: {shp_path}")
            return
        bbox = (
            float(np.nanmin(self.lon)) - 0.2,
            float(np.nanmin(self.lat)) - 0.2,
            float(np.nanmax(self.lon)) + 0.2,
            float(np.nanmax(self.lat)) + 0.2,
        )
        polygons = []
        try:
            with shapefile.Reader(shp_path) as sf:
                for shp in sf.iterShapes(bbox=bbox):
                    if not shp.points:
                        continue
                    pts = np.asarray(shp.points, dtype=float)
                    parts = list(shp.parts) + [len(pts)]
                    for a, b in zip(parts[:-1], parts[1:]):
                        if b - a >= 2:
                            polygons.append(pts[a:b, :2])
        except Exception as exc:
            messagebox.showerror("Shapefile error", str(exc))
            return
        self.coastline_path = shp_path
        self.coast_polygons = polygons
        self._plot_coastline_overlay()
        self.status_var.set(f"Loaded {len(polygons)} coastline segments from {Path(shp_path).name}")

    def _plot_coastline_overlay(self):
        """Draw coastline and strictly enforce axis limits to grid domain."""
        # Clear existing lines
        for line in list(self.ax.lines):
            line.remove()
            
        for poly in self.coast_polygons:
            self.ax.plot(poly[:, 0], poly[:, 1], color="black", lw=0.7, zorder=3)
        
        # Preserve the current zoom/pan viewport.
        self.canvas.draw_idle()

    def apply_coastline_to_mask(self, mode):
        if not self.coast_polygons:
            messagebox.showwarning("Warning", "No coastline loaded.")
            return
        lonf, latf = self.lon.ravel(), self.lat.ravel()
        pts = np.column_stack([lonf, latf])
        inside = np.zeros(len(pts), dtype=bool)
        for poly in self.coast_polygons:
            inside |= Path(poly).contains_points(pts)
        val = 0 if mode == "land_inside" else 1
        self.mask.ravel()[inside] = val
        self._update_mask_artist()
        self.canvas.draw_idle()

    def on_click(self, event):
        if self.nav_toolbar.mode != "" or self.mode_var.get() == "rect_fill": return
        if event.inaxes != self.ax: return
        if self.mesh:
            if hasattr(self._nn_tree, 'query'):
                dist, idx = self._nn_tree.query([event.xdata, event.ydata])
            else:
                d2 = np.sum((self._nn_tree - [event.xdata, event.ydata])**2,axis=1)
                idx = np.argmin(d2)
            i, j = self._nn_flat_ij[idx]
        else:
            i, j = int(round(event.ydata)), int(round(event.xdata))
        
        if 0 <= i < self.ny and 0 <= j < self.nx:
            self.mask[i, j] = 1 - self.mask[i, j]
            self._update_mask_artist()
            self.canvas.draw_idle()

    def reset_mask(self):
        self.mask = self.mask_original.copy()
        self._update_mask_artist()
        self.canvas.draw_idle()

    def save_mask(self):
        """Persist the edited land-sea mask to the temporary NetCDF file."""
        self.ds.variables["mask_rho"][:] = self.mask.astype("i1")
        self.ds.sync()
        self.mask_original = self.mask.copy()
        self.status_var.set(f"Saved mask to {self.nc_path}")
        messagebox.showinfo("Mask saved", f"Edited mask saved to:\n{self.nc_path}")

    # Backward-compatible alias for older callers.
    def save_to_original(self):
        self.save_mask()

    def on_quit(self):
        if not np.array_equal(self.mask, self.mask_original):
            choice = messagebox.askyesnocancel('Unsaved mask edits',
                'Save the modified mask before closing?\nYes: save and exit; No: discard; Cancel: continue editing.')
            if choice is None:
                return
            if choice:
                self.save_mask()
        try: self.ds.close()
        except Exception: pass
        self.master.destroy()

def main():
    root = tk.Tk()
    NemoMaskEditor(root)
    root.mainloop()

if __name__ == "__main__":
    main()
