"""
Rockfall Data EDA - full, corrected
- Safer DSM windowing + masked reads
- Optional DSM clipping around a known site (lat/lon) with buffer (meters)
- Orthomosaic preview (large-image safe)
- Point cloud: correct boolean masking on record arrays + scaled coords
- Mesh: force Trimesh from OBJ
- Report: guard extract_text None
- Feature extraction: bin LAZ points to grid cells efficiently
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window, from_bounds
from rasterio.warp import calculate_default_transform, reproject, Resampling as WarpResampling

from PIL import Image
Image.MAX_IMAGE_PIXELS = None  # trusted imagery; prevents DecompressionBomb protection from aborting

import laspy
from laspy.compression import LazBackend

import trimesh
from PyPDF2 import PdfReader

import pyproj

# ===============================
# CONFIG
# ===============================
SAMPLE_MODE = True  # Set False for full processing
OUTPUT_DIR = os.path.join("analysis", "outputs")
GRID_CELL_SIZE = 50  # meters

# paths (update as needed)
DSM_PATH = r"D:/Bridgeport_Moreland/DSM/Bridgeport Moreland-dsm.tiff"
ORTHO_PATH = r"D:/Bridgeport_Moreland/Orthomosaic/Bridgeport Moreland-orthomosaic.jpg"
POINTCLOUD_PATH = r"D:/Bridgeport_Moreland/Point Cloud/Bridgeport Moreland-dense_point_cloud.laz"
MESH_PATH = r"D:/Bridgeport_Moreland/Mesh/Bridgeport Moreland-mesh.obj"
REPORT_PATH = r"D:/Bridgeport_Moreland/Report/Bridgeport Moreland-quality_report.pdf"

# Site coordinates to ensure we clip the correct DSM area (your mine center)
SITE_LAT = 33.636389
SITE_LON = -7.018333
CLIP_RADIUS_M = 3000  # clip radius (meters) around site center; adjust as needed

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ===============================
# DIAGNOSTICS
# ===============================
def diagnose_sources(dsm_path, pc_path):
    print("\n--- Running Geospatial Diagnostics ---")
    # DSM
    try:
        with rasterio.open(dsm_path) as src:
            print(f"✅ DSM CRS: {src.crs}")
            print(f"DSM Bounds (xmin, ymin, xmax, ymax): ({src.bounds.left:.2f}, {src.bounds.bottom:.2f}, {src.bounds.right:.2f}, {src.bounds.top:.2f})")
            # show where the site transforms into the DSM CRS
            try:
                transformer = pyproj.Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
                site_x, site_y = transformer.transform(SITE_LON, SITE_LAT)
                print(f"Site (lon,lat) -> DSM CRS (x,y): ({site_x:.2f}, {site_y:.2f})")
            except Exception:
                pass
    except Exception as e:
        print(f"❌ Could not read DSM: {e}")
    # Point Cloud
    try:
        with laspy.open(pc_path) as fh:
            pc_crs_info = "Not specified in header (Older LAS/LAZ format)."
            wkt_string = ""
            if hasattr(fh.header, 'wkt') and fh.header.wkt:
                pc_crs_info = "WKT specified (see below)"
                wkt_string = fh.header.wkt
            print(f"✅ Point Cloud Version: {fh.header.version}")
            print(f"Point Cloud CRS: {pc_crs_info}")
            if wkt_string:
                print(f"Point Cloud WKT: {wkt_string[:200]}...")  # truncated for console
            x_min, y_min = fh.header.x_min, fh.header.y_min
            x_max, y_max = fh.header.x_max, fh.header.y_max
            print(f"Point Cloud Bounds (xmin, ymin, xmax, ymax): ({x_min:.2f}, {y_min:.2f}, {x_max:.2f}, {y_max:.2f})")
    except Exception as e:
        print(f"❌ Could not read Point Cloud: {e}")
    print("--- Diagnostics Complete ---\n")

# ===============================
# DSM CLIPPING / SAFE READ
# ===============================
def clip_dsm_to_site(dsm_path, out_path, site_lon, site_lat, radius_m=3000):
    """
    Clip the input DSM to a square of side 2*radius_m centered on (site_lon, site_lat).
    Saves the clipped DSM to out_path and returns the path (or original if clipping fails).
    """
    try:
        with rasterio.open(dsm_path) as src:
            dst_crs = src.crs
            # transform site lon/lat into DSM CRS
            transformer = pyproj.Transformer.from_crs("EPSG:4326", dst_crs, always_xy=True)
            center_x, center_y = transformer.transform(site_lon, site_lat)

            left = center_x - radius_m
            right = center_x + radius_m
            bottom = center_y - radius_m
            top = center_y + radius_m

            # clamp to DSM bounds to avoid windows outside the file
            left = max(left, src.bounds.left)
            right = min(right, src.bounds.right)
            bottom = max(bottom, src.bounds.bottom)
            top = min(top, src.bounds.top)

            if left >= right or bottom >= top:
                print("⚠️ Clipping bounds invalid or outside DSM. Skipping clipping.")
                return dsm_path

            window = from_bounds(left, bottom, right, top, transform=src.transform)
            window = window.round_offsets().round_shape()  # make integers

            out_transform = rasterio.windows.transform(window, src.transform)
            out_profile = src.profile.copy()
            out_profile.update({
                "height": int(window.height),
                "width": int(window.width),
                "transform": out_transform
            })

            data = src.read(1, window=window, masked=True)

            with rasterio.open(out_path, "w", **out_profile) as dst:
                dst.write(data.filled(np.nan), 1)

            print(f"✅ Clipped DSM saved to: {out_path}")
            return out_path
    except Exception as e:
        print(f"⚠️ DSM clipping failed: {e}")
        return dsm_path

# ===============================
# 1. DSM
# ===============================
def process_dsm(dsm_path):
    print("Processing DSM...")
    with rasterio.open(dsm_path) as src:
        if SAMPLE_MODE:
            # Centered, clamped 2000x2000 window
            win_w = min(2000, src.width)
            win_h = min(2000, src.height)
            col_off = max(0, (src.width - win_w) // 2)
            row_off = max(0, (src.height - win_h) // 2)
            window = Window(col_off, row_off, win_w, win_h)
            dsm = src.read(1, window=window, masked=True).filled(np.nan)
            tr = rasterio.windows.transform(window, src.transform)
        else:
            out_h = max(1, src.height // 10)
            out_w = max(1, src.width // 10)
            dsm = src.read(1, out_shape=(out_h, out_w), resampling=Resampling.average, masked=True).filled(np.nan)
            tr = src.transform

        # Pixel sizes from affine transform
        res_x = tr.a
        res_y = abs(tr.e)

    plt.figure(figsize=(8, 8))
    plt.imshow(dsm, cmap="terrain")
    plt.colorbar(label="Elevation (m)")
    plt.title("DSM Preview")
    plt.savefig(os.path.join(OUTPUT_DIR, "dsm_preview.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Slope with pixel-size-aware gradient
    gy, gx = np.gradient(dsm.astype(float), res_y, res_x)
    slope = np.degrees(np.arctan(np.sqrt(gx**2 + gy**2)))
    plt.figure(figsize=(8, 8))
    plt.imshow(slope, cmap="viridis")
    plt.colorbar(label="Slope (degrees)")
    plt.title("Slope Map Preview")
    plt.savefig(os.path.join(OUTPUT_DIR, "dsm_slope_preview.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("✅ DSM processed")

# ===============================
# 2. Orthomosaic
# ===============================
def process_orthomosaic():
    print("Processing Orthomosaic...")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=Image.DecompressionBombWarning)
            img = Image.open(ORTHO_PATH)
            max_px = (2000, 2000) if SAMPLE_MODE else (8000, 8000)
            img.thumbnail(max_px)
        out_path = os.path.join(OUTPUT_DIR, "orthomosaic_preview.jpg")
        img.save(out_path, "JPEG", quality=85, optimize=True, progressive=True)
        print(f"✅ Orthomosaic preview saved: {out_path}")
    except Exception as e:
        print(f"⚠️ Orthomosaic skipped: {e}")

# ===============================
# 3. Point Cloud (EDA)
# ===============================
def process_pointcloud():
    print("Processing Point Cloud...")
    available = LazBackend.detect_available()
    try:
        with laspy.open(POINTCLOUD_PATH) as fh:
            # FIX: use are_points_compressed (not is_compressed)
            if fh.header.are_points_compressed and not available:
                raise RuntimeError("LAZ backend missing; install laspy[lazrs] or laspy[laszip]")

            total = fh.header.point_count
            if SAMPLE_MODE:
                n = min(100_000, total)
                rec = next(fh.chunk_iterator(n))
            else:
                rec = fh.read().points

            # scale raw integer coordinates using header scales/offsets
            sx, sy, sz = fh.header.scales
            ox, oy, oz = fh.header.offsets
            x = rec.X * sx + ox
            y = rec.Y * sy + oy
            z = rec.Z * sz + oz

    except Exception as e:
        print(f"⚠️ Point Cloud skipped: {e}")
        return

    stats = {
        "count": int(len(z)),
        "x_range": [float(np.min(x)), float(np.max(x))],
        "y_range": [float(np.min(y)), float(np.max(y))],
        "z_range": [float(np.min(z)), float(np.max(z))],
    }
    with open(os.path.join(OUTPUT_DIR, "pointcloud_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    plt.figure(figsize=(6, 4))
    plt.hist(z, bins=50)
    plt.title("Point Cloud Elevation Distribution")
    plt.xlabel("Elevation (Z, meters)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "pointcloud_hist.png"), dpi=150)
    plt.close()
    print("✅ Point Cloud processed")


# ===============================
# 4. Mesh
# ===============================
def process_mesh():
    print("Processing Mesh...")
    try:
        mesh = trimesh.load(MESH_PATH, force='mesh')
        if SAMPLE_MODE and hasattr(mesh, "faces") and mesh.faces is not None and len(mesh.faces) > 0:
            keep = min(5000, len(mesh.faces))
            face_indices = np.random.choice(len(mesh.faces), keep, replace=False)
            mesh = mesh.submesh([face_indices], append=True)
        stats = {
            "vertices": int(len(mesh.vertices)) if hasattr(mesh, "vertices") else 0,
            "faces": int(len(mesh.faces)) if hasattr(mesh, "faces") else 0,
            "bounds": [list(map(float, b)) for b in mesh.bounds] if hasattr(mesh, "bounds") else []
        }
        with open(os.path.join(OUTPUT_DIR, "mesh_summary.json"), "w") as f:
            json.dump(stats, f, indent=2)
        print("✅ Mesh processed")
    except Exception as e:
        print(f"⚠️ Mesh skipped: {e}")

# ===============================
# 5. Report
# ===============================
def process_report():
    print("Processing Report...")
    try:
        reader = PdfReader(REPORT_PATH)
        text_chunks = []
        max_pages = 3 if SAMPLE_MODE else 10
        for page in reader.pages[:max_pages]:
            t = page.extract_text()
            text_chunks.append(t or "")
        with open(os.path.join(OUTPUT_DIR, "report_excerpt.txt"), "w", encoding="utf-8") as f:
            f.write("\n\n".join(text_chunks))
        print("✅ Report processed")
    except Exception as e:
        print(f"⚠️ Report skipped: {e}")

# ===============================
# 6. FEATURE EXTRACTION (bin points to cells once)
# ===============================
class FeatureExtractor:
    def __init__(self, dsm_path, pc_path, cell_size):
        self.dsm_path = dsm_path
        self.pc_path = pc_path
        self.cell_size = float(cell_size)
        self.dsm_src = rasterio.open(dsm_path)
        self.bounds = self.dsm_src.bounds
        self.left, self.bottom, self.right, self.top = self.bounds.left, self.bounds.bottom, self.bounds.right, self.bounds.top

        width_m = self.right - self.left
        height_m = self.top - self.bottom
        self.ncols = int(np.ceil(width_m / self.cell_size))
        self.nrows = int(np.ceil(height_m / self.cell_size))
        self.ncells = self.ncols * self.nrows

    def idx_to_bounds(self, idx):
        iy, ix = divmod(idx, self.ncols)
        x1 = self.left + ix * self.cell_size
        y1 = self.bottom + iy * self.cell_size
        x2 = x1 + self.cell_size
        y2 = y1 + self.cell_size
        return x1, y1, x2, y2

    def run_extraction(self):
        print("Starting feature extraction...")
        # Allocate aggregates
        counts = np.zeros(self.ncells, dtype=np.int64)
        z_min = np.full(self.ncells, np.inf, dtype=np.float64)
        z_max = np.full(self.ncells, -np.inf, dtype=np.float64)

        # Bin points to cells in a single pass over chunks
        try:
            with laspy.open(self.pc_path) as pc_src:
                sx, sy, sz = pc_src.header.scales
                ox, oy, oz = pc_src.header.offsets

                for chunk in pc_src.chunk_iterator(points_per_iteration=1_000_000):
                    cx = chunk.X * sx + ox
                    cy = chunk.Y * sy + oy
                    cz = chunk.Z * sz + oz

                    ix = np.floor((cx - self.left) / self.cell_size).astype(np.int64)
                    iy = np.floor((cy - self.bottom) / self.cell_size).astype(np.int64)

                    valid = (ix >= 0) & (ix < self.ncols) & (iy >= 0) & (iy < self.nrows)
                    if not np.any(valid):
                        continue

                    flat_idx = iy[valid] * self.ncols + ix[valid]
                    zv = cz[valid]

                    # accumulate counts
                    counts += np.bincount(flat_idx, minlength=self.ncells)

                    # accumulate min/max via sorted segment reduction
                    order = np.argsort(flat_idx, kind='stable')
                    sidx = flat_idx[order]
                    szv = zv[order]
                    uniq, first = np.unique(sidx, return_index=True)
                    mins = np.minimum.reduceat(szv, first)
                    maxs = np.maximum.reduceat(szv, first)
                    z_min[uniq] = np.minimum(z_min[uniq], mins)
                    z_max[uniq] = np.maximum(z_max[uniq], maxs)
        except Exception as e:
            print(f"⚠️ Point cloud aggregation skipped/errored: {e}")

        total_points_found = int(counts.sum())
        print(f"Total points found across all cells: {total_points_found}")

        # Decide which cells to compute DSM features for
        cell_indices = np.arange(self.ncells)
        if SAMPLE_MODE:
            cell_indices = cell_indices[:min(500, self.ncells)]

        rows = []
        tr = self.dsm_src.transform
        res_x = tr.a
        res_y = abs(tr.e)

        for i, idx in enumerate(cell_indices, start=1):
            if (i % 50) == 0:
                print(f"  -> Processing cell {i}/{len(cell_indices)}...")
            x1, y1, x2, y2 = self.idx_to_bounds(idx)

            # DSM features: read masked window and compute means
            try:
                window = from_bounds(x1, y1, x2, y2, transform=self.dsm_src.transform)
                band = self.dsm_src.read(1, window=window, masked=True)
                dsm_data = band.filled(np.nan)
                if np.isfinite(dsm_data).any():
                    gy, gx = np.gradient(dsm_data.astype(float), res_y, res_x)
                    slope = np.degrees(np.arctan(np.sqrt(gx**2 + gy**2)))
                    mean_elev = float(np.nanmean(dsm_data))
                    mean_slope = float(np.nanmean(slope))
                else:
                    mean_elev = np.nan
                    mean_slope = np.nan
            except Exception:
                mean_elev = np.nan
                mean_slope = np.nan

            # Point cloud features from aggregates
            cnt = int(counts[idx])
            if cnt > 0 and np.isfinite(z_min[idx]) and np.isfinite(z_max[idx]):
                point_density = cnt / (self.cell_size ** 2)
                elevation_range = float(z_max[idx] - z_min[idx])
            else:
                point_density = 0.0
                elevation_range = 0.0

            rows.append({
                "cell_id": int(idx),
                "mean_elevation": mean_elev,
                "mean_slope": mean_slope,
                "point_density": point_density,
                "elevation_range": elevation_range
            })

        df = pd.DataFrame(rows)
        df.dropna(subset=['mean_elevation', 'mean_slope'], inplace=True)

        out_csv = os.path.join(OUTPUT_DIR, "rockfall_features.csv")
        df.to_csv(out_csv, index=False)
        print(f"✅ Feature extraction complete. Saved to {out_csv}")

    def close(self):
        try:
            if self.dsm_src:
                self.dsm_src.close()
        except Exception:
            pass

# ===============================
# MAIN
# ===============================
if __name__ == "__main__":
    diagnose_sources(DSM_PATH, POINTCLOUD_PATH)

    # Attempt to clip DSM to the site center to avoid using the wrong tile
    clipped_dsm_path = os.path.join(OUTPUT_DIR, "dsm_clipped.tif")
    used_dsm = clip_dsm_to_site(DSM_PATH, clipped_dsm_path, SITE_LON, SITE_LAT, CLIP_RADIUS_M)

    # Process the used DSM (clipped or original)
    process_dsm(used_dsm)
    process_orthomosaic()
    process_pointcloud()
    process_mesh()
    process_report()

    print("\n--- Starting Feature Extraction ---")
    extractor = None
    try:
        extractor = FeatureExtractor(used_dsm, POINTCLOUD_PATH, GRID_CELL_SIZE)
        print(f"Using DSM bounds: left={extractor.left:.2f}, bottom={extractor.bottom:.2f}, right={extractor.right:.2f}, top={extractor.top:.2f}")
        extractor.run_extraction()
    except Exception as e:
        print(f"An error occurred during feature extraction: {e}")
    finally:
        if extractor:
            extractor.close()
    print("\n🎉 All processing complete! Check the 'analysis/outputs' folder.")
