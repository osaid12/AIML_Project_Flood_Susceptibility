import os
import glob
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
import pyogrio
import shapely
from shapely.ops import transform as shp_transform
from pyproj import Transformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import roc_curve, auc, brier_score_loss
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT_DIR = r"C:\AIML_PROJECT\FSM-PK-main"
BASE_DIR = os.path.join(ROOT_DIR, "FSM-PK")
REF_TIF = os.path.join(BASE_DIR, "fsm_lgbm_pakistan.tif")
FEATURES_DIR = os.path.join(BASE_DIR, "features")
UNOSAT_DIR = os.path.join(ROOT_DIR, "unosat")
LOG_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

PAPER_10_FEATURES = {
    "aspect", "curvature", "distdrainage", "distriver", "distroads",
    "elevation", "ndvi", "rfreq_10_201022", "slope", "twi"
}
DIRECT_FEATURES = {"rfreq_10_201022", "twi"}

DAMS = [
    ("Tarbela Dam", 34.09, 72.70), ("Mangla Dam", 33.15, 73.65),
    ("Warsak Dam", 34.10, 71.30), ("Chashma Barrage", 32.43, 71.38),
    ("Taunsa Barrage", 30.51, 70.85), ("Guddu Barrage", 28.42, 69.72),
    ("Sukkur Barrage", 27.68, 68.85), ("Kotri Barrage", 25.43, 68.32),
    ("Jinnah Barrage", 32.92, 71.52), ("Trimmu Barrage", 31.15, 72.15),
    ("Panjnad Headworks", 29.35, 71.02), ("Marala Headworks", 32.67, 74.46),
    ("Hub Dam", 25.10, 67.10)
]


class PaperFCFPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, feature_names):
        self.feature_names = feature_names

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        self.shifts_ = np.zeros(X.shape[1])
        self.mins_ = np.zeros(X.shape[1])
        self.maxs_ = np.zeros(X.shape[1])
        self.is_direct_ = np.array([f.lower() in DIRECT_FEATURES for f in self.feature_names])
        for j in range(X.shape[1]):
            col = X[:, j]
            min_v = np.min(col)
            gamma = (1.0 - min_v) if min_v <= 0 else 0.0
            self.shifts_[j] = gamma
            logged = np.log(col + gamma)
            self.mins_[j] = np.min(logged)
            self.maxs_[j] = np.max(logged)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        out = np.zeros_like(X, dtype=np.float32)
        for j in range(X.shape[1]):
            logged = np.log(np.maximum(X[:, j] + self.shifts_[j], 1e-9))
            denom = max(self.maxs_[j] - self.mins_[j], 1e-9)
            normed = (logged - self.mins_[j]) / denom if self.is_direct_[j] else (self.maxs_[j] - logged) / denom
            out[:, j] = np.clip(normed, 0.0, 1.0)
        return out


def haversine_min_km(lats, lons, dams):
    lat1 = np.radians(lats)[:, None]
    lon1 = np.radians(lons)[:, None]
    lat2 = np.radians([d[1] for d in dams])[None, :]
    lon2 = np.radians([d[2] for d in dams])[None, :]
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2)**2
    return np.min(6371.0 * 2 * np.arcsin(np.sqrt(a)), axis=1)


def load_unosat_trees_by_year(unosat_dir):
    files_2014, files_2022 = [], []
    for root, _, files in os.walk(unosat_dir):
        for f in files:
            if not f.lower().endswith(".shp"):
                continue
            low = f.lower()
            if any(skip in low for skip in ["preflood", "analysis_extent", "cloud", "admin", "footprint", "aoi", "line", "point"]):
                continue
            full = os.path.join(root, f)
            (files_2022 if "2022" in low else files_2014).append(full)

    def build_tree(shp_list):
        geoms = []
        for vf in shp_list:
            df_v = pyogrio.read_dataframe(vf)
            src_crs = pyogrio.read_info(vf)["crs"] or "EPSG:4326"
            to_metric = Transformer.from_crs(src_crs, "EPSG:32642", always_xy=True).transform
            for g in df_v.geometry:
                if g is None or g.is_empty or g.geom_type not in ("Polygon", "MultiPolygon"):
                    continue
                geoms.append(shp_transform(to_metric, g).simplify(10.0, preserve_topology=True))
        return shapely.STRtree(geoms) if geoms else None

    return build_tree(files_2014), build_tree(files_2022)

def plot_susceptibility_map():
    print("Rendering national Flood Susceptibility Map...")
    with rasterio.open(REF_TIF) as src:
        # Cap max dimension at 2000 px so it uses <100 MB RAM instead of 6.74 GiB
        max_dim = 2000
        scale = max(src.height / max_dim, src.width / max_dim, 1.0)
        out_h = max(1, int(src.height / scale))
        out_w = max(1, int(src.width / scale))

        data = src.read(
            1,
            out_shape=(out_h, out_w),
            resampling=Resampling.nearest
        ).astype(np.float32)
        data[~np.isin(data, [1, 2, 3, 4, 5])] = np.nan

        left, bottom, right, top = src.bounds
        crs = src.crs
        to_crs = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        dam_xs, dam_ys = to_crs.transform([d[2] for d in DAMS], [d[1] for d in DAMS])

    cmap = ListedColormap(["#1a9641", "#a6d96a", "#ffffbf", "#fdae61", "#d7191c"])
    cmap.set_bad(color="white")

    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    ax.imshow(data, cmap=cmap, vmin=1, vmax=5, extent=[left, right, bottom, top], origin="upper", interpolation="nearest")
    ax.scatter(dam_xs, dam_ys, c="black", marker="^", s=45, edgecolor="white", linewidth=0.6, zorder=5)

    legend_handles = [
        Patch(facecolor="#1a9641", label="1 – Very Low"),
        Patch(facecolor="#a6d96a", label="2 – Low"),
        Patch(facecolor="#ffffbf", edgecolor="#cccccc", label="3 – Moderate"),
        Patch(facecolor="#fdae61", label="4 – High"),
        Patch(facecolor="#d7191c", label="5 – Very High"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="black", markeredgecolor="white", markersize=8, label="Dams / Barrages (n=13)")
    ]
    ax.legend(handles=legend_handles, title="Susceptibility Class", loc="lower right", frameon=True)
    ax.set_title("Pakistan Flood Susceptibility Map (LightGBM Baseline) & Major Hydraulic Infrastructure")
    ax.set_xlabel("Easting / Longitude")
    ax.set_ylabel("Northing / Latitude")
    ax.grid(alpha=0.25, linestyle="--")

    out_png = os.path.join(LOG_DIR, "d3_susceptibility_map.png")
    plt.tight_layout()
    plt.savefig(out_png, dpi=220)
    plt.close()
    print(f"Saved: {out_png}")


def build_dataset():
    rng = np.random.default_rng(42)
    feature_files = [
        f for f in sorted(glob.glob(os.path.join(FEATURES_DIR, "*.tif")))
        if os.path.splitext(os.path.basename(f))[0].lower() in PAPER_10_FEATURES
    ]
    with rasterio.open(REF_TIF) as src:
        crs = src.crs
        left, bottom, right, top = src.bounds
        tree_14, tree_22 = load_unosat_trees_by_year(UNOSAT_DIR)

        cand_x = rng.uniform(left, right, size=500000)
        cand_y = rng.uniform(bottom, top, size=500000)
        vals = np.array([v[0] for v in src.sample(list(zip(cand_x, cand_y)))])
        in_pak = np.isin(vals, [1, 2, 3, 4, 5])
        cand_x, cand_y = cand_x[in_pak], cand_y[in_pak]

        xm, ym = Transformer.from_crs(crs, "EPSG:32642", always_xy=True).transform(cand_x, cand_y)
        pts = shapely.points(xm, ym)
        in_14 = np.zeros(len(pts), dtype=bool)
        if tree_14 is not None:
            in_14[tree_14.query(pts, predicate="intersects")[0]] = True
        in_22 = np.zeros(len(pts), dtype=bool)
        if tree_22 is not None:
            in_22[tree_22.query(pts, predicate="intersects")[0]] = True

        both_idx = np.where(in_14 & in_22)[0]
        single_idx = np.where(in_14 ^ in_22)[0]
        nonflood_idx = np.where(~(in_14 | in_22))[0]

        n_both = min(10000, len(both_idx))
        n_single = min(10000 - n_both, len(single_idx))
        pos_sel = np.concatenate([
            rng.choice(both_idx, n_both, replace=False),
            rng.choice(single_idx, n_single, replace=False)
        ])
        neg_sel = rng.choice(nonflood_idx, len(pos_sel), replace=False)

        chosen = np.concatenate([pos_sel, neg_sel])
        y = np.array([1] * len(pos_sel) + [0] * len(pos_sel))
        perm = rng.permutation(len(chosen))
        chosen, y = chosen[perm], y[perm]
        xs, ys = cand_x[chosen], cand_y[chosen]
        coords = list(zip(xs, ys))

    X_dict = {}
    for fpath in feature_files:
        fname = os.path.splitext(os.path.basename(fpath))[0]
        with rasterio.open(fpath) as fsrc:
            arr = np.array([v[0] for v in fsrc.sample(coords)], dtype=np.float32)
            if fsrc.nodata is not None:
                arr[arr == fsrc.nodata] = np.nan
            arr[np.abs(arr) > 1e10] = np.nan
            X_dict[fname] = arr

    df = pd.DataFrame(X_dict)
    lons, lats = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(xs, ys)
    df["DTDam_km"] = haversine_min_km(lats, lons, DAMS)
    df["spatial_block"] = np.floor(lats / 0.5).astype(int) * 1000 + np.floor(lons / 0.5).astype(int)
    df["target"] = y
    df = df.dropna().reset_index(drop=True)
    base_cols = [c for c in df.columns if c not in ("target", "DTDam_km", "spatial_block")]
    return df, base_cols


def get_oof_spatial(X, y, groups, feature_names, calibrate=False):
    oof = np.zeros(len(y), dtype=np.float64)
    gkf = GroupKFold(n_splits=10)
    for tr, te in gkf.split(X, y, groups=groups):
        base = lgb.LGBMClassifier(
            objective="binary", n_estimators=100, learning_rate=0.1,
            num_leaves=31, min_child_samples=50, reg_lambda=1.0,
            random_state=42, n_jobs=4, verbose=-1
        )
        clf = CalibratedClassifierCV(base, method="isotonic", cv=3) if calibrate else base
        pipe = Pipeline([("prep", PaperFCFPreprocessor(feature_names)), ("clf", clf)])
        pipe.fit(X[tr], y[tr])
        oof[te] = pipe.predict_proba(X[te])[:, 1]
    return oof


def plot_roc_and_calibration(df, base_cols):
    print("Computing Spatial CV OOF predictions for ROC & Calibration curves...")
    y = df["target"].values
    groups = df["spatial_block"].values
    dam_cols = base_cols + ["DTDam_km"]

    oof_base = get_oof_spatial(df[base_cols].values, y, groups, base_cols, calibrate=False)
    oof_dam = get_oof_spatial(df[dam_cols].values, y, groups, dam_cols, calibrate=False)
    oof_cal = get_oof_spatial(df[dam_cols].values, y, groups, dam_cols, calibrate=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))

    for name, prob, color, ls in [
        ("Baseline (10 feats)", oof_base, "#7f8c8d", "--"),
        ("+DTDam_km (11 feats)", oof_dam, "#1f4e78", "-"),
        ("+DTDam_km + Isotonic Calib", oof_cal, "#d7191c", "-.")
    ]:
        fpr, tpr, _ = roc_curve(y, prob)
        roc_val = auc(fpr, tpr)
        brier = brier_score_loss(y, prob)
        axes[0].plot(fpr, tpr, color=color, linestyle=ls, lw=1.8, label=f"{name} (AUC={roc_val:.4f})")

        frac_pos, mean_pred = calibration_curve(y, prob, n_bins=10, strategy="uniform")
        axes[1].plot(mean_pred, frac_pos, marker="o", color=color, linestyle=ls, lw=1.6, label=f"{name} (Brier={brier:.4f})")

    axes[0].plot([0, 1], [0, 1], "k:", lw=1, alpha=0.6)
    axes[0].set_title("Spatial Block CV (0.5°) ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8.5)

    axes[1].plot([0, 1], [0, 1], "k:", lw=1, alpha=0.6, label="Perfectly calibrated")
    axes[1].set_title("Spatial Block CV Calibration Reliability")
    axes[1].set_xlabel("Mean Predicted Probability")
    axes[1].set_ylabel("Observed Flood Fraction")
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    out_png = os.path.join(LOG_DIR, "d3_roc_calibration.png")
    plt.savefig(out_png, dpi=220)
    plt.close()
    print(f"Saved: {out_png}")


def main():
    plot_susceptibility_map()
    df, base_cols = build_dataset()
    plot_roc_and_calibration(df, base_cols)
    print("Done.")


if __name__ == "__main__":
    main()