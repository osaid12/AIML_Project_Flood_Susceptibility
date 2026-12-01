import os
import glob
from datetime import datetime
import numpy as np
import pandas as pd
import rasterio
import pyogrio
import shapely
from shapely.ops import transform as shp_transform
from pyproj import Transformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    precision_score, recall_score, confusion_matrix,
    log_loss, brier_score_loss
)
import lightgbm as lgb
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT_DIR = r"C:\AIML_PROJECT\FSM-PK-main"
BASE_DIR = os.path.join(ROOT_DIR, "FSM-PK")
REF_TIF = os.path.join(BASE_DIR, "fsm_lgbm_pakistan.tif")
FEATURES_DIR = os.path.join(BASE_DIR, "features")
UNOSAT_DIR = os.path.join(ROOT_DIR, "unosat")
LOG_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "d2_unosat_run.log")

PAPER_10_FEATURES = {
    "aspect", "curvature", "distdrainage", "distriver", "distroads",
    "elevation", "ndvi", "rfreq_10_201022", "slope", "twi"
}

# Section 2.3 (Eq. 4 & 5): Direct vs. Inverse flood relationship features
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


def log(msg):
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


class PaperFCFPreprocessor(BaseEstimator, TransformerMixin):
    """Exact Section 2.3 (Eqs. 3-5) Log-Transform + Directional Min-Max Scaling."""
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
            # Eq. 3: gamma shift ensures strictly positive values before log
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
            if self.is_direct_[j]:
                # Eq. 5: Positive Normalization
                normed = (logged - self.mins_[j]) / denom
            else:
                # Eq. 4: Negative Normalization
                normed = (self.maxs_[j] - logged) / denom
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
    """Loads 2014 and 2022 flood shapefiles separately to identify recurring flood overlap."""
    files_2014, files_2022 = [], []
    for root, _, files in os.walk(unosat_dir):
        for f in files:
            if not f.lower().endswith(".shp"):
                continue
            low = f.lower()
            if any(skip in low for skip in ["preflood", "analysis_extent", "cloud", "admin", "footprint", "aoi", "line", "point"]):
                continue
            full = os.path.join(root, f)
            if "2022" in low:
                files_2022.append(full)
            else:
                files_2014.append(full)

    log(f"2014 flood shapefiles ({len(files_2014)}): {[os.path.basename(p) for p in files_2014]}")
    log(f"2022 flood shapefiles ({len(files_2022)}): {[os.path.basename(p) for p in files_2022]}")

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

    tree_14 = build_tree(files_2014)
    tree_22 = build_tree(files_2022)
    return tree_14, tree_22


def eval_paper_10fold(X, y, feature_names, model_type, label):
    """Exact Section 2.6 10-Fold Stratified CV with Paper Preprocessing & Table 2 Metrics."""
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    accs, precs, recs, f1s, jaccs, aucs, losses, briers = [], [], [], [], [], [], [], []
    cm_total = np.zeros((2, 2), dtype=np.float64)

    for tr, te in skf.split(X, y):
        if model_type == "lgb":
            clf = lgb.LGBMClassifier(
                objective="binary", n_estimators=100, learning_rate=0.1,
                num_leaves=31, random_state=42, n_jobs=4, verbose=-1
            )
        else:
            clf = xgb.XGBClassifier(
                objective="binary:logistic", eval_metric="logloss",
                n_estimators=100, learning_rate=0.1, max_depth=6,
                random_state=42, n_jobs=4
            )
        pipe = Pipeline([
            ("prep", PaperFCFPreprocessor(feature_names)),
            ("clf", clf)
        ])
        pipe.fit(X[tr], y[tr])
        prob = pipe.predict_proba(X[te])[:, 1]
        pred = (prob >= 0.5).astype(int)

        cm = confusion_matrix(y[te], pred, labels=[0, 1])
        cm_total += cm
        tn, fp, fn, tp = cm.ravel()

        accs.append(accuracy_score(y[te], pred))
        precs.append(precision_score(y[te], pred))
        recs.append(recall_score(y[te], pred))
        f1s.append(f1_score(y[te], pred))
        # Standard IoU Jaccard: TP / (TP + FP + FN)
        jaccs.append(tp / max(tp + fp + fn, 1))
        aucs.append(roc_auc_score(y[te], prob))
        losses.append(log_loss(y[te], prob))
        briers.append(brier_score_loss(y[te], prob))

    adj_acc = np.mean([np.mean(accs), np.mean(precs), np.mean(recs), np.mean(f1s), np.mean(aucs)])
    cm_pct = (cm_total / cm_total.sum()) * 100.0
    log(
        f"{label:38s} | Acc: {np.mean(accs):.4f} | Prec: {np.mean(precs):.4f} | "
        f"Rec: {np.mean(recs):.4f} | F1: {np.mean(f1s):.4f} | Jacc: {np.mean(jaccs):.4f} | "
        f"AdjAcc: {adj_acc:.4f} | AUC: {np.mean(aucs):.4f} (+/-{np.std(aucs):.4f})"
    )
    log(
        f"   -> Confusion Matrix (%) [TN, FP / FN, TP]: "
        f"TN={cm_pct[0,0]:.2f}%, FP={cm_pct[0,1]:.2f}%, FN={cm_pct[1,0]:.2f}%, TP={cm_pct[1,1]:.2f}%"
    )


def eval_spatial_block_cv(X, y, feature_names, groups, calibrate, label):
    aucs, f1s, accs, precs, recs, losses, briers = [], [], [], [], [], [], []
    gkf = GroupKFold(n_splits=10)
    for tr, te in gkf.split(X, y, groups=groups):
        base = lgb.LGBMClassifier(
            objective="binary", n_estimators=100, learning_rate=0.1,
            num_leaves=31, min_child_samples=50, reg_lambda=1.0,
            random_state=42, n_jobs=4, verbose=-1
        )
        clf = CalibratedClassifierCV(base, method="isotonic", cv=3) if calibrate else base
        pipe = Pipeline([
            ("prep", PaperFCFPreprocessor(feature_names)),
            ("clf", clf)
        ])
        pipe.fit(X[tr], y[tr])
        prob = pipe.predict_proba(X[te])[:, 1]
        pred = (prob >= 0.5).astype(int)
        aucs.append(roc_auc_score(y[te], prob))
        f1s.append(f1_score(y[te], pred))
        accs.append(accuracy_score(y[te], pred))
        precs.append(precision_score(y[te], pred))
        recs.append(recall_score(y[te], pred))
        losses.append(log_loss(y[te], prob))
        briers.append(brier_score_loss(y[te], prob))
    log(
        f"{label:38s} | Acc: {np.mean(accs):.4f} (+/-{np.std(accs):.4f}) | "
        f"Prec: {np.mean(precs):.4f} | Rec: {np.mean(recs):.4f} | "
        f"F1: {np.mean(f1s):.4f} | AUC: {np.mean(aucs):.4f} (+/-{np.std(aucs):.4f}) | "
        f"Brier: {np.mean(briers):.4f}"
    )


def save_feature_importance_plot(X, y, feature_names):
    prep = PaperFCFPreprocessor(feature_names).fit(X)
    Xp = prep.transform(X)

    lgb_m = lgb.LGBMClassifier(objective="binary", n_estimators=100, learning_rate=0.1, num_leaves=31, random_state=42, verbose=-1).fit(Xp, y)
    xgb_m = xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42).fit(Xp, y)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, model, title in [(axes[0], xgb_m, "XGBoost Feature Importance"), (axes[1], lgb_m, "LightGBM Feature Importance")]:
        imp = model.feature_importances_
        imp = imp / imp.sum()
        idx = np.argsort(imp)
        ax.barh(np.array(feature_names)[idx], imp[idx], color="#1f4e78")
        ax.set_title(title)
        ax.set_xlabel("Relative Importance")
    plt.tight_layout()
    out_png = os.path.join(LOG_DIR, "paper_feature_importance.png")
    plt.savefig(out_png, dpi=200)
    plt.close()
    log(f"Saved feature importance figure to: {out_png}")


def main():
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        f.write("")

    rng = np.random.default_rng(42)
    all_tifs = sorted(glob.glob(os.path.join(FEATURES_DIR, "*.tif")))
    feature_files = [
        f for f in all_tifs
        if os.path.splitext(os.path.basename(f))[0].lower() in PAPER_10_FEATURES
    ]
    log(f"Loaded {len(feature_files)} whitelisted paper features: {[os.path.basename(f) for f in feature_files]}")

    with rasterio.open(REF_TIF) as src:
        crs = src.crs
        left, bottom, right, top = src.bounds
        tree_14, tree_22 = load_unosat_trees_by_year(UNOSAT_DIR)

        # Sample 500,000 national stratified candidates across entire Pakistan raster extent
        cand_x = rng.uniform(left, right, size=500000)
        cand_y = rng.uniform(bottom, top, size=500000)
        vals = np.array([v[0] for v in src.sample(list(zip(cand_x, cand_y)))])
        in_pak = np.isin(vals, [1, 2, 3, 4, 5])
        cand_x, cand_y = cand_x[in_pak], cand_y[in_pak]
        log(f"Valid Pakistan interior candidates: {len(cand_x)}")

        to_metric = Transformer.from_crs(crs, "EPSG:32642", always_xy=True)
        cand_xm, cand_ym = to_metric.transform(cand_x, cand_y)
        cand_pts = shapely.points(cand_xm, cand_ym)

        in_14 = np.zeros(len(cand_pts), dtype=bool)
        if tree_14 is not None:
            in_14[tree_14.query(cand_pts, predicate="intersects")[0]] = True

        in_22 = np.zeros(len(cand_pts), dtype=bool)
        if tree_22 is not None:
            in_22[tree_22.query(cand_pts, predicate="intersects")[0]] = True

        # Section 2.5: Prioritize recurring overlap (2014 & 2022), supplemented by single-event floods
        both_idx = np.where(in_14 & in_22)[0]
        single_idx = np.where(in_14 ^ in_22)[0]
        nonflood_idx = np.where(~(in_14 | in_22))[0]
        log(f"Flood breakdown -> Recurring (2014 & 2022): {len(both_idx)}, Single-year flood: {len(single_idx)}, Non-flood: {len(nonflood_idx)}")

        n_both = min(10000, len(both_idx))
        n_single = min(10000 - n_both, len(single_idx))
        pos_sel = np.concatenate([
            rng.choice(both_idx, n_both, replace=False),
            rng.choice(single_idx, n_single, replace=False)
        ])
        n_total_per_class = len(pos_sel)
        # Unbuffered national non-flood sampling matching Section 2.5
        neg_sel = rng.choice(nonflood_idx, n_total_per_class, replace=False)

        chosen = np.concatenate([pos_sel, neg_sel])
        y = np.array([1] * n_total_per_class + [0] * n_total_per_class)
        perm = rng.permutation(len(chosen))
        chosen, y = chosen[perm], y[perm]

        xs, ys = cand_x[chosen], cand_y[chosen]
        sample_coords = list(zip(xs, ys))
        log(f"Paper-matched sample built: {len(y)} points ({y.sum()} flood, {(1-y).sum()} unbuffered non-flood)")

    X_dict = {}
    for fpath in feature_files:
        fname = os.path.splitext(os.path.basename(fpath))[0]
        with rasterio.open(fpath) as fsrc:
            arr = np.array([v[0] for v in fsrc.sample(sample_coords)], dtype=np.float32)
            if fsrc.nodata is not None:
                arr[arr == fsrc.nodata] = np.nan
            arr[np.abs(arr) > 1e10] = np.nan
            X_dict[fname] = arr

    df = pd.DataFrame(X_dict)
    transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    lons, lats = transformer.transform(xs, ys)

    df["DTDam_km"] = haversine_min_km(lats, lons, DAMS)
    df["spatial_block"] = np.floor(lats / 0.5).astype(int) * 1000 + np.floor(lons / 0.5).astype(int)
    df["target"] = y
    df = df.dropna().reset_index(drop=True)

    base_cols = [c for c in df.columns if c not in ("target", "DTDam_km", "spatial_block")]
    n_base = len(base_cols)
    log(f"Valid rows after NoData drop: {len(df)} | Features: {n_base} | Spatial Blocks: {df['spatial_block'].nunique()}")

    eval_paper_10fold(df[base_cols].values, df["target"].values, base_cols, "lgb", "LightGBM Paper-Matched (10-Fold)")
    eval_paper_10fold(df[base_cols].values, df["target"].values, base_cols, "xgb", "XGBoost Paper-Matched (10-Fold)")
    eval_paper_10fold(df[base_cols + ["DTDam_km"]].values, df["target"].values, base_cols + ["DTDam_km"], "lgb", "LightGBM + DTDam_km (10-Fold)")
    eval_spatial_block_cv(df[base_cols].values, df["target"].values, base_cols, df["spatial_block"].values, False, "LightGBM Spatial Block CV (0.5 deg)")
    eval_spatial_block_cv(df[base_cols].values, df["target"].values, base_cols, df["spatial_block"].values, True,  "LightGBM Spatial + Isotonic Calib")

    save_feature_importance_plot(df[base_cols].values, df["target"].values, base_cols)


if __name__ == "__main__":
    main()
