import os
import glob
import time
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    precision_score, recall_score, confusion_matrix,
    log_loss, brier_score_loss
)
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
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
LOG_FILE = os.path.join(LOG_DIR, "d3_multiseed_run.log")

SEEDS = [42, 102, 202]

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


def make_model(model_type, seed, spatial=False):
    min_leaf = 50 if spatial else 20
    if model_type == "lgb":
        return lgb.LGBMClassifier(
            objective="binary", n_estimators=100, learning_rate=0.1,
            num_leaves=31, min_child_samples=min_leaf,
            reg_lambda=1.0 if spatial else 0.0,
            random_state=seed, n_jobs=4, verbose=-1
        )
    elif model_type == "xgb":
        return xgb.XGBClassifier(
            objective="binary:logistic", eval_metric="logloss",
            n_estimators=100, learning_rate=0.1, max_depth=6,
            random_state=seed, n_jobs=4
        )
    elif model_type == "catboost":
        return CatBoostClassifier(
            iterations=100, learning_rate=0.1, depth=6,
            random_seed=seed, thread_count=4, verbose=0
        )
    elif model_type == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.1, max_leaf_nodes=31,
            min_samples_leaf=min_leaf, random_state=seed
        )
    elif model_type == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=200,
            early_stopping=True, random_state=seed
        )
    raise ValueError(f"Unknown model_type: {model_type}")


def eval_10fold_multiseed(X, y, feature_names, model_type, label, seeds=SEEDS):
    rows = []
    for seed in seeds:
        skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
        f_acc, f_prec, f_rec, f_f1, f_jacc, f_auc, f_loss, f_brier, f_tr, f_inf = (
            [], [], [], [], [], [], [], [], [], []
        )

        for tr, te in skf.split(X, y):
            pipe = Pipeline([
                ("prep", PaperFCFPreprocessor(feature_names)),
                ("clf", make_model(model_type, seed, spatial=False))
            ])
            t0 = time.perf_counter()
            pipe.fit(X[tr], y[tr])
            tr_sec = time.perf_counter() - t0

            t1 = time.perf_counter()
            prob = pipe.predict_proba(X[te])[:, 1]
            inf_ms_1k = ((time.perf_counter() - t1) / len(te)) * 1e6  # ms per 1,000 samples
            pred = (prob >= 0.5).astype(int)

            tn, fp, fn, tp = confusion_matrix(y[te], pred, labels=[0, 1]).ravel()
            f_acc.append(accuracy_score(y[te], pred))
            f_prec.append(precision_score(y[te], pred))
            f_rec.append(recall_score(y[te], pred))
            f_f1.append(f1_score(y[te], pred))
            f_jacc.append(tp / max(tp + fp + fn, 1))
            f_auc.append(roc_auc_score(y[te], prob))
            f_loss.append(log_loss(y[te], prob))
            f_brier.append(brier_score_loss(y[te], prob))
            f_tr.append(tr_sec)
            f_inf.append(inf_ms_1k)

        rows.append({
            "experiment": label, "cv": "10fold", "model": model_type, "seed": seed,
            "acc": np.mean(f_acc), "prec": np.mean(f_prec), "rec": np.mean(f_rec),
            "f1": np.mean(f_f1), "jaccard": np.mean(f_jacc), "auc": np.mean(f_auc),
            "logloss": np.mean(f_loss), "brier": np.mean(f_brier),
            "train_s_per_fold": np.mean(f_tr), "infer_ms_1k": np.mean(f_inf),
        })

    res = pd.DataFrame(rows)
    log(
        f"{label:36s} | Acc: {res['acc'].mean():.4f}±{res['acc'].std():.4f} | "
        f"Jacc: {res['jaccard'].mean():.4f}±{res['jaccard'].std():.4f} | "
        f"AUC: {res['auc'].mean():.4f}±{res['auc'].std():.4f} | "
        f"Train: {res['train_s_per_fold'].mean():.2f}s | Inf: {res['infer_ms_1k'].mean():.2f}ms/1k"
    )
    return rows


def eval_spatial_multiseed(X, y, feature_names, groups, model_type, calibrate, label, seeds=SEEDS):
    rows = []
    gkf = GroupKFold(n_splits=10)
    for seed in seeds:
        f_acc, f_prec, f_rec, f_f1, f_jacc, f_auc, f_loss, f_brier, f_tr, f_inf = (
            [], [], [], [], [], [], [], [], [], []
        )

        for tr, te in gkf.split(X, y, groups=groups):
            base = make_model(model_type, seed, spatial=True)
            clf = CalibratedClassifierCV(base, method="isotonic", cv=3) if calibrate else base
            pipe = Pipeline([
                ("prep", PaperFCFPreprocessor(feature_names)),
                ("clf", clf)
            ])
            t0 = time.perf_counter()
            pipe.fit(X[tr], y[tr])
            tr_sec = time.perf_counter() - t0

            t1 = time.perf_counter()
            prob = pipe.predict_proba(X[te])[:, 1]
            inf_ms_1k = ((time.perf_counter() - t1) / len(te)) * 1e6
            pred = (prob >= 0.5).astype(int)

            tn, fp, fn, tp = confusion_matrix(y[te], pred, labels=[0, 1]).ravel()
            f_acc.append(accuracy_score(y[te], pred))
            f_prec.append(precision_score(y[te], pred))
            f_rec.append(recall_score(y[te], pred))
            f_f1.append(f1_score(y[te], pred))
            f_jacc.append(tp / max(tp + fp + fn, 1))
            f_auc.append(roc_auc_score(y[te], prob))
            f_loss.append(log_loss(y[te], prob))
            f_brier.append(brier_score_loss(y[te], prob))
            f_tr.append(tr_sec)
            f_inf.append(inf_ms_1k)

        rows.append({
            "experiment": label, "cv": "spatial_0.5deg", "model": model_type, "seed": seed,
            "acc": np.mean(f_acc), "prec": np.mean(f_prec), "rec": np.mean(f_rec),
            "f1": np.mean(f_f1), "jaccard": np.mean(f_jacc), "auc": np.mean(f_auc),
            "logloss": np.mean(f_loss), "brier": np.mean(f_brier),
            "train_s_per_fold": np.mean(f_tr), "infer_ms_1k": np.mean(f_inf),
        })

    res = pd.DataFrame(rows)
    log(
        f"{label:36s} | Acc: {res['acc'].mean():.4f}±{res['acc'].std():.4f} | "
        f"AUC: {res['auc'].mean():.4f}±{res['auc'].std():.4f} | "
        f"Brier: {res['brier'].mean():.4f} | Train: {res['train_s_per_fold'].mean():.2f}s"
    )
    return rows


def save_feature_importance_plot(X, y, feature_names):
    prep = PaperFCFPreprocessor(feature_names).fit(X)
    Xp = prep.transform(X)

    lgb_m = lgb.LGBMClassifier(
        objective="binary", n_estimators=100, learning_rate=0.1,
        num_leaves=31, random_state=42, verbose=-1
    ).fit(Xp, y)
    xgb_m = xgb.XGBClassifier(
        objective="binary:logistic", eval_metric="logloss",
        n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42
    ).fit(Xp, y)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, model, title in [
        (axes[0], xgb_m, "XGBoost Feature Importance"),
        (axes[1], lgb_m, "LightGBM Feature Importance")
    ]:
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
        log(f"Paper-matched sample built: {len(y)} points ({y.sum()} flood, {(1 - y).sum()} unbuffered non-flood)")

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
    dam_cols = base_cols + ["DTDam_km"]
    log(f"Valid rows after NoData drop: {len(df)} | Features: {len(base_cols)} | Spatial Blocks: {df['spatial_block'].nunique()}")

    X_base = df[base_cols].values
    X_dam = df[dam_cols].values
    y_all = df["target"].values
    groups = df["spatial_block"].values

    all_rows = []
    # Baseline 10-fold CV (4 GBDT models + MLP)
    all_rows += eval_10fold_multiseed(X_base, y_all, base_cols, "lgb",      "LightGBM Baseline (10-Fold)")
    all_rows += eval_10fold_multiseed(X_base, y_all, base_cols, "xgb",      "XGBoost Baseline (10-Fold)")
    all_rows += eval_10fold_multiseed(X_base, y_all, base_cols, "catboost", "CatBoost Baseline (10-Fold)")
    all_rows += eval_10fold_multiseed(X_base, y_all, base_cols, "hgb",      "HistGradBoost Baseline (10-Fold)")
    all_rows += eval_10fold_multiseed(X_base, y_all, base_cols, "mlp",      "MLP Baseline (10-Fold)")

    # Novelty (+DTDam_km) on 10-fold CV
    all_rows += eval_10fold_multiseed(X_dam, y_all, dam_cols, "lgb",      "LightGBM + DTDam_km (10-Fold)")
    all_rows += eval_10fold_multiseed(X_dam, y_all, dam_cols, "xgb",      "XGBoost + DTDam_km (10-Fold)")
    all_rows += eval_10fold_multiseed(X_dam, y_all, dam_cols, "catboost", "CatBoost + DTDam_km (10-Fold)")

    # Spatial Block CV (0.5 deg)
    all_rows += eval_spatial_multiseed(X_base, y_all, base_cols, groups, "lgb",      False, "LightGBM Spatial CV")
    all_rows += eval_spatial_multiseed(X_dam,  y_all, dam_cols,  groups, "lgb",      False, "LightGBM + DTDam_km Spatial CV")
    all_rows += eval_spatial_multiseed(X_dam,  y_all, dam_cols,  groups, "lgb",      True,  "LightGBM + DTDam_km Spatial Calib")
    all_rows += eval_spatial_multiseed(X_base, y_all, base_cols, groups, "catboost", False, "CatBoost Spatial CV")

    # Save raw and summary CSVs for d3-final repo reproducibility
    raw_df = pd.DataFrame(all_rows)
    raw_csv = os.path.join(LOG_DIR, "d3_raw_results.csv")
    raw_df.to_csv(raw_csv, index=False)

    numeric_cols = ["acc", "prec", "rec", "f1", "jaccard", "auc", "logloss", "brier", "train_s_per_fold", "infer_ms_1k"]
    summary_df = raw_df.groupby(["experiment", "cv", "model"], sort=False)[numeric_cols].agg(["mean", "std"])
    summary_csv = os.path.join(LOG_DIR, "d3_summary.csv")
    summary_df.to_csv(summary_csv)
    log(f"Saved D3 raw results to {raw_csv} and summary to {summary_csv}")

    save_feature_importance_plot(X_base, y_all, base_cols)


if __name__ == "__main__":
    main()