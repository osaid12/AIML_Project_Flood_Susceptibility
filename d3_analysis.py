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
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    precision_score, recall_score, confusion_matrix,
    brier_score_loss
)
import lightgbm as lgb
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
LOG_FILE = os.path.join(LOG_DIR, "d3_analysis.log")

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


def log(msg):
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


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
            if self.is_direct_[j]:
                normed = (logged - self.mins_[j]) / denom
            else:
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


def build_dataset():
    rng = np.random.default_rng(42)
    all_tifs = sorted(glob.glob(os.path.join(FEATURES_DIR, "*.tif")))
    feature_files = [
        f for f in all_tifs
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

        to_metric = Transformer.from_crs(crs, "EPSG:32642", always_xy=True)
        cand_xm, cand_ym = to_metric.transform(cand_x, cand_y)
        cand_pts = shapely.points(cand_xm, cand_ym)

        in_14 = np.zeros(len(cand_pts), dtype=bool)
        if tree_14 is not None:
            in_14[tree_14.query(cand_pts, predicate="intersects")[0]] = True

        in_22 = np.zeros(len(cand_pts), dtype=bool)
        if tree_22 is not None:
            in_22[tree_22.query(cand_pts, predicate="intersects")[0]] = True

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
        sample_coords = list(zip(xs, ys))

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
    lons, lats = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(xs, ys)
    df["lat"] = lats
    df["lon"] = lons
    df["DTDam_km"] = haversine_min_km(lats, lons, DAMS)
    df["spatial_block"] = np.floor(lats / 0.5).astype(int) * 1000 + np.floor(lons / 0.5).astype(int)
    df["target"] = y
    df = df.dropna().reset_index(drop=True)

    meta_cols = {"target", "DTDam_km", "spatial_block", "lat", "lon"}
    base_cols = [c for c in df.columns if c not in meta_cols]
    log(f"Dataset ready: {len(df)} rows | {len(base_cols)} base features | {df['spatial_block'].nunique()} spatial blocks")
    return df, base_cols


def run_hp_sensitivity(df, base_cols):
    """1. Hyperparameter Sensitivity: num_leaves x learning_rate on 0.5-deg Spatial Block CV."""
    log("--- Running Hyperparameter Sensitivity Sweep (Spatial Block CV) ---")
    X = df[base_cols + ["DTDam_km"]].values
    y = df["target"].values
    groups = df["spatial_block"].values
    feature_names = base_cols + ["DTDam_km"]

    leaves_grid = [15, 31, 63, 127]
    lr_grid = [0.05, 0.1, 0.2]
    gkf = GroupKFold(n_splits=10)

    rows = []
    for lr in lr_grid:
        for leaves in leaves_grid:
            accs, aucs, f1s, briers = [], [], [], []
            for tr, te in gkf.split(X, y, groups=groups):
                pipe = Pipeline([
                    ("prep", PaperFCFPreprocessor(feature_names)),
                    ("clf", lgb.LGBMClassifier(
                        objective="binary", n_estimators=100, learning_rate=lr,
                        num_leaves=leaves, min_child_samples=50, reg_lambda=1.0,
                        random_state=42, n_jobs=4, verbose=-1
                    ))
                ])
                pipe.fit(X[tr], y[tr])
                prob = pipe.predict_proba(X[te])[:, 1]
                pred = (prob >= 0.5).astype(int)
                accs.append(accuracy_score(y[te], pred))
                aucs.append(roc_auc_score(y[te], prob))
                f1s.append(f1_score(y[te], pred))
                briers.append(brier_score_loss(y[te], prob))

            rows.append({
                "learning_rate": lr, "num_leaves": leaves,
                "acc_mean": np.mean(accs), "acc_std": np.std(accs),
                "auc_mean": np.mean(aucs), "auc_std": np.std(aucs),
                "f1_mean": np.mean(f1s), "brier_mean": np.mean(briers)
            })
            log(f"  lr={lr:<4} | num_leaves={leaves:<3} | Acc={np.mean(accs):.4f}±{np.std(accs):.4f} | AUC={np.mean(aucs):.4f} | Brier={np.mean(briers):.4f}")

    hp_df = pd.DataFrame(rows)
    out_csv = os.path.join(LOG_DIR, "d3_hp_sensitivity.csv")
    hp_df.to_csv(out_csv, index=False)

    # Plot AUC & Accuracy vs num_leaves across learning rates
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for lr in lr_grid:
        sub = hp_df[hp_df["learning_rate"] == lr]
        axes[0].plot(sub["num_leaves"], sub["auc_mean"], marker="o", label=f"lr={lr}")
        axes[1].plot(sub["num_leaves"], sub["acc_mean"], marker="s", label=f"lr={lr}")

    axes[0].set_title("Spatial CV ROC-AUC vs. num_leaves")
    axes[0].set_xlabel("num_leaves")
    axes[0].set_ylabel("Mean ROC-AUC")
    axes[0].set_xticks(leaves_grid)
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Spatial CV Accuracy vs. num_leaves")
    axes[1].set_xlabel("num_leaves")
    axes[1].set_ylabel("Mean Accuracy")
    axes[1].set_xticks(leaves_grid)
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    out_png = os.path.join(LOG_DIR, "d3_hp_sensitivity.png")
    plt.savefig(out_png, dpi=200)
    plt.close()
    log(f"Saved HP sensitivity CSV to {out_csv} and plot to {out_png}")


def get_oof_spatial_preds(df, feature_cols):
    X = df[feature_cols].values
    y = df["target"].values
    groups = df["spatial_block"].values
    oof_prob = np.zeros(len(df), dtype=np.float64)

    gkf = GroupKFold(n_splits=10)
    for tr, te in gkf.split(X, y, groups=groups):
        pipe = Pipeline([
            ("prep", PaperFCFPreprocessor(feature_cols)),
            ("clf", lgb.LGBMClassifier(
                objective="binary", n_estimators=100, learning_rate=0.1,
                num_leaves=31, min_child_samples=50, reg_lambda=1.0,
                random_state=42, n_jobs=4, verbose=-1
            ))
        ])
        pipe.fit(X[tr], y[tr])
        oof_prob[te] = pipe.predict_proba(X[te])[:, 1]
    return oof_prob


def compute_subgroup_metrics(sub_df, prob_col, pred_col):
    y_true = sub_df["target"].values
    y_pred = sub_df[pred_col].values
    y_prob = sub_df[prob_col].values
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else np.nan
    return {
        "n_samples": len(sub_df),
        "flood_rate": float(np.mean(y_true)),
        "acc": accuracy_score(y_true, y_pred),
        "prec": precision_score(y_true, y_pred, zero_division=0),
        "rec": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc": auc,
        "fpr": fpr,
        "fnr": fnr,
        "fp": int(fp),
        "fn": int(fn),
    }


def run_subgroup_and_failure_analysis(df, base_cols):
    """2. Regional & Elevation Quartile Breakdown + Failure-Case Spatial Blocks."""
    log("--- Running Subgroup & Failure-Case Analysis (OOF Spatial Block CV) ---")
    dam_cols = base_cols + ["DTDam_km"]
    df = df.copy()
    df["prob_base"] = get_oof_spatial_preds(df, base_cols)
    df["pred_base"] = (df["prob_base"] >= 0.5).astype(int)
    df["prob_dam"] = get_oof_spatial_preds(df, dam_cols)
    df["pred_dam"] = (df["prob_dam"] >= 0.5).astype(int)

    # Latitude zones (rough proxy for South/Sindh-Balochistan, Central/Punjab, North/KP-GB-AJK)
    df["lat_zone"] = pd.cut(
        df["lat"],
        bins=[-90, 28.0, 32.5, 90],
        labels=["South (<28.0°N)", "Central (28.0–32.5°N)", "North (>32.5°N)"]
    )
    # Elevation quartiles
    elev_col = "elevation" if "elevation" in df.columns else [c for c in base_cols if "elev" in c.lower()][0]
    df["elev_quartile"] = pd.qcut(df[elev_col], q=4, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"])

    sg_rows = []
    for group_col in ["lat_zone", "elev_quartile"]:
        for grp_name, sub in df.groupby(group_col, observed=False):
            m_base = compute_subgroup_metrics(sub, "prob_base", "pred_base")
            m_dam = compute_subgroup_metrics(sub, "prob_dam", "pred_dam")
            m_base.update({"dimension": group_col, "subgroup": str(grp_name), "model": "Baseline"})
            m_dam.update({"dimension": group_col, "subgroup": str(grp_name), "model": "+DTDam_km"})
            sg_rows.extend([m_base, m_dam])

            log(
                f"  [{group_col}] {str(grp_name):22s} (n={len(sub):4d}) | "
                f"Base Acc={m_base['acc']:.4f} F1={m_base['f1']:.4f} (FPR={m_base['fpr']:.3f}, FNR={m_base['fnr']:.3f}) | "
                f"+Dam Acc={m_dam['acc']:.4f} F1={m_dam['f1']:.4f} (ΔAcc={m_dam['acc']-m_base['acc']:+.4f})"
            )

    sg_df = pd.DataFrame(sg_rows)
    sg_csv = os.path.join(LOG_DIR, "d3_subgroup_analysis.csv")
    sg_df.to_csv(sg_csv, index=False)

    # Plot regional & elevation quartile accuracy comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, dim, title in [
        (axes[0], "lat_zone", "Spatial CV Accuracy by Latitude Zone"),
        (axes[1], "elev_quartile", "Spatial CV Accuracy by Elevation Quartile"),
    ]:
        sub_b = sg_df[(sg_df["dimension"] == dim) & (sg_df["model"] == "Baseline")]
        sub_d = sg_df[(sg_df["dimension"] == dim) & (sg_df["model"] == "+DTDam_km")]
        x = np.arange(len(sub_b))
        w = 0.36
        ax.bar(x - w / 2, sub_b["acc"], width=w, label="Baseline (10 feats)", color="#7f8c8d")
        ax.bar(x + w / 2, sub_d["acc"], width=w, label="+DTDam_km (11 feats)", color="#1f4e78")
        ax.set_xticks(x)
        ax.set_xticklabels(sub_b["subgroup"], rotation=15, ha="right")
        ax.set_ylim(0.5, 1.0)
        ax.set_ylabel("Accuracy")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.legend()

    plt.tight_layout()
    sg_png = os.path.join(LOG_DIR, "d3_subgroup_analysis.png")
    plt.savefig(sg_png, dpi=200)
    plt.close()

    # Failure-case spatial blocks (minimum 50 samples) where +DTDam_km underperforms baseline
    blk_rows = []
    for blk, sub in df.groupby("spatial_block"):
        if len(sub) < 50:
            continue
        acc_base = accuracy_score(sub["target"], sub["pred_base"])
        acc_dam = accuracy_score(sub["target"], sub["pred_dam"])
        blk_rows.append({
            "spatial_block": int(blk),
            "n_samples": len(sub),
            "mean_lat": float(sub["lat"].mean()),
            "mean_lon": float(sub["lon"].mean()),
            "mean_elev_m": float(sub[elev_col].mean()),
            "mean_DTDam_km": float(sub["DTDam_km"].mean()),
            "flood_rate": float(sub["target"].mean()),
            "acc_base": acc_base,
            "acc_dam": acc_dam,
            "delta_acc_dam_minus_base": acc_dam - acc_base,
        })

    blk_df = pd.DataFrame(blk_rows).sort_values("delta_acc_dam_minus_base", ascending=True)
    blk_csv = os.path.join(LOG_DIR, "d3_failure_blocks.csv")
    blk_df.to_csv(blk_csv, index=False)

    log("  Top 5 spatial blocks (n>=50) where +DTDam_km HURTS accuracy:")
    for _, r in blk_df.head(5).iterrows():
        log(
            f"    Block {int(r['spatial_block'])} (lat={r['mean_lat']:.2f}, lon={r['mean_lon']:.2f}, n={int(r['n_samples'])}) | "
            f"DTDam={r['mean_DTDam_km']:.1f}km | Base={r['acc_base']:.4f} -> +Dam={r['acc_dam']:.4f} (Δ={r['delta_acc_dam_minus_base']:+.4f})"
        )

    log(f"Saved subgroup CSV to {sg_csv}, plot to {sg_png}, and failure blocks CSV to {blk_csv}")


def main():
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        f.write("")
    df, base_cols = build_dataset()
    run_hp_sensitivity(df, base_cols)
    run_subgroup_and_failure_analysis(df, base_cols)
    log("All D3 analyses complete.")


if __name__ == "__main__":
    main()