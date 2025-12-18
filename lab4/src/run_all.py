import os
import json
from .loader import extract_all_timeseries_by_sheet
from .preprocess import infer_and_regularize
from .decomposition import decompose_series
from .clustering import choose_representatives_for_sheet, cluster_kmeans, cluster_hierarchical
from .features import extract_features
from .synth import fit_sarima_and_simulate, evaluate_real_vs_synth
from .viz import (
    plot_decomposition_stl, plot_acf_pacf, plot_compare,
    plot_corr_matrix, plot_representatives_grid, plot_series, plot_global_clusters_2d  
)
import pandas as pd

OUT = "outputs"

def ensure_dirs():
    os.makedirs(OUT, exist_ok=True)

def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)

def process_sheet(sheet_name, series_dict, n_reps=2):
    """
    series_dict: {series_name: pd.Series}

    Додається:
    - кореляційний аналіз між представниками (Pearson)
    - збереження матриць у correlation/
    """
    from sklearn.cluster import KMeans
    from .clustering import choose_representatives_for_sheet, plot_feature_clusters_2d
    from .preprocess import infer_and_regularize
    from .decomposition import decompose_series
    from .features import extract_features
    from .synth import fit_sarima_and_simulate, evaluate_real_vs_synth
    from .viz import (
        plot_decomposition_stl, plot_acf_pacf, plot_compare,
        plot_corr_matrix, plot_representatives_grid, plot_series
    )
    import os
    import json
    import pandas as pd
    import numpy as np

    sheet_dir = os.path.join("outputs", sheet_name.replace("/", "_"))
    os.makedirs(sheet_dir, exist_ok=True)
    os.makedirs(os.path.join(sheet_dir, "representatives"), exist_ok=True)
    os.makedirs(os.path.join(sheet_dir, "decomposition"), exist_ok=True)
    os.makedirs(os.path.join(sheet_dir, "correlation"), exist_ok=True)
    os.makedirs(os.path.join(sheet_dir, "synth"), exist_ok=True)
    os.makedirs(os.path.join(sheet_dir, "features"), exist_ok=True)

    # ========================
    # 1. Регуляризація
    # ========================
    cleaned = {}
    for name, s in series_dict.items():
        try:
            sreg = infer_and_regularize(s)
            if len(sreg.dropna()) >= 3:
                cleaned[name] = sreg
        except:
            pass

    if len(cleaned) == 0:
        print(f"Sheet {sheet_name}: no usable series after cleaning.")
        return

    # ========================
    # 2. Фічі та представники
    # ========================
    pick_res = choose_representatives_for_sheet(cleaned, n_reps=n_reps)
    feature_df = pick_res.get("feature_df", None)
    reps = pick_res.get("representatives", [])

    if feature_df is not None and not feature_df.empty:
        feature_df.to_csv(os.path.join(sheet_dir, "features", "feature_matrix.csv"))

        # 2D visualization of feature clustering
        try:
            from sklearn.decomposition import PCA
            n_clusters = min(4, feature_df.shape[0])
            kmeans = KMeans(n_clusters=n_clusters, random_state=42)
            labels = kmeans.fit_predict(feature_df.values)
            cluster_plot_path = os.path.join(sheet_dir, "features", "clusters_2d.png")
            plot_feature_clusters_2d(feature_df, labels, title=f"{sheet_name} clusters", path=cluster_plot_path)
        except Exception:
            pass

    # fallback reps
    if len(reps) == 0:
        sorted_by_len = sorted(cleaned.items(), key=lambda x: len(x[1].dropna()), reverse=True)
        reps = [k for k,_ in sorted_by_len[:n_reps]]

    with open(os.path.join(sheet_dir, "representatives", "representatives.json"), "w", encoding="utf-8") as f:
        json.dump({"representatives": reps}, f, indent=2, ensure_ascii=False)

    # representative grid
    try:
        plot_representatives_grid(cleaned, reps,
            out_dir=os.path.join(sheet_dir, "representatives"), cols=2)
    except:
        pass

    # ================================
    # 3. КОРЕЛЯЦІЙНИЙ АНАЛІЗ
    # ================================
    corr_dir = os.path.join(sheet_dir, "correlation")

    # ---------- (A) Повна кореляційна матриця (усі серії листа) ----------
    try:
        if len(cleaned) >= 2:
            df_all = pd.DataFrame(cleaned)
            df_all = df_all.loc[df_all.notna().sum(axis=1) >= 2]

            if df_all.shape[1] >= 2:
                full_corr = df_all.corr()
                full_corr.to_csv(os.path.join(corr_dir, "full_corr_matrix.csv"))

                plot_corr_matrix(
                    full_corr,
                    title=f"{sheet_name} – FULL Pearson Correlation",
                    path=os.path.join(corr_dir, "full_corr_heatmap.png")
                )
    except Exception as e:
        print("Full correlation error:", e)

    # ---------- (B) Кореляція тільки між представниками ----------
    try:
        rep_series_df = pd.DataFrame({r: cleaned[r] for r in reps}).dropna()

        if rep_series_df.shape[1] > 1:
            reps_corr = rep_series_df.corr()
            reps_corr.to_csv(os.path.join(corr_dir, "reps_corr_matrix.csv"))

            plot_corr_matrix(
                reps_corr,
                title=f"{sheet_name} – Representatives Pearson Correlation",
                path=os.path.join(corr_dir, "reps_corr_heatmap.png")
            )
    except Exception as e:
        print("Reps correlation error:", e)

    # ================================
    # 4. Глибокий аналіз представників
    # ================================
    summary = {}
    for rep in reps:
        try:
            s = cleaned.get(rep)
            if s is None or len(s.dropna()) < 4:
                continue

            # series plot
            plot_series(s, title=rep,
                path=os.path.join(sheet_dir, "representatives", f"{rep.replace('::','__')}_series.png"))

            # decomposition
            dec = decompose_series(s, method='stl')
            if dec is not None:
                plot_decomposition_stl(dec, title=rep,
                    path=os.path.join(sheet_dir, "decomposition", f"{rep.replace('::','__')}_decomp.png"))

            # ACF/PACF
            try:
                plot_acf_pacf(
                    s,
                    lags=min(24, max(6, len(s)//2)),
                    title=f"ACF/PACF {rep}",
                    path=os.path.join(sheet_dir, "representatives", f"{rep.replace('::','__')}_acf_pacf.png")
                )
            except:
                pass

            # features
            feats = extract_features(s)
            summary[rep] = {"features": feats}

            # synthetic
            sim, meta = fit_sarima_and_simulate(s, n_periods=len(s))
            evalm = evaluate_real_vs_synth(s, sim)
            summary[rep]["synth_eval"] = evalm
            summary[rep]["synth_meta"] = meta

            try:
                sim.index = s.index[:len(sim)]
                plot_compare(
                    s, sim,
                    title=f"Real vs Synth {rep}",
                    path=os.path.join(sheet_dir, "synth", f"{rep.replace('::','__')}_cmp.png"))
            except:
                pass

        except Exception as e:
            print("rep analysis error", rep, e)

    with open(os.path.join(sheet_dir, "features", "representatives_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Finished sheet: {sheet_name}. Representatives: {reps}")


def run_global_clustering(all_sheets_dict, out_dir="outputs/global_clustering", n_clusters=6):
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
    import pandas as pd
    import os

    os.makedirs(out_dir, exist_ok=True)

    all_rows = []
    all_names = []
    all_sheet_names = []

    # зібрати всі фічі по всіх листах
    for sheet, ser_dict in all_sheets_dict.items():
        for name, s in ser_dict.items():
            if len(s.dropna()) < 4:
                continue
            feats = extract_features(s)
            all_rows.append(feats)
            all_names.append(f"{sheet}::{name}")
            all_sheet_names.append(sheet)

    if len(all_rows) < 6:
        print("Глобальна кластеризація: недостатньо серій.")
        return

    feature_df = pd.DataFrame(all_rows, index=all_names).fillna(0)

    # стандартизація
    scaler = StandardScaler()
    X = scaler.fit_transform(feature_df.values)

    # KMeans
    kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=10)
    labels = kmeans.fit_predict(X)

    # зберегти фічі та кластери
    feature_df["cluster"] = labels
    feature_df["sheet"] = all_sheet_names
    feature_df.to_csv(os.path.join(out_dir, "global_feature_matrix.csv"))

    # Побудувати 2D кластеризацію
    plot_global_clusters_2d(
        feature_df.drop(columns=["cluster", "sheet"]),
        labels,
        sheet_labels=all_sheet_names,
        title="Global PCA Clustering (6 clusters)",
        path=os.path.join(out_dir, "global_clusters_2d.png")
    )

    print("Глобальна кластеризація завершена. Результати у:", out_dir)


def main(input_path="data/Data_Set_4.xlsx", n_reps_per_sheet=2):
    ensure_dirs()
    sheets = extract_all_timeseries_by_sheet(input_path)
    run_global_clustering(sheets)
    sheets_with_series = {k:v for k,v in sheets.items() if v}
    print(f"Found {len(sheets_with_series)} sheets with series.")
    for sheet_name, series_dict in sheets_with_series.items():
        process_sheet(sheet_name, series_dict, n_reps=n_reps_per_sheet)
    print("All done. Outputs in", OUT)

if __name__ == "__main__":
    main()
