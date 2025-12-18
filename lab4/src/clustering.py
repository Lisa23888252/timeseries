# src/clustering.py
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
from .features import extract_features
from sklearn.cluster import KMeans, AgglomerativeClustering
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def build_feature_matrix_for_sheet(series_dict):
    """
    series_dict: {name: pd.Series}
    return feature_df indexed by series name
    """
    rows = []
    names = []
    for name, s in series_dict.items():
        if s is None or len(s.dropna()) < 4:
            continue
        feats = extract_features(s)
        names.append(name)
        rows.append(feats)
    if len(rows) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(rows, index=names).fillna(0)
    return df

def pick_top_representatives_by_centroid(feature_df, n_reps=2):
    """
    Вибирає n_reps найтиповіших рядів: найближчих до центроїда у стандартизованому просторі.
    Повертає список імен (може бути менше, якщо недостатньо рядків).
    """
    if feature_df.shape[0] == 0:
        return []
    scaler = StandardScaler()
    X = scaler.fit_transform(feature_df.values)
    centroid = X.mean(axis=0).reshape(1, -1)
    dists = cdist(X, centroid).reshape(-1)
    order = np.argsort(dists)
    chosen = [feature_df.index[i] for i in order[:min(n_reps, len(order))]]
    return chosen

def choose_representatives_for_sheet(series_dict, n_reps=2):
    """
    Комфортна оболонка: будує feature_df і повертає словник:
      { 'feature_df': df, 'representatives': [name1, name2,...] }
    """
    feature_df = build_feature_matrix_for_sheet(series_dict)
    if feature_df.shape[0] == 0:
        return {"feature_df": feature_df, "representatives": []}
    reps = pick_top_representatives_by_centroid(feature_df, n_reps=n_reps)
    # If less than n_reps but more series exist, try to include the next best by variation
    if len(reps) < n_reps and feature_df.shape[0] > len(reps):
        # fill by length or by std
        remaining = [n for n in feature_df.index if n not in reps]
        # choose by longest series length fallback (if available, length encoded elsewhere) — here choose by std
        extras = sorted(remaining, key=lambda x: feature_df.loc[x].std(), reverse=True)
        for e in extras:
            if e not in reps:
                reps.append(e)
            if len(reps) >= n_reps:
                break
    return {"feature_df": feature_df, "representatives": reps}

def cluster_kmeans(feature_df, k=3):
    if feature_df.shape[0] < k:
        k = feature_df.shape[0]
    km = KMeans(n_clusters=k, random_state=42)
    labels = km.fit_predict(feature_df.values)
    df = feature_df.copy()
    df['cluster'] = labels
    return df, km

def cluster_hierarchical(feature_df, k=3):
    if feature_df.shape[0] < k:
        k = feature_df.shape[0]
    hc = AgglomerativeClustering(n_clusters=k)
    labels = hc.fit_predict(feature_df.values)
    df = feature_df.copy()
    df['cluster'] = labels
    return df, hc

def plot_feature_clusters_2d(feature_df, cluster_labels, title, path=None):
    import os
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    """
    feature_df: DataFrame з фічами
    cluster_labels: np.array або list з кластерними мітками
    """
    if feature_df.shape[0] < 2:
        return
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(feature_df.values)
    fig, ax = plt.subplots(figsize=(8,6))
    scatter = ax.scatter(X_2d[:,0], X_2d[:,1], c=cluster_labels, cmap='tab10', s=80)
    for i, txt in enumerate(feature_df.index):
        ax.annotate(txt, (X_2d[i,0], X_2d[i,1]), fontsize=8, alpha=0.7)
    ax.set_title(title)
    ax.grid(True)
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, dpi=160, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()