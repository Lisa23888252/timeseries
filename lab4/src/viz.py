# src/viz.py
import matplotlib.pyplot as plt
import os
import seaborn as sns
import pandas as pd
import numpy as np
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

def savefig(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)

def plot_series(s, title, path=None):
    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(s.index, s.values, marker='o', linewidth=1)
    ax.set_title(title)
    ax.grid(True)
    if path:
        savefig(fig, path)
    else:
        plt.show()

def plot_decomposition_stl(res, title, path=None):
    fig = res.plot()
    fig.suptitle(title)
    if path:
        savefig(fig, path)
    else:
        plt.show()

def plot_acf_pacf(series, lags=24, title=None, path=None):
    fig, axes = plt.subplots(2,1, figsize=(10,6))
    try:
        plot_acf(series.dropna(), lags=lags, ax=axes[0], zero=False)
    except Exception:
        axes[0].plot([])
    try:
        plot_pacf(series.dropna(), lags=lags, ax=axes[1], zero=False, method='yw')
    except Exception:
        axes[1].plot([])
    if title:
        fig.suptitle(title)
    if path:
        savefig(fig, path)
    else:
        plt.show()

def plot_compare(real, synth, title, path=None):
    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(real.index, real.values, label='real', linewidth=1)
    ax.plot(synth.index, synth.values, label='synth', linewidth=1, alpha=0.8)
    ax.set_title(title)
    ax.legend()
    if path:
        savefig(fig, path)
    else:
        plt.show()

def plot_corr_matrix(corr_df, title, path=None, annot=False):
    fig, ax = plt.subplots(figsize=(8,6))
    sns.heatmap(corr_df, ax=ax, annot=annot, fmt=".2f", cmap='coolwarm', square=True)
    ax.set_title(title)
    if path:
        savefig(fig, path)
    else:
        plt.show()

def plot_representatives_grid(series_dict, rep_names, out_dir, cols=2):
    """
    Робить індивідуальні картинки для кожного представника і складає grid в один PNG.
    """
    os.makedirs(out_dir, exist_ok=True)
    img_paths = []
    for name in rep_names:
        s = series_dict.get(name)
        if s is None or len(s.dropna())==0:
            continue
        fname = f"{name.replace('/','_').replace('::','__')}.png"
        path = os.path.join(out_dir, fname)
        plot_series(s, title=name, path=path)
        img_paths.append(path)
    # grid
    if len(img_paths) == 0:
        return
    rows = int(np.ceil(len(img_paths)/cols))
    fig, axs = plt.subplots(rows, cols, figsize=(cols*5, rows*3), squeeze=False)
    idx = 0
    for r in range(rows):
        for c in range(cols):
            ax = axs[r][c]
            if idx < len(img_paths):
                img = plt.imread(img_paths[idx])
                ax.imshow(img)
                ax.axis('off')
                idx += 1
            else:
                ax.axis('off')
    fig.suptitle("Representative series grid")
    out = os.path.join(out_dir, "representatives_grid.png")
    savefig(fig, out)

def plot_global_clusters_2d(feature_df, labels, sheet_labels, title, path=None):
    from sklearn.decomposition import PCA
    import matplotlib.pyplot as plt
    import os
    import numpy as np
    
    if feature_df.shape[0] < 2:
        return
    
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(feature_df.values)

    fig, ax = plt.subplots(figsize=(10, 7))

    scatter = ax.scatter(
        X_2d[:, 0], X_2d[:, 1],
        c=labels, cmap="tab20", s=80, alpha=0.9
    )

    for i, txt in enumerate(feature_df.index):
        ax.annotate(txt, (X_2d[i, 0], X_2d[i, 1]), fontsize=7, alpha=0.7)

    ax.set_title(title)
    ax.grid(True)

    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, dpi=160, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()
