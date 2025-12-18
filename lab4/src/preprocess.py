# preprocess.py
import pandas as pd
import numpy as np

def ensure_datetime_index(s):
    s = s.copy()
    s.index = pd.to_datetime(s.index)
    s = s.sort_index()
    return s

def infer_and_regularize(s, prefer='quarterly'):
    """
    Спроба привести індекс до регулярної частоти:
    - визначаємо infer_freq; якщо None, пробуємо виявити квартальність / місячність
    - повертаємо reindexed series (інтерполяція лінійна)
    """
    s = ensure_datetime_index(s)
    if len(s) < 4:
        return s
    freq = pd.infer_freq(s.index)
    if freq is None:
        # check if quarterly: month values are 3,6,9,12
        months = list(sorted({d.month for d in s.index}))
        if set(months).issubset({3,6,9,12}) and len(months)<=4:
            freq = 'Q'
        elif len(s) >= 12:
            freq = 'MS'
        else:
            # fallback to period between first two entries
            diffs = (s.index.to_series().diff().dropna()).map(lambda x: x.days).unique()
            if any(d>60 and d<100 for d in diffs):
                freq = 'Q'
            else:
                freq = None
    if freq is None:
        return s
    # create full index from min->max with freq
    try:
        if freq.startswith('Q'):
            new_idx = pd.date_range(start=s.index.min(), end=s.index.max(), freq='Q')
        elif freq.startswith('M'):
            new_idx = pd.date_range(start=s.index.min(), end=s.index.max(), freq='MS')
        else:
            new_idx = pd.date_range(start=s.index.min(), end=s.index.max(), freq=freq)
        s2 = s.reindex(new_idx)
        s2 = s2.interpolate(method='linear', limit_direction='both')
        return s2
    except Exception:
        return s

def normalize(s):
    s = s.copy().astype(float)
    mu = s.mean()
    sd = s.std()
    if pd.isna(sd) or sd==0:
        return s - mu
    return (s - mu)/sd
