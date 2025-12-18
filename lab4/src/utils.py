# utils.py
import re
import pandas as pd
import numpy as np
from dateutil.parser import parse

def try_parse_date_token(token):
    """Спроба розпізнати широкий набір дат/кварталів/місяців (повертає pd.Timestamp або None)."""
    if token is None:
        return None
    t = str(token).strip()
    if t == '' or t.lower() in ('nan','none'):
        return None
    # Common quarter formats: 2013-Q4, 2013Q4, 2013 Q4
    m = re.match(r'^\s*(\d{4})\s*[- ]?\s*[Qq]\s*([1-4])\s*$', t)
    if m:
        y = int(m.group(1)); q = int(m.group(2))
        month = q*3
        return pd.Timestamp(year=y, month=month, day=1) + pd.offsets.MonthEnd(0)
    m2 = re.match(r'^\s*(\d{4})[Qq]([1-4])\s*$', t)
    if m2:
        y = int(m2.group(1)); q = int(m2.group(2))
        month = q*3
        return pd.Timestamp(year=y, month=month, day=1) + pd.offsets.MonthEnd(0)
    # Year-month like 2014-01 or 2014/01 or 2014 Jan
    try:
        dt = pd.to_datetime(t, errors='coerce')
        if pd.notna(dt):
            return dt
    except Exception:
        pass
    # sometimes header may be '2013-Q4' with trailing spaces or unicode — handled above
    return None

def is_date_like(s):
    return try_parse_date_token(s) is not None

def safe_float(x):
    if x is None:
        return np.nan
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    try:
        # remove common thousand separators and currency signs
        st = str(x).strip()
        st = re.sub(r'[£$€,]', '', st)
        return float(st)
    except Exception:
        return np.nan
