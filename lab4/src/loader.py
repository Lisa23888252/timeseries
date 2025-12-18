# src/loader.py
import pandas as pd
import re
from .utils import try_parse_date_token, is_date_like, safe_float
import os

def read_all_sheets(path):
    xls = pd.ExcelFile(path, engine='openpyxl')
    sheets = {}
    for s in xls.sheet_names:
        # read without header (raw) to be robust
        df = pd.read_excel(xls, sheet_name=s, header=None, engine='openpyxl')
        sheets[s] = df
    return sheets

def find_date_header_rows(df, max_rows=15):
    """
    Шукаємо рядки з >=3 date-like токенів (заголовки дат у стовпцях).
    """
    rows = []
    nrows = min(df.shape[0], max_rows)
    for r in range(nrows):
        row = df.iloc[r].tolist()
        count = sum(1 for v in row if is_date_like(v))
        if count >= 3:
            rows.append(r)
    return rows

def extract_series_from_block(df, header_row, date_cols, sheet_name=None):
    import pandas as pd
    import re
    results = {}
    nrows, ncols = df.shape
    dates = [try_parse_date_token(df.iat[header_row, c]) for c in date_cols]
    date_idx = pd.to_datetime([d for d in dates if d is not None])

    max_scan = min(300, nrows - header_row - 1)
    for offset in range(1, max_scan+1):
        r = header_row + offset
        rowvals = [df.iat[r, c] if c < ncols else None for c in date_cols]
        nums = [safe_float(v) for v in rowvals]
        non_na = sum(1 for x in nums if pd.notna(x))
        if non_na >= max(3, int(0.4*len(nums))):
            # визначаємо ім'я ряду
            name = None
            first_date_col = date_cols[0]
            for c in range(0, first_date_col):
                if c < ncols:
                    v = df.iat[r, c]
                    if isinstance(v, str) and v.strip() != '':
                        name = v.strip()
                        break
            if not name:
                up = header_row - 1
                if up >= 0:
                    upv = df.iat[up, 0] if df.shape[1] > 0 else None
                    if isinstance(upv, str) and upv.strip() != '':
                        name = upv.strip()
            if not name:
                name = f"row_{r}"

            # сформуємо key без backslash у f-string
            safe_name = re.sub(r'[^\w\-.]', '_', name)[:120]
            key = f"{sheet_name}::{safe_name}" if sheet_name else safe_name

            # map numbers to available dates
            vals = []
            times = []
            for d, val in zip(dates, nums):
                if d is not None and pd.notna(val):
                    times.append(d)
                    vals.append(val)
            if len(vals) >= 3:
                s = pd.Series(data=vals, index=pd.to_datetime(times))
                results[key] = s.sort_index()
    return results


def extract_all_timeseries_by_sheet(path):
    """
    Повертає: dict { sheet_name: { series_name: pd.Series, ... }, ... }
    Пропускає листи без знайдених рядів (повертає пустий dict для таких листів).
    """
    sheets = read_all_sheets(path)
    all_by_sheet = {}
    for sheet_name, df in sheets.items():
        df2 = df.dropna(how='all').dropna(axis=1, how='all')
        if df2.shape[0] == 0 or df2.shape[1] == 0:
            all_by_sheet[sheet_name] = {}
            continue
        header_rows = find_date_header_rows(df2, max_rows=15)
        found = {}
        if not header_rows:
            # rotated case: dates in first column
            col0 = df2.iloc[:,0].tolist() if df2.shape[1]>0 else []
            date_count = sum(1 for v in col0[:80] if is_date_like(v))
            if date_count >= 3:
                # find first index where dates start
                start = None
                for i, v in enumerate(col0[:120]):
                    if is_date_like(v):
                        start = i
                        break
                if start is not None:
                    dates = [try_parse_date_token(x) for x in df2.iloc[start:,0].tolist()]
                    for c in range(1, df2.shape[1]):
                        colvals = df2.iloc[start:, c].tolist()
                        nums = [safe_float(x) for x in colvals]
                        times=[]; vals=[]
                        for d,v in zip(dates, nums):
                            if d is not None and not pd.isna(v):
                                times.append(d); vals.append(v)
                        if len(vals) >= 3:
                            key = f"{sheet_name}::col{c}"
                            found[key] = pd.Series(vals, index=pd.to_datetime(times)).sort_index()
        else:
            for hr in header_rows:
                rowvals = df2.iloc[hr].tolist()
                date_cols = [i for i,v in enumerate(rowvals) if is_date_like(v)]
                # split contiguous blocks
                blocks = []
                if date_cols:
                    block=[date_cols[0]]
                    for idx in date_cols[1:]:
                        if idx == block[-1]+1:
                            block.append(idx)
                        else:
                            blocks.append(block); block=[idx]
                    blocks.append(block)
                    for b in blocks:
                        res = extract_series_from_block(df2, hr, b, sheet_name)
                        for k,v in res.items():
                            found[k] = v
        all_by_sheet[sheet_name] = found
    return all_by_sheet
