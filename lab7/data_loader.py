import pandas as pd
import numpy as np

def load_real_data(path="data/Oschadbank (USD).xls"):
    df = pd.read_excel(path)
    df = df.dropna(how="all")

    numeric = df.select_dtypes(include=[np.number])
    return {
        "Купівля": numeric.iloc[:, 0].values,
        "Продаж": numeric.iloc[:, 1].values,
        "КурсНБУ": numeric.iloc[:, 2].values
    }
