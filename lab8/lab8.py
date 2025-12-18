import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

file_path = "Pr_1.xls"

# ліва таблиця — перші 6 колонок
sales_df = pd.read_excel(
    file_path,
    usecols="A:F"
)

sales_df.columns = [
    "ShopID",
    "Date",
    "MonthName",
    "Quantity",
    "Cost",
    "Price"
]

sales_df["Date"] = pd.to_datetime(sales_df["Date"])



# права таблиця (код магазину + регіон)
regions_df = pd.read_excel(file_path)

regions_df = regions_df[["Код магазину.1", "Регіон"]]
regions_df.columns = ["ShopID", "Region"]

regions_df = regions_df.dropna()
regions_df["ShopID"] = regions_df["ShopID"].astype(int)





df = sales_df.merge(
    regions_df,
    on="ShopID",
    how="left"
)

print(df["Region"].value_counts())


df["Sales"] = df["Quantity"] * df["Price"]
df["Profit"] = df["Quantity"] * (df["Price"] - df["Cost"])


df["Month"] = df["Date"].dt.to_period("M")

daily = (
    df.groupby(["Date", "Region"])
    .agg({"Sales": "sum", "Profit": "sum"})
    .reset_index()
)

daily = daily.sort_values(["Region", "Date"])
daily["t"] = daily.groupby("Region").cumcount()




forecast_horizon = 30  # 30 днів вперед

for region in daily["Region"].dropna().unique():
    r = daily[daily["Region"] == region]

    if len(r) < 2:
        continue

    X = r[["t"]]
    y = r["Sales"]

    model = LinearRegression()
    model.fit(X, y)

    future_t = np.arange(
        r["t"].max() + 1,
        r["t"].max() + 1 + forecast_horizon
    ).reshape(-1, 1)

    forecast = model.predict(future_t)

    # ===== ОКРЕМИЙ ГРАФІК ДЛЯ КОЖНОГО РЕГІОНУ =====
    plt.figure(figsize=(9, 5))
    plt.plot(r["t"], y, label="Фактичні продажі")
    plt.plot(future_t, forecast, "--", label="Прогноз (МНК)")
    plt.title(f"Динаміка та прогноз продажів — {region}")
    plt.xlabel("Час (дні)")
    plt.ylabel("Продажі")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()
