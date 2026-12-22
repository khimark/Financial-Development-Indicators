import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load
df = pd.read_csv("clean_financial_development.csv")

print("Shape:", df.shape) # expect (110, 10)
print(df.head())
print("\nMissing values per column:")
print(df.isna().sum())

# 2. Summary statistics
print("\nSummary:")
print(df.describe().round(2).T)

# 3. Average by country
print("\nAverage by country:")
avg = df.groupby("Country").mean(numeric_only=True).round(2)
print(avg)

# 4. Correlation with GDP per capita
print("\nCorrelation with GDP_per_capita:")
corr = df.corr(numeric_only=True)["GDP_per_capita"].sort_values(ascending=False)
print(corr.round(3))

# 5. Scatter: Private Credit vs GDP per capita
plt.figure(figsize=(9, 6))
sns.scatterplot(data=df, x="Private_Credit_GDP", y="GDP_per_capita", hue="Country", s=90)
plt.title("Private Credit (% GDP) vs GDP per Capita")
plt.xlabel("Private Credit by Banks (% of GDP)")
plt.ylabel("GDP per Capita (US$)")
plt.tight_layout()
plt.savefig("scatter_credit_gdp.png", dpi=300)
plt.show()

# 6. Trend: Private Credit over time
plt.figure(figsize=(10, 6))
sns.lineplot(data=df, x="Year", y="Private_Credit_GDP", hue="Country", marker="o")
plt.title("Private Credit to GDP Trend (2000-2021)")
plt.ylabel("Private Credit (% of GDP)")
plt.tight_layout()
plt.savefig("trend_private_credit.png", dpi=300)
plt.show()

# 7. Correlation heatmap
plt.figure(figsize=(9, 7))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=300)
plt.show()