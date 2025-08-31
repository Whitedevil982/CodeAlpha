import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose

# Load dataset and clean columns
data = pd.read_csv("C:/Users/mridu/OneDrive/Desktop/practice/CodeAlpha/Unemployment_in_India.csv")
data.columns = data.columns.str.strip()

# Convert to datetime with dayfirst=True
data['Date'] = pd.to_datetime(data['Date'], errors='coerce', dayfirst=True)
data.dropna(subset=['Date'], inplace=True)

# Remove duplicates and fill missing values
data.drop_duplicates(inplace=True)
data.ffill(inplace=True)

# Handle duplicate dates by grouping and averaging unemployment rate
rate_col = 'Estimated Unemployment Rate (%)'
if data['Date'].duplicated().any():
    data = data.groupby('Date').agg({rate_col: 'mean'}).reset_index()

# Visualization: Unemployment over time
plt.plot(data['Date'], data[rate_col])
plt.title('Unemployment Rate Over Time')
plt.xlabel('Date')
plt.ylabel('Unemployment Rate (%)')
plt.show()

# Seasonality plot by Month
data['Month'] = data['Date'].dt.month
sns.boxplot(x='Month', y=rate_col, data=data)
plt.title('Monthly Seasonality of Unemployment Rate')
plt.show()

# Time series decomposition using monthly resampling
ts_data = data.set_index('Date')[rate_col].resample('MS').mean()

if len(ts_data) >= 24:
    decomposition = seasonal_decompose(ts_data, model='additive', period=12)
    decomposition.plot()
    plt.show()
else:
    print("Not enough data points for seasonal decomposition (need at least 24).")

# Covid impact analysis
covid_start = pd.to_datetime('2020-03-01')
pre_covid = ts_data[ts_data.index < covid_start]
post_covid = ts_data[ts_data.index >= covid_start]

print(f"Pre-Covid Mean Unemployment: {pre_covid.mean():.2f}%")
print(f"Post-Covid Mean Unemployment: {post_covid.mean():.2f}%")

plt.plot(ts_data.index, ts_data.values)
plt.axvline(covid_start, color='red', linestyle='--', label='Covid-19 Start')
plt.legend()
plt.title('Unemployment Rate Before and After Covid-19')
plt.show()

# Policy Insights - top affected regions after Covid (if Region column available)
if 'Region' in data.columns:
    post_covid_data = data[data['Date'] >= covid_start]
    print(post_covid_data.groupby('Region')[rate_col].mean().sort_values(ascending=False))

# Export cleaned data
data.to_csv("Cleaned_Unemployment_in_India.csv", index=False)
