import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import joblib

# =========================
# 1. VERİYİ YÜKLE
# =========================
df = pd.read_csv("Flight_Delay.csv")

print("Orijinal veri:", df.shape)

# =========================
# 2. TARGET (HEDEF)
# =========================
# Kaç dakika geciktiğini tahmin edeceğiz
y = df["ArrDelay"]

# =========================
# 3. LEAKAGE KOLONLARI SİL
# =========================
drop_cols = [
    "ArrDelay",
    "ArrTime",
    "ActualElapsedTime",
    "AirTime",
    "TaxiIn",
    "TaxiOut",
    "CarrierDelay",
    "WeatherDelay",
    "NASDelay",
    "SecurityDelay",
    "LateAircraftDelay"
]

df = df.drop(columns=drop_cols, errors="ignore")

# =========================
# 4. DATE FEATURE ENGINEERING
# =========================
df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)

df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)

df = df.drop("Date", axis=1)

# =========================
# 5. TIME FEATURE ENGINEERING
# =========================
# HHMM → Hour
df["DepHour"] = df["DepTime"] // 100
df["ArrHourScheduled"] = df["CRSArrTime"] // 100

df = df.drop(["DepTime", "CRSArrTime"], axis=1)

# =========================
# 6. MISSING VALUES
# =========================
# Sayısal doldurma
df.fillna(df.median(numeric_only=True), inplace=True)

# Kategorik doldurma
df.fillna("Unknown", inplace=True)

# =========================
# 7. KATEGORİK ENCODING
# =========================
categorical_cols = [
    "UniqueCarrier",
    "Airline",
    "Origin",
    "Dest",
    "TailNum"
]

encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

# =========================
# 8. FEATURE SET
# =========================
X = df

# =========================
# 9. SAVE PROCESSED DATA
# =========================
X["Target_ArrDelay"] = y

X.to_csv("processed_flights.csv", index=False)

# Encoder kaydet
joblib.dump(encoders, "label_encoders.pkl")

print("Dataset hazırlandı:", X.shape)
print("Kaydedildi: processed_flights.csv")