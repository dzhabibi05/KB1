import pandas as pd
import numpy as np

SRC = r"c:\Users\DELL\Documents\projekkb\purwokerto 2025-10-01 to 2025-11-09.csv"
OUT = r"c:\Users\DELL\Documents\projekkb\data_4targets.csv"

def classify_weather_condition(precip, preciptype, cloudcover):
    #Klasifikasi cuaca: 0=clear, 1=cloudy, 2=rain
    if pd.notna(preciptype) and precip > 0:
        return 2  # Rain
    elif cloudcover > 70:
        return 1  # Cloudy
    else:
        return 0  # Clear

def prepare_multi_target(df):
    print(f"[1] Raw data: {df.shape}")
    
    #Basic Cleaning
    df['datetime'] = pd.to_datetime(df['datetime'])
    df = df.sort_values('datetime').reset_index(drop=True)
    
    #hapus kolom metadata
    drop_cols = ['name', 'conditions', 'icon', 'stations', 'severerisk', 'feelslike', 'precipprob']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')
    
    #hapus duplikat
    df = df.drop_duplicates(subset=['datetime'], keep='first')
    
    #konversi kolom numerik ke tipe data numerik
    num_cols = ['temp','dew','humidity','precip','snow','snowdepth','windgust',
                'windspeed','winddir','sealevelpressure','cloudcover','visibility',
                'solarradiation','solarenergy','uvindex']
    
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    #mengisi nilai kosong menggunakan metode forward fill selama maksimal 3 jam
    for col in num_cols:
        if col in df.columns:
            df[col] = df[col].fillna(method='ffill', limit=3)
    
    print(f"[2] After basic cleaning: {df.shape}")
    
    #Remove Outliers
    for col in ['temp', 'humidity', 'windspeed', 'sealevelpressure']:
        if col in df.columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 3*IQR
            upper = Q3 + 3*IQR
            df[col] = df[col].clip(lower, upper)
    
    #Feature Engineering

    #transformasi waktu
    df['hour'] = df['datetime'].dt.hour
    df['day_of_week'] = df['datetime'].dt.dayofweek
    df['day_of_year'] = df['datetime'].dt.dayofyear
    df['month'] = df['datetime'].dt.month
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['doy_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 366)
    df['doy_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 366)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    
    #komponen arah angin
    df['winddir_rad'] = np.deg2rad(df['winddir'].fillna(0))
    df['wind_u'] = df['windspeed'] * np.cos(df['winddir_rad'])
    df['wind_v'] = df['windspeed'] * np.sin(df['winddir_rad'])
    
    df['preciptype'] = df['preciptype'].fillna('none')
    df['has_precip'] = (df['preciptype'] != 'none').astype(int)
    
    print(f"[3] After feature engineering: {df.shape}")
    
    #Lag Features
    lag_vars = ['temp', 'humidity', 'sealevelpressure', 'precip', 'windspeed', 'cloudcover']
    lags = [1, 3, 6, 12, 24]  # 1h, 3h, 6h, 12h, 24h ago
    
    for var in lag_vars:
        if var in df.columns:
            for lag in lags:
                df[f'{var}_lag{lag}'] = df[var].shift(lag)
    
    for var in ['temp', 'humidity', 'sealevelpressure', 'windspeed']:
        if var in df.columns:
            df[f'{var}_roll3'] = df[var].rolling(3, min_periods=1).mean()
            df[f'{var}_roll6'] = df[var].rolling(6, min_periods=1).mean()
            df[f'{var}_roll12'] = df[var].rolling(12, min_periods=1).mean()
    
    for var in ['temp', 'pressure', 'humidity']:
        if var in df.columns:
            df[f'{var}_diff1'] = df[var].diff(1)  # Change in last 1 hour
            df[f'{var}_diff3'] = df[var].diff(3)  # Change in last 3 hours
    
    print(f"[4] After lag features: {df.shape}")
    
    #Create Targets
    
    # TARGET 1: Suhu multi-horizon (4 output regression)
    df['y1_temp_t1'] = df['temp'].shift(-1)    # 1 hour ahead
    df['y1_temp_t3'] = df['temp'].shift(-3)    # 3 hours ahead
    df['y1_temp_t6'] = df['temp'].shift(-6)    # 6 hours ahead
    df['y1_temp_t24'] = df['temp'].shift(-24)  # 24 hours ahead
    
    # TARGET 2: Kondisi hujan binary (1 output classification)
    df['y2_rain_binary'] = (df['precip'].shift(-1) > 0).astype(int)
    
    # TARGET 3: Curah hujan (1 output regression)
    df['y3_precip_t1'] = df['precip'].shift(-1)
    
    # TARGET 4: Kondisi cuaca umum (1 output multi-class)
    # Klasifikasi berdasarkan data 1 jam ke depan
    future_precip = df['precip'].shift(-1)
    future_preciptype = df['preciptype'].shift(-1)
    future_cloudcover = df['cloudcover'].shift(-1)
    
    df['y4_weather_class'] = [
        classify_weather_condition(p, pt, cc) 
        for p, pt, cc in zip(future_precip, future_preciptype, future_cloudcover)
    ]
    
    print(f"[5] After creating targets: {df.shape}")
    
    initial = df.shape[0]
    df = df.dropna()
    dropped = initial - df.shape[0]
    
    print(f"[6] Dropped {dropped} rows with NaN")
    print(f"    Final shape: {df.shape}")
    
    return df

def main():
    df = pd.read_csv(SRC)
    df_prepared = prepare_multi_target(df)
    
    # Save hasil
    df_prepared.to_csv(OUT, index=False)
    print(f"\n✅ Data saved to: {OUT}")
    
if __name__ == "__main__":
    main()