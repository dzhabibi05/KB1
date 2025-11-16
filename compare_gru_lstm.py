import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, LSTM, Dense, Dropout

# ======================================================================
# 1. LOAD DATASET
# ======================================================================
df = pd.read_csv("data_4targets.csv")

# Hapus kolom string
if "datetime" in df.columns:
    df = df.drop(columns=["datetime"])

# Encode preciptype
if "preciptype" in df.columns:
    df["preciptype"] = df["preciptype"].astype(str)
    mapping = {v: i for i, v in enumerate(df["preciptype"].unique())}
    print("Mapping preciptype:", mapping)
    df["preciptype"] = df["preciptype"].map(mapping)

# Target: 4 suhu ke depan
target_cols = ['y1_temp_t1','y1_temp_t3','y1_temp_t6','y1_temp_t24']
feature_cols = [c for c in df.columns if c not in target_cols]

X = df[feature_cols].values
y = df[target_cols].values

# ======================================================================
# 2. NORMALISASI
# ======================================================================
sx = MinMaxScaler()
sy = MinMaxScaler()

X_scaled = sx.fit_transform(X)
y_scaled = sy.fit_transform(y)

# ======================================================================
# 3. BENTUK DATA SEKUENSI UNTUK RNN
# ======================================================================
SEQ = 24  # 24 jam

X_seq = []
y_seq = []

for i in range(len(X_scaled) - SEQ):
    X_seq.append(X_scaled[i:i+SEQ])
    y_seq.append(y_scaled[i+SEQ])

X_seq = np.array(X_seq)
y_seq = np.array(y_seq)

# Train-test split tanpa shuffle
X_train, X_test, y_train, y_test = train_test_split(
    X_seq, y_seq, test_size=0.2, shuffle=False
)

# ======================================================================
# 4. FUNGSI MEMBANGUN MODEL
# ======================================================================
def build_gru(input_shape):
    model = Sequential([
        GRU(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        GRU(32),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(4)
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

def build_lstm(input_shape):
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(4)
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

# ======================================================================
# 5. TRAINING GRU
# ======================================================================
print("\n=== TRAINING GRU ===")
model_gru = build_gru((SEQ, X_seq.shape[2]))
history_gru = model_gru.fit(
    X_train, y_train, validation_split=0.2,
    epochs=20, batch_size=32, verbose=1
)
loss_gru, mae_gru = model_gru.evaluate(X_test, y_test)

# ======================================================================
# 6. TRAINING LSTM
# ======================================================================
print("\n=== TRAINING LSTM ===")
model_lstm = build_lstm((SEQ, X_seq.shape[2]))
history_lstm = model_lstm.fit(
    X_train, y_train, validation_split=0.2,
    epochs=20, batch_size=32, verbose=1
)
loss_lstm, mae_lstm = model_lstm.evaluate(X_test, y_test)

# ======================================================================
# 7. HASIL PEMBANDINGAN
# ======================================================================
print("\n====================================================")
print("PERBANDINGAN GRU VS LSTM PADA DATA ANDA")
print("----------------------------------------------------")
print(f"GRU  -> LOSS: {loss_gru:.4f},  MAE: {mae_gru:.4f}")
print(f"LSTM -> LOSS: {loss_lstm:.4f},  MAE: {mae_lstm:.4f}")

if mae_gru < mae_lstm:
    print("\n>>> KESIMPULAN: GRU lebih akurat untuk dataset ini.")
else:
    print("\n>>> KESIMPULAN: LSTM lebih akurat untuk dataset ini.")
print("====================================================\n")

# ======================================================================
# 8. GRAFIK PERBANDINGAN LOSS
# ======================================================================
import matplotlib.pyplot as plt

plt.figure(figsize=(10,5))
plt.plot(history_gru.history['val_mae'], label='GRU Val MAE')
plt.plot(history_lstm.history['val_mae'], label='LSTM Val MAE')
plt.title("Perbandingan GRU vs LSTM (Validation MAE)")
plt.legend()
plt.show()
