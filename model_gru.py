import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout

# ============================================================
# 1. LOAD DATASET
# ============================================================
df = pd.read_csv("data_4targets.csv")
print("Dataset shape:", df.shape)

# Hapus kolom string yang tidak bisa dinormalisasi
if "datetime" in df.columns:
    df = df.drop(columns=["datetime"])

# Encode preciptype (string -> numeric)
if "preciptype" in df.columns:
    df["preciptype"] = df["preciptype"].astype(str)
    mapping = {v: i for i, v in enumerate(df["preciptype"].unique())}
    print("Mapping preciptype:", mapping)
    df["preciptype"] = df["preciptype"].map(mapping)

print("Dataset setelah preprocessing string:", df.shape)
print(df.head())

# ============================================================
# 2. PILIH FITUR DAN TARGET
# ============================================================

target_cols = ['y1_temp_t1', 'y1_temp_t3', 'y1_temp_t6', 'y1_temp_t24']
feature_cols = [c for c in df.columns if c not in target_cols]

X = df[feature_cols].values
y = df[target_cols].values

print("Jumlah fitur:", X.shape[1])
print("Jumlah target:", y.shape[1])

# ============================================================
# 3. NORMALISASI DATA
# ============================================================
scaler_x = MinMaxScaler()
scaler_y = MinMaxScaler()

X_scaled = scaler_x.fit_transform(X)
y_scaled = scaler_y.fit_transform(y)

# ============================================================
# 4. BENTUK SEQUENCE
# ============================================================
SEQ_LEN = 24

X_seq = []
y_seq = []

for i in range(len(X_scaled) - SEQ_LEN):
    X_seq.append(X_scaled[i : i + SEQ_LEN])
    y_seq.append(y_scaled[i + SEQ_LEN])

X_seq = np.array(X_seq)
y_seq = np.array(y_seq)

print("X_seq shape:", X_seq.shape)
print("y_seq shape:", y_seq.shape)

# ============================================================
# 5. TRAIN-TEST SPLIT
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X_seq, y_seq, test_size=0.2, shuffle=False
)

# ============================================================
# 6. MODEL GRU
# ============================================================
model = Sequential([
    GRU(64, return_sequences=True, input_shape=(SEQ_LEN, X_seq.shape[2])),
    Dropout(0.2),

    GRU(32),
    Dropout(0.2),

    Dense(16, activation='relu'),
    Dense(4)
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])
model.summary()

# ============================================================
# 7. TRAINING
# ============================================================
history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=30,
    batch_size=32,
    verbose=1
)

# ============================================================
# 8. EVALUASI
# ============================================================
loss, mae = model.evaluate(X_test, y_test)
print("Loss:", loss)
print("MAE :", mae)

# ============================================================
# 9. PREDIKSI
# ============================================================
y_pred_scaled = model.predict(X_test)
y_pred = scaler_y.inverse_transform(y_pred_scaled)
y_true = scaler_y.inverse_transform(y_test)

print("Prediksi suhu +1 jam :", y_pred[0][0])
print("Asli suhu +1 jam     :", y_true[0][0])

# ============================================================
# 10. GRAFIK PREDIKSI
# ============================================================
import matplotlib.pyplot as plt

plt.figure(figsize=(10,5))
plt.plot(y_true[:100,0], label="Actual")
plt.plot(y_pred[:100,0], label="Predicted")
plt.title("Prediksi Suhu T+1 Jam")
plt.legend()
plt.show()
