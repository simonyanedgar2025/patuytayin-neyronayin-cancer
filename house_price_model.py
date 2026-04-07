import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATA_PATH = "Housing.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Файл {DATA_PATH} не найден")

df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip().str.lower()
df = df.drop_duplicates().reset_index(drop=True)

print("Первые строки:")
print(df.head())
print("\nРазмер данных:", df.shape)

target_col = "price"

if target_col not in df.columns:
    raise ValueError("В файле нет столбца 'price'")

X_raw = df.drop(columns=[target_col]).copy()
y = df[target_col].copy()

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=SEED
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=SEED
)

binary_cols = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea"
]

def preprocess_features(X, fit_columns=None):
    X = X.copy()

    for col in binary_cols:
        if col in X.columns:
            X[col] = (
                X[col]
                .astype(str)
                .str.strip()
                .str.lower()
                .map({"yes": 1, "no": 0})
            )

    for col in X.select_dtypes(include="object").columns:
        X[col] = X[col].astype(str).str.strip().str.lower()

    for col in X.columns:
        if X[col].dtype == "object":
            if X[col].mode().empty:
                X[col] = X[col].fillna("unknown")
            else:
                X[col] = X[col].fillna(X[col].mode()[0])
        else:
            X[col] = X[col].fillna(X[col].median())

    X = pd.get_dummies(X, drop_first=True)

    if fit_columns is not None:
        X = X.reindex(columns=fit_columns, fill_value=0)

    return X

X_train_processed = preprocess_features(X_train)
feature_columns = X_train_processed.columns.tolist()

X_val_processed = preprocess_features(X_val, fit_columns=feature_columns)
X_test_processed = preprocess_features(X_test, fit_columns=feature_columns)
X_train_full_processed = preprocess_features(X_train_full, fit_columns=feature_columns)

joblib.dump(feature_columns, "feature_columns.pkl")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_processed)
X_val_scaled = scaler.transform(X_val_processed)

final_scaler = StandardScaler()
X_train_full_scaled = final_scaler.fit_transform(X_train_full_processed)
X_test_final_scaled = final_scaler.transform(X_test_processed)

joblib.dump(final_scaler, "scaler.pkl")

def build_model(units1, units2, learning_rate, input_dim):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(units1, activation="relu"),
        tf.keras.layers.Dense(units2, activation="relu"),
        tf.keras.layers.Dense(1)
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse"
    )
    return model

architectures = [
    {"units1": 32, "units2": 16, "lr": 0.001, "batch_size": 16},
    {"units1": 64, "units2": 32, "lr": 0.001, "batch_size": 16},
    {"units1": 64, "units2": 32, "lr": 0.0005, "batch_size": 32}
]

best_params = None
best_rmse = float("inf")

for params in architectures:
    print(f"\nПробуем архитектуру: {params}")

    model = build_model(
        units1=params["units1"],
        units2=params["units2"],
        learning_rate=params["lr"],
        input_dim=X_train_scaled.shape[1]
    )

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )

    model.fit(
        X_train_scaled,
        y_train,
        validation_data=(X_val_scaled, y_val),
        epochs=150,
        batch_size=params["batch_size"],
        callbacks=[early_stop],
        verbose=0
    )

    y_val_pred = model.predict(X_val_scaled, verbose=0).flatten()
    val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
    val_r2 = r2_score(y_val, y_val_pred)

    print("Validation RMSE:", val_rmse)
    print("Validation R2:", val_r2)

    if val_rmse < best_rmse:
        best_rmse = val_rmse
        best_params = params

print("\nЛучшая архитектура:", best_params)

final_model = build_model(
    units1=best_params["units1"],
    units2=best_params["units2"],
    learning_rate=best_params["lr"],
    input_dim=X_train_full_scaled.shape[1]
)

final_early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

history = final_model.fit(
    X_train_full_scaled,
    y_train_full,
    validation_split=0.2,
    epochs=150,
    batch_size=best_params["batch_size"],
    callbacks=[final_early_stop],
    verbose=0
)

y_test_pred = final_model.predict(X_test_final_scaled, verbose=0).flatten()

rmse_test = np.sqrt(mean_squared_error(y_test, y_test_pred))
r2_test = r2_score(y_test, y_test_pred)

print("\nРезультаты на test:")
print("RMSE =", rmse_test)
print("R2 =", r2_test)

plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Train / Validation Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("loss_plot.png", dpi=200)
plt.show()

plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_test_pred, alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
plt.xlabel("Реальные цены")
plt.ylabel("Предсказанные цены")
plt.title("Actual vs Predicted")
plt.grid(True)
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=200)
plt.show()

final_model.save("house_price_model.keras")

report = {
    "best_params": best_params,
    "test_rmse": float(rmse_test),
    "test_r2": float(r2_test)
}

with open("report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=4)

print("\nСохранено:")
print("- house_price_model.keras")
print("- scaler.pkl")
print("- feature_columns.pkl")
print("- report.json")
print("- loss_plot.png")
print("- actual_vs_predicted.png")

loaded_model = tf.keras.models.load_model("house_price_model.keras")
loaded_scaler = joblib.load("scaler.pkl")
loaded_columns = joblib.load("feature_columns.pkl")

new_house = pd.DataFrame([{
    "area": 7420,
    "bedrooms": 4,
    "bathrooms": 2,
    "stories": 3,
    "mainroad": "yes",
    "guestroom": "no",
    "basement": "no",
    "hotwaterheating": "no",
    "airconditioning": "yes",
    "parking": 2,
    "prefarea": "yes",
    "furnishingstatus": "furnished"
}])

new_house_processed = preprocess_features(new_house, fit_columns=loaded_columns)
new_house_scaled = loaded_scaler.transform(new_house_processed)

prediction = loaded_model.predict(new_house_scaled, verbose=0)
print("\nПример предсказания:", prediction[0][0])
