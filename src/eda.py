import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Grafiklerin kaydedileceği klasörü oluştur
os.makedirs("outputs/plots", exist_ok=True)

# 1. Veri setini yükle
df = pd.read_csv("data/data.csv")

print("=== VERİ SETİ BOYUTU ===")
print(f"Satır sayısı: {df.shape[0]}, Sütun sayısı: {df.shape[1]}\n")

print("=== SÜTUNLAR VE VERİ TİPLERİ ===")
print(df.dtypes)
print("\n=== EKSİK DEĞERLER (MISSING VALUES) ===")
missing = df.isnull().sum()
print(missing[missing > 0])

# Hedef değişken (son sütun)
target_col = df.columns[-1]
print(f"\n=== HEDEF DEĞİŞKEN DAĞILIMI ({target_col}) ===")
print(df[target_col].value_counts())
print("\nOranlar (%):")
print((df[target_col].value_counts(normalize=True) * 100).round(2))

# 2. Aykırı Değer Analizi (Outlier Analysis - IQR Yöntemi)
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
print("\n=== AYKIRI DEĞER ANALİZİ (IQR) ===")
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = df[(df[col] < lower) | (df[col] > upper)]
    if len(outliers) > 0:
        print(f"{col}: {len(outliers)} aykırı değer (%{len(outliers)/len(df)*100:.2f})")

# 3. Grafikler (Rapor ve sunum için)
# Grafik 1: Hedef sınıf dağılımı
plt.figure(figsize=(6, 4))
sns.countplot(x=target_col, data=df, palette="Set2")
plt.title(f"Target Class Distribution ({target_col})")
plt.tight_layout()
plt.savefig("outputs/plots/target_distribution.png", dpi=150)
plt.close()

# Grafik 2: Sürekli sayısal sütunlar için Boxplot (Aykırı değer görselleştirme)
continuous_cols = [c for c in ["Age", "Flight Distance", "Departure Delay in Minutes", "Arrival Delay in Minutes"] if c in df.columns]
if continuous_cols:
    fig, axes = plt.subplots(1, len(continuous_cols), figsize=(16, 4))
    for ax, col in zip(axes, continuous_cols):
        sns.boxplot(y=df[col], ax=ax, color="skyblue")
        ax.set_title(col)
    plt.tight_layout()
    plt.savefig("outputs/plots/outliers_boxplot.png", dpi=150)
    plt.close()

print("\nEDA tamamlandı! Grafikler 'outputs/plots/' klasörüne kaydedildi.")