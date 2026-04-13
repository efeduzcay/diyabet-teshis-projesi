"""
Diyabet Teshis Projesi - Tokluk (OGTT) Veri Seti Uretici
Makine Ogrenmesi Dersi - R.Tanju Sirmen

ADA (American Diabetes Association) klinik esiklerine gore
gercekci bir sentetik OGTT veri seti olusturur ve modeli egitip
kaydeder. Sentetik veri, gercek hasta dagilimlarini taklit eder
ancak gercek tibbi veri degildir.

Klinik Esikler - OGTT 2. Saat Glukozu:
  Saglikli   : < 140 mg/dL
  Prediyabet : 140 - 199 mg/dL
  Diyabet    : >= 200 mg/dL

Calistirmak icin: python3 generate_ogtt.py
"""

import os
import numpy as np
import pandas as pd

# Tekrarlanabilirlik icin tohum degerini sabitle
np.random.seed(42)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Veri seti boyutu ve sinif dagilimi
# %35 diyabetli - Pima veri setiyle benzer oran
N           = 800
n_diabetic  = int(N * 0.35)
n_healthy   = N - n_diabetic

print("Sentetik OGTT Veri Seti Uretiliyor...")
print(f"Toplam: {N} kisi | Diyabetli: {n_diabetic} | Saglikli: {n_healthy}")


# -------------------------------------------------------
# YARDIMCI FONKSIYON: Kesilmis Normal Dagilim
# -------------------------------------------------------
def truncnorm(mean, std, low, high, size):
    """
    Belirtilen aralikta normal dagilan ornekler uretir.
    Normal dagilim sinirsiz uzanir; bu fonksiyon gercekci
    klinik araliklar icin ust/alt sinirlari zorlar.

    Parametreler:
        mean : Dagilim merkezi
        std  : Standart sapma
        low  : Alt sinir
        high : Ust sinir
        size : Uretilecek ornek sayisi
    """
    samples = np.random.normal(mean, std, size * 3)
    samples = samples[(samples >= low) & (samples <= high)][:size]
    # Yeterli ornek uretilemezse tekrar dene
    while len(samples) < size:
        extra   = np.random.normal(mean, std, size)
        extra   = extra[(extra >= low) & (extra <= high)]
        samples = np.concatenate([samples, extra])[:size]
    return samples[:size]


# -------------------------------------------------------
# BOLUM 1: DIYABETLI GRUP VERISINI URET
# -------------------------------------------------------
# Her ozellik icin klinik literature dayali dagilim parametreleri kullanildi.
# Diyabetli bireylerde ogrenilen tipik deger araliklari:
#   - Yuksek OGTT glukozu (>= 200 mg/dL): tani esigi
#   - Yuksek HbA1c (>= 6.5%): 3-aylik ortalama kan sekeri yuksek
#   - Daha yuksek BMI: obezite ile diyabet arasindaki iliski
#   - Daha ileri yas: diyabet prevalansi yasla artar

d = {}

# OGTT 2. saat glukozu - diyabetik aralik: 200+ mg/dL
d["ogtt_2h"] = truncnorm(mean=240, std=45, low=200, high=400, size=n_diabetic)

# HbA1c - diyabetik aralik: >= 6.5%
d["hba1c"] = truncnorm(mean=8.2, std=1.4, low=6.5, high=14.0, size=n_diabetic)

# BMI - diyabetiklerde daha yuksek (ortalama 33.5)
d["bmi"] = truncnorm(mean=33.5, std=6.0, low=18.0, high=55.0, size=n_diabetic)

# Yas - diyabetiklerde yas dagilimi daha ileri
d["age"] = truncnorm(mean=52, std=13, low=20, high=80, size=n_diabetic)

# Aclik insulini - diyabetiklerde insulin direnci nedeniyle degisken
d["fasting_insulin"] = truncnorm(mean=22, std=12, low=2, high=80, size=n_diabetic)

# Bel cevresi - kardiyo-metabolik risk gostergesi, diyabetiklerde yuksek
d["waist_cm"] = truncnorm(mean=102, std=14, low=70, high=150, size=n_diabetic)

# Aile oykusu - diyabetiklerde %65 olasilikla pozitif (genetik yatkinlik)
d["family_history"] = np.random.binomial(1, p=0.65, size=n_diabetic).astype(float)

# Fiziksel aktivite skoru (0=hic, 5=cok aktif) - diyabetiklerde dusuk aktivite
d["physical_activity"] = np.random.choice(
    [0, 1, 2, 3, 4, 5],
    p=[0.30, 0.30, 0.20, 0.12, 0.06, 0.02],
    size=n_diabetic
).astype(float)

# Hedef degisken: 1 = diyabetli
d["class"] = np.ones(n_diabetic, dtype=int)

df_diabetic = pd.DataFrame(d)


# -------------------------------------------------------
# BOLUM 2: SAGLIKLI GRUP VERISINI URET
# -------------------------------------------------------
# Saglikli gruba prediyabet araligindaki bireyler de dahil edildi.
# Bu, gercek populasyondaki dagilimi daha iyi yansitir.
# Prediyabet: OGTT 140-199 mg/dL, HbA1c 5.7-6.4%

h = {}

# Saglikli grubu ikiye ayir: normal (%78) ve prediyabetik (%22)
n_pre  = int(n_healthy * 0.22)
n_norm = n_healthy - n_pre

# OGTT glukozu: normal ve prediyabetik araliklar ayri uretilip birlestiriliyor
ogtt_normal = truncnorm(mean=105, std=22, low=60,  high=139, size=n_norm)
ogtt_pre    = truncnorm(mean=162, std=16, low=140, high=199, size=n_pre)
h["ogtt_2h"] = np.concatenate([ogtt_normal, ogtt_pre])

# HbA1c: normal ve prediyabetik araliklar
hba1c_norm = truncnorm(mean=5.1, std=0.4, low=4.0, high=5.69, size=n_norm)
hba1c_pre  = truncnorm(mean=6.0, std=0.2, low=5.7, high=6.49, size=n_pre)
h["hba1c"]  = np.concatenate([hba1c_norm, hba1c_pre])

# BMI - saglikli bireylerde normal aralik
h["bmi"] = truncnorm(mean=26.5, std=5.0, low=17.0, high=45.0, size=n_healthy)

# Yas - saglikli bireylerde daha genc agirlikli
h["age"] = truncnorm(mean=38, std=14, low=18, high=80, size=n_healthy)

# Aclik insulini - saglikli bireylerde daha dusuk
h["fasting_insulin"] = truncnorm(mean=10, std=5, low=2, high=40, size=n_healthy)

# Bel cevresi - saglikli bireylerde daha dar
h["waist_cm"] = truncnorm(mean=84, std=12, low=60, high=125, size=n_healthy)

# Aile oykusu - saglikli bireylerde %25 olasilik
h["family_history"] = np.random.binomial(1, p=0.25, size=n_healthy).astype(float)

# Fiziksel aktivite - saglikli bireylerde daha aktif dagilim
h["physical_activity"] = np.random.choice(
    [0, 1, 2, 3, 4, 5],
    p=[0.08, 0.15, 0.22, 0.28, 0.18, 0.09],
    size=n_healthy
).astype(float)

# Hedef degisken: 0 = saglikli
h["class"] = np.zeros(n_healthy, dtype=int)

df_healthy = pd.DataFrame(h)


# -------------------------------------------------------
# BOLUM 3: VERIYI BIRLESTIR VE KARISTIR
# -------------------------------------------------------
# Diyabetli ve saglikli gruplari birlestir
df = pd.concat([df_diabetic, df_healthy], ignore_index=True)

# Veriyi karistir - grup siralamasini boz
# random_state ile tekrarlanabilirlik saglanir
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Kucuk bir gürültu ekle: asiri mükemmel (yapay) veri gorunumunu onle
# Gercek olcumler her zaman kucuk hata payi icerir
for col in ["ogtt_2h", "hba1c", "bmi", "fasting_insulin", "waist_cm"]:
    noise     = np.random.normal(0, df[col].std() * 0.02, size=len(df))
    df[col]   = (df[col] + noise).round(1)

# Sutun siralamasi
col_order = ["ogtt_2h", "hba1c", "bmi", "age",
             "fasting_insulin", "waist_cm", "family_history",
             "physical_activity", "class"]
df = df[col_order]


# -------------------------------------------------------
# BOLUM 4: KALITE KONTROL
# -------------------------------------------------------
print("\nVeri Seti Ozeti:")
print(f"  Toplam satir   : {len(df)}")
print(f"  Diyabetli      : {df['class'].sum()} ({df['class'].mean()*100:.1f}%)")
print(f"  Saglikli       : {(df['class']==0).sum()} ({(1-df['class'].mean())*100:.1f}%)")
print(f"\n  OGTT 2h Glukozu (mg/dL):")
print(f"    Diyabetli -> ort: {df[df['class']==1]['ogtt_2h'].mean():.1f}, "
      f"min: {df[df['class']==1]['ogtt_2h'].min():.1f}, "
      f"max: {df[df['class']==1]['ogtt_2h'].max():.1f}")
print(f"    Saglikli  -> ort: {df[df['class']==0]['ogtt_2h'].mean():.1f}, "
      f"min: {df[df['class']==0]['ogtt_2h'].min():.1f}, "
      f"max: {df[df['class']==0]['ogtt_2h'].max():.1f}")


# -------------------------------------------------------
# BOLUM 5: VERI SETI KAYDET
# -------------------------------------------------------
out_path = os.path.join(SCRIPT_DIR, "tokluk_diyabet.csv")
df.to_csv(out_path, index=False)
print(f"\ntokluk_diyabet.csv kaydedildi: {out_path}")


# -------------------------------------------------------
# BOLUM 6: OGTT MODELI EGIT VE KAYDET
# -------------------------------------------------------
# Streamlit uygulamasinin tokluk sekmesinde kullanilacak model.
# Ayni hyperparametre arama stratejisi aclik modeliyle aynidir.

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
import joblib

print("\nOGTT modeli egitiliyor...")

# Ozellik ve hedef ayir
feature_cols = [c for c in df.columns if c != "class"]
X_ogtt = df[feature_cols].copy()
y_ogtt = df["class"]

# Medyan imputation (sentetik veride eksik deger yok, ancak pipeline tutarli olmali)
ogtt_imputer   = SimpleImputer(strategy="median")
X_ogtt_imp     = ogtt_imputer.fit_transform(X_ogtt)

# Egitim / test bölme
X_tr, X_te, y_tr, y_te = train_test_split(
    X_ogtt_imp, y_ogtt, test_size=0.2, random_state=42, stratify=y_ogtt
)

# Olcekleme
ogtt_scaler = StandardScaler()
X_tr_sc     = ogtt_scaler.fit_transform(X_tr)
X_te_sc     = ogtt_scaler.transform(X_te)

# GridSearchCV ile en iyi SVM parametrelerini bul
svm_params = {"C": [0.1, 1, 10, 100], "gamma": ["scale", "auto", 0.01, 0.1]}
grid = GridSearchCV(
    estimator=SVC(kernel="rbf", probability=True, random_state=42),
    param_grid=svm_params,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1,
    verbose=0
)
grid.fit(X_tr_sc, y_tr)
ogtt_model = grid.best_estimator_

# Model performansi degerlendirme
from sklearn.metrics import accuracy_score, roc_auc_score
y_pred = ogtt_model.predict(X_te_sc)
y_prob = ogtt_model.predict_proba(X_te_sc)[:, 1]
print(f"  En iyi parametreler : {grid.best_params_}")
print(f"  Test Accuracy       : %{accuracy_score(y_te, y_pred)*100:.1f}")
print(f"  Test ROC-AUC        : {roc_auc_score(y_te, y_prob):.3f}")

# Modeli, scaler'i ve imputer'i kaydet
joblib.dump(ogtt_model,   os.path.join(SCRIPT_DIR, "ogtt_model.pkl"))
joblib.dump(ogtt_scaler,  os.path.join(SCRIPT_DIR, "ogtt_scaler.pkl"))
joblib.dump(ogtt_imputer, os.path.join(SCRIPT_DIR, "ogtt_imputer.pkl"))

print("\nogtt_model.pkl   kaydedildi")
print("ogtt_scaler.pkl  kaydedildi")
print("ogtt_imputer.pkl kaydedildi")
print("\nStreamlit uygulamasini baslatmak icin: streamlit run app.py")
