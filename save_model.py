"""
Diyabet Teshis Projesi - Model Egitim ve Kaydetme Scripti
Makine Ogrenmesi Dersi - R.Tanju Sirmen

Bu script, Pima Indians Diabetes veri setini kullanarak bir
SVM (Destek Vektor Makinesi) modeli egitir ve diske kaydeder.
Egitilen model Streamlit web uygulamasi tarafindan yuklenir.

Calistirmak icin: python3 save_model.py
"""

# Gerekli kutuphaneler
import os
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings("ignore")

# Scikit-learn modulleri
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC

# -------------------------------------------------------
# BOLUM 1: VERI YUKLEME
# -------------------------------------------------------
# Script'in bulundugu dizini al - dosya yollarini gorecel degil
# mutlak olarak tanimlamak icin kullanilir
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Pima Indians Diabetes veri seti sutun isimleri (CSV'de baslik satiri yok)
# preg: hamilelik sayisi, plas: plazma glukozu, pres: kan basinci,
# skin: cilt kalnligi, insu: insulin, mass: BMI, pedi: diyabet pedigree,
# age: yas, class: hedef degisken (0=saglikli, 1=diyabetli)
col_names = ["preg", "plas", "pres", "skin", "insu", "mass", "pedi", "age", "class"]

# CSV dosyasini oku
df = pd.read_csv(
    os.path.join(SCRIPT_DIR, "diabetes.csv"),
    header=None,
    names=col_names
)

# Ozellik ve hedef degisken ayir
feature_cols = [c for c in df.columns if c != "class"]
X = df[feature_cols]
y = df["class"]

print(f"Veri seti yuklendi: {df.shape[0]} satir, {len(feature_cols)} ozellik")

# -------------------------------------------------------
# BOLUM 2: EKSIK DEGER ISLEME
# -------------------------------------------------------
# Pima veri setinin bilinen bir problemi: bazi olcumlerde 0 degerleri var.
# Fizyolojik olarak imkansiz degerlerin (ornegin kan basinci=0, BMI=0) 0
# olmasi veri kaydi anlamina gelir. Bu degerler NaN olarak isaretlenir
# ve medyan degeriyle doldurulur.
# Etkilenen sutunlar: plazma glukozu, kan basinci, cilt kalnligi,
# insulin ve BMI.

zero_cols = ["plas", "pres", "skin", "insu", "mass"]

print("Sifir deger analizi:")
for col in zero_cols:
    zero_count = (X[col] == 0).sum()
    print(f"  {col}: {zero_count} sifir deger -> NaN ile isaretlendi")
    X[col] = X[col].replace(0, np.nan)

# Medyan imputation: her sutunun medyani ile eksik degerleri doldur
# Medyan, ortalamadan farkli olarak aykiri degerlere karsi dayaniklidir
imputer = SimpleImputer(strategy="median")
X = pd.DataFrame(imputer.fit_transform(X), columns=feature_cols, index=X.index)
print(f"Medyan imputation tamamlandi.")

# -------------------------------------------------------
# BOLUM 3: EGITIM / TEST BOLME
# -------------------------------------------------------
# Veriyi egitim (%80) ve test (%20) olarak bol
# stratify=y: sinif oranlari her iki sette de korunur
# random_state=42: tekrarlanabilir sonuclar icin sabit tohum
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------------------------------------
# BOLUM 4: OLCEKLEME (StandardScaler)
# -------------------------------------------------------
# SVM algoritmaları ozelliklerin olceklerine karsi hassastir.
# StandardScaler her ozelligi: (x - ortalama) / standart_sapma
# formuluyle donusturur -> ortalama 0, standart sapma 1 olur.
# ONEMLI: fit() SADECE egitim verisiyle yapilmali!
# Test verisine sadece transform() uygulanir.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print("StandardScaler uygulandı (sadece egitim verisiyle fit edildi)")

# -------------------------------------------------------
# BOLUM 5: HIPERPARAMETRE OPTIMIZASYONU (GridSearchCV)
# -------------------------------------------------------
# SVM modelinin performansi C ve gamma parametrelerine baglidir.
# C: hata toleransi - buyuk C = az hata, kucuk C = daha genel model
# gamma: RBF kernel genisligi - buyuk gamma = dar kernel, kucuk = genis
# GridSearchCV: tum kombinasyonlari dener, en iyi parametreyi bulur
# cv=5: 5-katli capraz dogrulama ile degerlendirme yapilir

print("GridSearchCV ile hiperparametre optimizasyonu baslatiliyor...")

svm_params = {
    "C":     [0.1, 1, 10, 100],
    "gamma": ["scale", "auto", 0.01, 0.1],
}

svm_grid = GridSearchCV(
    estimator=SVC(kernel="rbf", probability=True, random_state=42),
    param_grid=svm_params,
    cv=5,
    scoring="roc_auc",  # Sinif dengesizliginde accuracy yerine ROC-AUC daha anlamlidir
    n_jobs=-1,          # Tum islemci cekirdeklerini kullan
    verbose=0
)
svm_grid.fit(X_train_scaled, y_train)

# En iyi parametrelere sahip modeli al
svm_model = svm_grid.best_estimator_

print(f"En iyi parametreler: {svm_grid.best_params_}")
print(f"En iyi CV ROC-AUC  : {svm_grid.best_score_:.3f}")

# Test setinde dogruluk kontrolu
from sklearn.metrics import accuracy_score
y_pred = svm_model.predict(X_test_scaled)
acc    = accuracy_score(y_test, y_pred)
print(f"Test dogrulugu     : %{acc*100:.1f}")

# -------------------------------------------------------
# BOLUM 6: MODEL VE YAN NESNELERI KAYDET
# -------------------------------------------------------
# joblib: Python nesnelerini diske kaydeder
# sklearn modelleri icin pickle'dan daha guvenilirdir
# Streamlit uygulamasi bu dosyalari yukleyerek tahmin yapar

model_path   = os.path.join(SCRIPT_DIR, "svm_model.pkl")
scaler_path  = os.path.join(SCRIPT_DIR, "scaler.pkl")
imputer_path = os.path.join(SCRIPT_DIR, "imputer.pkl")

joblib.dump(svm_model, model_path)
joblib.dump(scaler,    scaler_path)
joblib.dump(imputer,   imputer_path)

print(f"\nModel kaydedildi   : {model_path}")
print(f"Scaler kaydedildi  : {scaler_path}")
print(f"Imputer kaydedildi : {imputer_path}")
print("\nStreamlit uygulamasini baslatmak icin: streamlit run app.py")
