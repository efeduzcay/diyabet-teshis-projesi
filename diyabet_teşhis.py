"""
Diyabet Teshis Projesi - Ana Analiz Scripti
Makine Ogrenmesi Dersi - R.Tanju Sirmen

Bu script su adimlari takip eder:
  1. Pima Indians Diabetes veri setini yukle
  2. Kesifsel veri analizi (EDA) yap ve gorselleştir
  3. Eksik degerleri isle (sifir deger => NaN => medyan)
  4. Egitim / test bolumleme ve olcekleme
  5. Uc farkli modeli egit:
       - Logistic Regression
       - SVM (RBF Kernel, GridSearchCV ile optimize edilmis)
       - Decision Tree (GridSearchCV ile optimize edilmis)
  6. Model performansini degerlendirme
  7. Cikti gorsellerini kaydet

Calistirmak icin: python3 diyabet_teshhis.py
"""

# -------------------------------------------------------
# KUTUPHANELER
# -------------------------------------------------------
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# Scikit-learn modelleme modulleri
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve,
    confusion_matrix, ConfusionMatrixDisplay
)

# Gorsel stil ayari
plt.style.use("seaborn-v0_8-darkgrid")

# Model renk paleti - grafiklerde tutarli renk kodlamasi icin
COLORS = {"log_reg": "#4C72B0", "svm": "#DD8452", "dt": "#55A868"}

print("=" * 60)
print("  Diyabet Teshis Projesi")
print("=" * 60)


# -------------------------------------------------------
# BOLUM 1: VERI YUKLEME
# -------------------------------------------------------
print("\nVeri seti yukleniyor...")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Sutun isimleri: CSV dosyasinda baslik satiri bulunmuyor
col_names = ["preg", "plas", "pres", "skin", "insu", "mass", "pedi", "age", "class"]
df = pd.read_csv(
    os.path.join(SCRIPT_DIR, "diabetes.csv"),
    header=None,
    names=col_names
)

# Genel istatistikler
print(f"  Satir sayisi : {df.shape[0]}")
print(f"  Sutun sayisi : {df.shape[1]}")
print(f"  Diyabetli    : {df['class'].sum()} ({df['class'].mean()*100:.1f}%)")
print(f"  Saglikli     : {(df['class'] == 0).sum()} ({(1 - df['class'].mean())*100:.1f}%)")


# -------------------------------------------------------
# BOLUM 2: KESIFSEL ANALIZ (EDA)
# -------------------------------------------------------
print("\nKesifsel analiz yapiliyor...")

feature_cols = [c for c in df.columns if c != "class"]
X_raw = df[feature_cols]
y     = df["class"]

# --- Grafik 1: Ozellik dagilimları ---
# Her ozellik icin saglikli ve diyabetli gruplarin histogramlari
# Bu grafik, hangi ozelliklerin siniflar arasinda en belirgin fark
# gosterdigi hakkinda ilk fikir verir.
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
fig.suptitle("Ozellik Dagilimi (Mavi=Saglikli, Turuncu=Diyabetli)",
             fontsize=15, fontweight="bold", y=1.01)

for idx, col in enumerate(feature_cols):
    ax = axes[idx // 3][idx % 3]
    # Saglikli grup histogrami
    df[df["class"] == 0][col].hist(
        ax=ax, alpha=0.6, color="#4C72B0",
        bins=20, label="Saglikli", edgecolor="white"
    )
    # Diyabetli grup histogrami
    df[df["class"] == 1][col].hist(
        ax=ax, alpha=0.6, color="#DD8452",
        bins=20, label="Diyabetli", edgecolor="white"
    )
    ax.set_title(col, fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xlabel("")

# Kalan bos subplot varsa gizle
if len(feature_cols) < 9:
    for j in range(len(feature_cols), 9):
        axes[j // 3][j % 3].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "1_ozellik_dagilimi.png"),
            dpi=130, bbox_inches="tight")
plt.close()
print("  1_ozellik_dagilimi.png kaydedildi")

# --- Grafik 2: Korelasyon matrisi ---
# Ozellikler arasindaki dogrusal iliskiyi gosterir.
# Korelasyonu yuksek ozellikler benzer bilgi tasiyor olabilir (multicollinearity).
# Koyu kirmizi: guclu pozitif iliski, koyu mavi: guclu negatif iliski
fig, ax = plt.subplots(figsize=(10, 8))
corr = df.corr()

# Sadece alt ucgenin gosterilmesi icin maske olustur
mask = np.triu(np.ones_like(corr, dtype=bool))

sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            mask=mask, ax=ax, linewidths=0.5,
            cbar_kws={"shrink": 0.8})
ax.set_title("Korelasyon Matrisi", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "2_korelasyon_matrisi.png"),
            dpi=130, bbox_inches="tight")
plt.close()
print("  2_korelasyon_matrisi.png kaydedildi")


# -------------------------------------------------------
# BOLUM 3: VERI ON ISLEME
# -------------------------------------------------------
print("\nVeri on isleme...")

X = X_raw.copy()

# Sifir deger analizi ve duzeltme
# Pima veri setinde bazi sutunlarda fizyolojik olarak imkansiz 0 degerleri var.
# Bu degerler eksik veri anlamina gelir ve NaN olarak isaretlen.
zero_cols = ["plas", "pres", "skin", "insu", "mass"]
print("\n  Sifir (eksik) deger analizi:")
for col in zero_cols:
    zero_count = (X[col] == 0).sum()
    pct        = zero_count / len(X) * 100
    print(f"    {col:>6}: {zero_count:>3} sifir deger ({pct:.1f}%)")
    X[col] = X[col].replace(0, np.nan)

print(f"\n  Toplam eksik hucre: {X.isnull().sum().sum()}")

# Medyan imputation
# Medyan, aykiri degerlere karsi dayanikli oldugundan tercih edilir
imputer = SimpleImputer(strategy="median")
X = pd.DataFrame(imputer.fit_transform(X), columns=feature_cols, index=X.index)
print("  Sifir degerler NaN -> Medyan ile dolduruldu")

# Egitim ve test seti olusturma
# stratify: her iki sette ayni sinif oranlari korunur
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"  Egitim seti : {X_train.shape[0]} ornek")
print(f"  Test seti   : {X_test.shape[0]} ornek")

# StandardScaler ile olcekleme
# SVM, ozelliklerin olceklerine duyarlidir; olcekleme modelin basarisini arttirir
scaler         = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)


# -------------------------------------------------------
# BOLUM 4: MODEL EGITIMI
# -------------------------------------------------------
print("\nModeller egitiliyor...")

# --- 4a. Logistic Regression ---
# Kisaca: iki sinif arasinda en iyi ayirici duzlemi bulan dogrusal model.
# Probabilistik cikti (sigmoid fonksiyonu) verir.
# max_iter=1000: optimizasyonun yakinsamasi icin yeterli iterasyon
print("  -> Logistic Regression...")
log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train_scaled, y_train)

# --- 4b. SVM + GridSearchCV ---
# SVM: iki sinifi ayiran maksimum marjinli hiperduzlemi bulur.
# RBF kernel: dogrusal olmayan sinir yuzeylerini modellemek icin kullanilir.
# C ve gamma: bias-variance dengesini ve kernel genisligini kontrol eder.
print("  -> SVM (RBF Kernel) + GridSearchCV...")
svm_params = {
    "C":     [0.1, 1, 10, 100],
    "gamma": ["scale", "auto", 0.01, 0.1],
}
svm_grid = GridSearchCV(
    estimator=SVC(kernel="rbf", probability=True, random_state=42),
    param_grid=svm_params,
    cv=5,           # 5-katli capraz dogrulama
    scoring="roc_auc",
    n_jobs=-1,
    verbose=0
)
svm_grid.fit(X_train_scaled, y_train)
svm = svm_grid.best_estimator_
print(f"     En iyi parametreler: {svm_grid.best_params_}")
print(f"     En iyi CV ROC-AUC : {svm_grid.best_score_:.3f}")

# --- 4c. Decision Tree + GridSearchCV ---
# Karar agaci: veriyi tekrarli bolumlemeler yaparak siniflandirir.
# Her dal, bir ozellikteki esik degere gore boller.
# max_depth: agacin derinligi - fazla derin -> overfitting
# criterion: bolme kalitesi olcutu (gini veya entropy/bilgi kazanimi)
print("  -> Decision Tree + GridSearchCV...")
dt_params = {
    "max_depth":        [3, 5, 7, 10],
    "min_samples_split": [5, 10, 20],
    "criterion":        ["gini", "entropy"],
}
dt_grid = GridSearchCV(
    estimator=DecisionTreeClassifier(random_state=42),
    param_grid=dt_params,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1,
    verbose=0
)
dt_grid.fit(X_train_scaled, y_train)
dt = dt_grid.best_estimator_
print(f"     En iyi parametreler: {dt_grid.best_params_}")
print(f"     En iyi CV ROC-AUC : {dt_grid.best_score_:.3f}")

print("  Tum modeller hazir!")


# -------------------------------------------------------
# BOLUM 5: MODEL DEGERLENDIRME
# -------------------------------------------------------
print("\nModel degerlendirme...")

# Modeller icin metrik hesaplamalari yapan sozluk yapisi
models = {
    "Logistic Regression": (log_reg, COLORS["log_reg"]),
    "SVM (RBF)":           (svm,     COLORS["svm"]),
    "Decision Tree":       (dt,      COLORS["dt"]),
}

# Her model icin performans metriklerini hesapla
# Accuracy  : dogru tahmin orani
# Precision : pozitif tahminlerin ne kadari gercekten pozitif?
# Recall    : gercek pozitiflerin ne kadari yakalanabildi?
# F1 Score  : Precision ve Recall'in harmonik ortalaması
# ROC-AUC   : Sinif dengesizliginde daha guvenilir genel performans olcutu
results = {}
for name, (model, color) in models.items():
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    results[name] = {
        "Accuracy":  accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall":    recall_score(y_test, y_pred),
        "F1 Score":  f1_score(y_test, y_pred),
        "ROC-AUC":   roc_auc_score(y_test, y_prob),
        "color":     color,
        "y_pred":    y_pred,
        "y_prob":    y_prob,
    }

# Sonuclari tablo olarak yazdir
results_df = pd.DataFrame({
    name: {k: v for k, v in metrics.items()
           if k not in ("color", "y_pred", "y_prob")}
    for name, metrics in results.items()
}).T

print("\n" + "-" * 65)
print(f"{'Model':<22} {'Accuracy':>9} {'Precision':>10} "
      f"{'Recall':>8} {'F1':>8} {'ROC-AUC':>9}")
print("-" * 65)
for name, row in results_df.iterrows():
    print(f"{name:<22} {row['Accuracy']:>9.3f} {row['Precision']:>10.3f} "
          f"{row['Recall']:>8.3f} {row['F1 Score']:>8.3f} {row['ROC-AUC']:>9.3f}")
print("-" * 65)

# En iyi model: ROC-AUC'ya gore
best_model = results_df["ROC-AUC"].idxmax()
print(f"\nEn iyi model (ROC-AUC): {best_model} "
      f"({results_df.loc[best_model, 'ROC-AUC']:.3f})")


# -------------------------------------------------------
# BOLUM 6: GORSELLESTIRMELER
# -------------------------------------------------------

# --- Grafik 3: Model Performans Karsilastirmasi ---
# Uc modelin bes metrigi yan yana karsilastirilir
# Farkli metrikler farkli ozellikleri vurgular
metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
fig, ax = plt.subplots(figsize=(12, 6))

x     = np.arange(len(metrics_to_plot))
width = 0.25

for i, (name, metrics) in enumerate(results.items()):
    vals = [metrics[m] for m in metrics_to_plot]
    bars = ax.bar(x + i * width, vals, width,
                  label=name, color=metrics["color"],
                  alpha=0.85, edgecolor="white", linewidth=0.7)
    # Her cubuk uzerine deger yaz
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{bar.get_height():.2f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")

ax.set_xticks(x + width)
ax.set_xticklabels(metrics_to_plot, fontsize=11)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Skor", fontsize=12)
ax.set_title("Model Performans Karsilastirmasi", fontsize=14, fontweight="bold")
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "3_model_karsilastirma.png"),
            dpi=130, bbox_inches="tight")
plt.close()
print("  3_model_karsilastirma.png kaydedildi")


# --- Grafik 4: Confusion Matrix ---
# Hangi sinifin yanlis tahmin edildigini gosterir.
# TP, TN, FP, FN degerlerini gorsellestirmek icin kullanilir.
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Confusion Matrix - Tum Modeller",
             fontsize=14, fontweight="bold")

labels = ["Saglikli", "Diyabetli"]
for ax, (name, metrics) in zip(axes, results.items()):
    cm   = confusion_matrix(y_test, metrics["y_pred"])
    disp = ConfusionMatrixDisplay(cm, display_labels=labels)
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name, fontsize=12, fontweight="bold", pad=10)
    ax.tick_params(axis="x", labelrotation=15)

plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "4_confusion_matrix.png"),
            dpi=130, bbox_inches="tight")
plt.close()
print("  4_confusion_matrix.png kaydedildi")


# --- Grafik 5: ROC Egrisi ---
# ROC: Farkli esik degerlerinde TPR ve FPR dengesini gosterir.
# AUC (Alan Altindaki Alan) = 1.0 mukemmel, 0.5 rastgele model
# ROC-AUC, sinif dengesizligi olan durumlarda tercih edilen metriktir.
fig, ax = plt.subplots(figsize=(8, 7))

# Referans: rastgele model (AUC = 0.5)
ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Sans Cizgisi (AUC=0.50)")

for name, metrics in results.items():
    fpr, tpr, _ = roc_curve(y_test, metrics["y_prob"])
    auc         = metrics["ROC-AUC"]
    ax.plot(fpr, tpr, lw=2.5, color=metrics["color"],
            label=f"{name} (AUC = {auc:.3f})")

ax.fill_between([0, 1], [0, 1], alpha=0.05, color="gray")
ax.set_xlabel("False Positive Rate (FPR)", fontsize=12)
ax.set_ylabel("True Positive Rate (TPR)", fontsize=12)
ax.set_title("ROC Egrisi Karsilastirmasi", fontsize=14, fontweight="bold")
ax.legend(fontsize=11, loc="lower right")
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "5_roc_curve.png"),
            dpi=130, bbox_inches="tight")
plt.close()
print("  5_roc_curve.png kaydedildi")


# --- Grafik 6: Karar Agaci Yapisi ---
# Karar agacinin dal yapisi gorsellestiriliyor.
# Her dugum: bolme kosulu, gini degeri ve ornek sayisini gosterir.
# Renkler: mavi=saglikli agirlikli, turuncu=diyabetli agirlikli
fig, ax = plt.subplots(figsize=(22, 10))
plot_tree(dt, feature_names=feature_cols, class_names=["Saglikli", "Diyabetli"],
          filled=True, rounded=True, fontsize=9, ax=ax,
          impurity=True, proportion=False)
ax.set_title(f"Decision Tree Yapisi (max_depth={dt.max_depth})",
             fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "6_decision_tree.png"),
            dpi=100, bbox_inches="tight")
plt.close()
print("  6_decision_tree.png kaydedildi")


# --- Grafik 7: Ozellik Onem Analizi ---
# Hangi ozelliklerin modele en fazla katki saglaydigini gosterir.
# Logistic Regression katsayilari mutlak degerlere cevrilerek kullanilir.
# Decision Tree Gini importance: her bolumun hata azalmasindaki katki
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle("Ozellik Onem Analizi", fontsize=14, fontweight="bold")

# Logistic Regression katsayilari (mutlak deger)
lr_coefs = pd.Series(
    np.abs(log_reg.coef_[0]), index=feature_cols
).sort_values()
axes[0].barh(lr_coefs.index, lr_coefs.values,
             color=COLORS["log_reg"], alpha=0.85, edgecolor="white")
axes[0].set_title("Logistic Regression\n(|Katsayi| buyuklugu)",
                  fontsize=12, fontweight="bold")
axes[0].set_xlabel("|Katsayi|")

# Decision Tree Gini importance skoru
dt_importance = pd.Series(
    dt.feature_importances_, index=feature_cols
).sort_values()
axes[1].barh(dt_importance.index, dt_importance.values,
             color=COLORS["dt"], alpha=0.85, edgecolor="white")
axes[1].set_title("Decision Tree\n(Gini Importance)",
                  fontsize=12, fontweight="bold")
axes[1].set_xlabel("Onem Skoru")

plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "7_feature_importance.png"),
            dpi=130, bbox_inches="tight")
plt.close()
print("  7_feature_importance.png kaydedildi")


# -------------------------------------------------------
# BOLUM 7: CAPRAZ DOGRULAMA (Cross-Validation)
# -------------------------------------------------------
# 5-Fold CV: Veriyi 5 esit parcaya bol, sirayla her parca test seti olur.
# Asil amac: modelin veriyi ezberleyip ezberlememedigini kontrol.
# Dusuk standart sapma (std) = tutarli ve guvenilir performans anlami tasiyor.
print("\n5-Fold Cross-Validation yapiliyor...")

for name, (model, _) in models.items():
    cv_scores = cross_val_score(model, scaler.transform(X), y,
                                cv=5, scoring="roc_auc")
    print(f"  {name:<22}: {cv_scores.mean():.3f} +/- {cv_scores.std():.3f}")


# -------------------------------------------------------
# BOLUM 8: TAHMIN FONKSIYONU
# -------------------------------------------------------
def tahmin_yap(hasta_bilgileri: dict, model_adi: str = "SVM (RBF)"):
    """
    Yeni bir hasta icin diyabet tahmin yapar.

    Parametreler:
        hasta_bilgileri : {
            "preg": int,    # Hamilelik sayisi
            "plas": float,  # Plazma glukozu (mg/dL)
            "pres": float,  # Kan basinci (mmHg)
            "skin": float,  # Cilt kalnligi (mm)
            "insu": float,  # Insulin (muU/ml)
            "mass": float,  # BMI (kg/m2)
            "pedi": float,  # Diyabet pedigree fonksiyonu
            "age" : int     # Yas
        }
        model_adi : "Logistic Regression" | "SVM (RBF)" | "Decision Tree"

    DonuT degerleri:
        tahmin   : 0 (saglikli) veya 1 (diyabetli)
        olasilik : diyabetli olma olasiligi (0.0 - 1.0)
    """
    model_map = {
        "Logistic Regression": log_reg,
        "SVM (RBF)":           svm,
        "Decision Tree":       dt
    }

    # Girdi verisini numpy dizisine donustur
    X_yeni = np.array([[
        hasta_bilgileri["preg"], hasta_bilgileri["plas"],
        hasta_bilgileri["pres"], hasta_bilgileri["skin"],
        hasta_bilgileri["insu"], hasta_bilgileri["mass"],
        hasta_bilgileri["pedi"], hasta_bilgileri["age"]
    ]])

    # Egitim setiyle ayni olceklemeyi uygula
    X_yeni_scaled = scaler.transform(X_yeni)

    # Secilen modelle tahmin yap
    model    = model_map[model_adi]
    tahmin   = model.predict(X_yeni_scaled)[0]
    olasilik = model.predict_proba(X_yeni_scaled)[0][1]

    sonuc = "DIYABETLI" if tahmin == 1 else "SAGLIKLI"
    print(f"\n{'='*50}")
    print(f"  Model       : {model_adi}")
    print(f"  Sonuc       : {sonuc}")
    print(f"  Diyabet Ola.: %{olasilik*100:.1f}")
    print(f"{'='*50}")
    return tahmin, olasilik


# Ornek hasta tahmini (veri setindeki ilk satir - bilinen diyabetli)
# preg=6, plas=148, kan basinci=72, cilt=35, insulin=0, BMI=33.6, DPF=0.627, yas=50
print("\nOrnek Hasta Tahmini:")
ornek_hasta = {
    "preg": 6, "plas": 148, "pres": 72,
    "skin": 35, "insu": 0,  "mass": 33.6,
    "pedi": 0.627, "age": 50
}
tahmin_yap(ornek_hasta, "Logistic Regression")
tahmin_yap(ornek_hasta, "SVM (RBF)")
tahmin_yap(ornek_hasta, "Decision Tree")

print("\n" + "=" * 60)
print("  Proje tamamlandi! Tum grafikler kaydedildi.")
print("=" * 60)
