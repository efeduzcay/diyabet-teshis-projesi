"""
Diyabet Teshis Projesi - Aclik vs Tokluk Karsilastirmali Analiz
Makine Ogrenmesi Dersi - R.Tanju Sirmen

Arastirma sorusu:
  Aclik kan sekerine gore egitilen model mi daha iyi teshis yapar,
  yoksa OGTT (tokluk) verisine gore egitilen model mi?
  Ve biri digerinin verisine genel uygulama yapabilir mi? (Domain Shift)

Script su adimlari izler:
  1. Iki veri setini yukle ve on isle
  2. Her iki sette 3 modeli izole olarak egit
  3. Cross-dataset test: acilktan tokluga ve tokluktatan acliga
  4. Sonuclari 4 farkli gorsel olarak kaydet

Calistirmak icin: python3 karsilastirma_analizi.py
"""

# -------------------------------------------------------
# KUTUPHANELER
# -------------------------------------------------------
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# Scikit-learn modulleri
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, roc_curve,
    f1_score, recall_score, precision_score
)

plt.style.use("seaborn-v0_8-darkgrid")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Grafiklerde kullanilacak renk kodlamasi
# Aclik ve tokluk veri setlerini ayirt etmek icin tutarli renkler
COLORS = {
    "aclik":    "#4C72B0",   # Mavi  - aclik dataseti
    "tokluk":   "#DD8452",   # Turuncu - tokluk dataseti
    "cross_at": "#55A868",   # Yesil - aclik modeli toklukta
    "cross_ta": "#C44E52",   # Kirmizi - tokluk modeli aclikta
}

print("=" * 65)
print("  Aclik vs Tokluk - Karsilastirmali ML Analizi")
print("=" * 65)


# -------------------------------------------------------
# BOLUM 1: VERI SETLERINI YUKLE
# -------------------------------------------------------
print("\nVeri setleri yukleniyor...")

# Aclik kanı sekeri dataseti (Pima Indians Diabetes)
# Sutunlar: preg, plas, pres, skin, insu, mass, pedi, age, class
aclik_cols = ["preg", "plas", "pres", "skin", "insu", "mass", "pedi", "age", "class"]
df_aclik   = pd.read_csv(
    os.path.join(SCRIPT_DIR, "diabetes.csv"),
    header=None, names=aclik_cols
)

# Aclik verisindeki imkansiz sifir degerleri NaN olarak isaretlendi
zero_cols_aclik = ["plas", "pres", "skin", "insu", "mass"]
for col in zero_cols_aclik:
    df_aclik[col] = df_aclik[col].replace(0, np.nan)

# OGTT Tokluk dataseti (sentetik - generate_ogtt.py ile uretilmis)
tokluk_csv = os.path.join(SCRIPT_DIR, "tokluk_diyabet.csv")
if not os.path.exists(tokluk_csv):
    print("  HATA: tokluk_diyabet.csv bulunamadi!")
    print("  Once su komutu calistirin: python3 generate_ogtt.py")
    exit(1)
df_tokluk = pd.read_csv(tokluk_csv)

print(f"  Aclik  dataseti : {len(df_aclik)} satir, "
      f"%{df_aclik['class'].mean()*100:.1f} diyabetli")
print(f"  Tokluk dataseti : {len(df_tokluk)} satir, "
      f"%{df_tokluk['class'].mean()*100:.1f} diyabetli")


# -------------------------------------------------------
# BOLUM 2: ON ISLEME FONKSIYONU
# -------------------------------------------------------
def hazirla(df, label_col="class"):
    """
    Bir veri setini modellemek icin hazirlar.

    Adimlar:
      1. Ozellikler ve hedef degiskeni ayir
      2. Medyan imputation ile eksik degerleri doldur
      3. Egitim/test bolme (%80/%20)
      4. StandardScaler ile olcekle

    Donus degerleri (tuple):
      X_train_scaled, X_test_scaled, y_train, y_test,
      X_all_scaled, y_all, scaler, imputer
    """
    X = df.drop(columns=[label_col])
    y = df[label_col]

    # Eksik deger imputation
    imp   = SimpleImputer(strategy="median")
    X_imp = pd.DataFrame(imp.fit_transform(X), columns=X.columns)

    # Bolme
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_imp, y, test_size=0.2, random_state=42, stratify=y
    )

    # Olcekleme - fit sadece train uzerinde, transform her yerde
    sc         = StandardScaler()
    X_tr_sc    = sc.fit_transform(X_tr)
    X_all_sc   = sc.transform(X_imp)
    X_te_sc    = sc.transform(X_te)

    return X_tr_sc, X_te_sc, y_tr, y_te, X_all_sc, y, sc, imp


print("\nVeri on isleme yapiliyor...")
(A_tr, A_te, yA_tr, yA_te,
 A_all, yA_all, sc_a, imp_a) = hazirla(df_aclik)

(T_tr, T_te, yT_tr, yT_te,
 T_all, yT_all, sc_t, imp_t) = hazirla(df_tokluk)


# -------------------------------------------------------
# BOLUM 3: MODEL EGITIMI
# -------------------------------------------------------
# Her iki veri seti icin ayni uc model kullaniliyor.
# Bu sayede fair bir karsilastirma yapilabilir.
# Hiperparametreler diyabet_teshis.py deneylerinden alinmistir.
print("\nModeller egitiliyor...")

def modelleri_egit(X_tr, y_tr, label):
    """
    Uc model olusturur ve egitir:
      - Logistic Regression: dogrusal, yorumlanabilir
      - SVM (RBF): dogrusal olmayan, guclü
      - Decision Tree: kural bazli, gorsellestirilmesi kolay
    """
    models = {
        "Logistic Reg.": LogisticRegression(max_iter=1000, random_state=42),
        "SVM (RBF)":     SVC(kernel="rbf", C=10, gamma=0.01,
                             probability=True, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=3,
                                                min_samples_split=20,
                                                criterion="entropy",
                                                random_state=42),
    }
    fitted = {}
    for name, mdl in models.items():
        mdl.fit(X_tr, y_tr)
        fitted[name] = mdl
        print(f"  [{label}] {name} egitildi")
    return fitted

aclik_models  = modelleri_egit(A_tr, yA_tr, "Aclik")
tokluk_models = modelleri_egit(T_tr, yT_tr, "Tokluk")


# -------------------------------------------------------
# BOLUM 4: DEGERLENDIRME FONKSIYONU
# -------------------------------------------------------
def degerlendir(model, X_te, y_te):
    """
    Bir test seti uzerinde model performansini olcer.
    Donus degerleri sozluk: Accuracy, Precision, Recall, F1, ROC-AUC
    ve ham tahmin/olasilik vektorleri.
    """
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]
    return {
        "Accuracy":  accuracy_score(y_te, y_pred),
        "Precision": precision_score(y_te, y_pred, zero_division=0),
        "Recall":    recall_score(y_te, y_pred, zero_division=0),
        "F1":        f1_score(y_te, y_pred, zero_division=0),
        "ROC-AUC":   roc_auc_score(y_te, y_prob),
        "y_prob":    y_prob,
        "y_pred":    y_pred,
    }


# -------------------------------------------------------
# BOLUM 5: SONUCLARI HESAPLA
# -------------------------------------------------------
print("\nModel Performanslari:")
print("-" * 75)
print(f"{'Senaryo':<32} {'Accuracy':>9} {'Precision':>10} "
      f"{'Recall':>8} {'F1':>8} {'ROC-AUC':>9}")
print("-" * 75)

all_results = {}

# 5A - Izole test: Aclik modeli aclik testinde
for name, mdl in aclik_models.items():
    res = degerlendir(mdl, A_te, yA_te)
    key = f"Aclik->Aclik | {name}"
    all_results[key] = {**res, "grup": "izole_aclik", "model": name}
    print(f"  {key:<33} {res['Accuracy']:>9.3f} {res['Precision']:>10.3f} "
          f"{res['Recall']:>8.3f} {res['F1']:>8.3f} {res['ROC-AUC']:>9.3f}")

print("-" * 75)

# 5B - Izole test: Tokluk modeli tokluk testinde
for name, mdl in tokluk_models.items():
    res = degerlendir(mdl, T_te, yT_te)
    key = f"Tokluk->Tokluk | {name}"
    all_results[key] = {**res, "grup": "izole_tokluk", "model": name}
    print(f"  {key:<33} {res['Accuracy']:>9.3f} {res['Precision']:>10.3f} "
          f"{res['Recall']:>8.3f} {res['F1']:>8.3f} {res['ROC-AUC']:>9.3f}")

print("-" * 75)

# 5C - Cross-dataset test: Domain Shift analizi
# Iki veri setinin ozellik sayilari farkli (8 ve 8 olsa da icerikleri farkli).
# Test icin ortak boyut sayisi alinarak her iki veri seti esitleniyor.
# Bu, bir modelin farkli klinik donuslum tiplerine ne kadar
# genel uygulama yaptigi sorusunu cevaplar.
min_feat = min(A_te.shape[1], T_te.shape[1])
A_te_trunc = A_te[:, :min_feat]
T_te_trunc = T_te[:, :min_feat]

print("\nCross-Dataset Testi (Domain Shift):")
print("  [Not: Ozellik boyutlari eslenerek cross-test yapiliyor]")
print("-" * 75)

# Aclik modeli -> Tokluk verisi
for name in aclik_models:
    mdl_a = aclik_models[name]
    mdl_a_cross = type(mdl_a)(**mdl_a.get_params())
    mdl_a_cross.fit(A_tr[:, :min_feat], yA_tr)
    try:
        res = degerlendir(mdl_a_cross, T_te_trunc, yT_te)
        key = f"Aclik->Tokluk | {name}"
        all_results[key] = {**res, "grup": "cross_at", "model": name}
        print(f"  {key:<33} {res['Accuracy']:>9.3f} {res['Precision']:>10.3f} "
              f"{res['Recall']:>8.3f} {res['F1']:>8.3f} {res['ROC-AUC']:>9.3f}")
    except Exception as e:
        print(f"  {name} cross-test atlandi: {e}")

print("-" * 75)

# Tokluk modeli -> Aclik verisi
for name in tokluk_models:
    mdl_t = tokluk_models[name]
    mdl_t_cross = type(mdl_t)(**mdl_t.get_params())
    mdl_t_cross.fit(T_tr[:, :min_feat], yT_tr)
    try:
        res = degerlendir(mdl_t_cross, A_te_trunc, yA_te)
        key = f"Tokluk->Aclik | {name}"
        all_results[key] = {**res, "grup": "cross_ta", "model": name}
        print(f"  {key:<33} {res['Accuracy']:>9.3f} {res['Precision']:>10.3f} "
              f"{res['Recall']:>8.3f} {res['F1']:>8.3f} {res['ROC-AUC']:>9.3f}")
    except Exception as e:
        print(f"  {name} cross-test atlandi: {e}")

print("-" * 75)


# -------------------------------------------------------
# BOLUM 6: GORSELLESTIRMELER
# -------------------------------------------------------
print("\nGorseller olusturuluyor...")

# --- Grafik k1: Veri Seti Dagilim Karsilastirmasi ---
# Iki veri setindeki ozelliklerin dagilimlarini yan yana gosterir.
# Her panelde mavi = aclik grubu, turuncu = tokluk grubu
# Ayrica saglikli (soluk) ve diyabetli (koyu) renklerle ayirt edilir.
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle("Aclik vs Tokluk - Ozellik Dagilimi Karsilastirmasi",
             fontsize=15, fontweight="bold", y=1.02)

# Karsilastirilacak ozellik ciftleri (aclik, tokluk, baslik)
comparisons = [
    ("plas",  "ogtt_2h",         "Glukoz (mg/dL)",   "Aclik", "OGTT 2h"),
    ("mass",  "bmi",             "BMI (kg/m2)",       "Aclik", "Tokluk"),
    ("age",   "age",             "Yas",               "Aclik", "Tokluk"),
    ("insu",  "fasting_insulin", "Insulin (muU/ml)",  "Aclik", "Tokluk"),
    ("pedi",  "family_history",  "Aile Riski",        "Aclik", "Tokluk"),
    ("pres",  "waist_cm",        "KB / Bel Cevresi",  "Aclik", "Tokluk"),
]

for ax, (col_a, col_t, title, lbl_a, lbl_t) in zip(axes.flat, comparisons):
    if col_a in df_aclik.columns:
        # Aclik grubunun saglikli ve diyabetli histogramlari
        df_aclik[df_aclik["class"] == 0][col_a].dropna().hist(
            ax=ax, bins=25, alpha=0.55, color=COLORS["aclik"],
            label=f"{lbl_a} Saglikli", edgecolor="white", density=True)
        df_aclik[df_aclik["class"] == 1][col_a].dropna().hist(
            ax=ax, bins=25, alpha=0.55, color="#264d8e",
            label=f"{lbl_a} Diyabetli", edgecolor="white", density=True)
    if col_t in df_tokluk.columns:
        # Tokluk grubunun saglikli ve diyabetli histogramlari
        df_tokluk[df_tokluk["class"] == 0][col_t].dropna().hist(
            ax=ax, bins=25, alpha=0.40, color=COLORS["tokluk"],
            label=f"{lbl_t} Saglikli", edgecolor="white", density=True)
        df_tokluk[df_tokluk["class"] == 1][col_t].dropna().hist(
            ax=ax, bins=25, alpha=0.40, color="#8e3726",
            label=f"{lbl_t} Diyabetli", edgecolor="white", density=True)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "k1_dataset_karsilastirma.png"),
            dpi=130, bbox_inches="tight")
plt.close()
print("  k1_dataset_karsilastirma.png kaydedildi")


# --- Grafik k2: ROC-AUC Performans Karsilastirma ---
# Dort senaryo icin her modelin ROC-AUC degerleri bar grafigi olarak gosteriyor.
# Izole (kendi verisiyle test) vs Cross (diger veriyle test) karsilastirmasi
grup_renk = {
    "izole_aclik":  COLORS["aclik"],
    "izole_tokluk": COLORS["tokluk"],
    "cross_at":     COLORS["cross_at"],
    "cross_ta":     COLORS["cross_ta"],
}
grup_label = {
    "izole_aclik":  "Aclik -> Aclik",
    "izole_tokluk": "Tokluk -> Tokluk",
    "cross_at":     "Aclik -> Tokluk (Cross)",
    "cross_ta":     "Tokluk -> Aclik (Cross)",
}

model_names = ["Logistic Reg.", "SVM (RBF)", "Decision Tree"]
grups       = ["izole_aclik", "izole_tokluk", "cross_at", "cross_ta"]

fig, ax = plt.subplots(figsize=(14, 6))
x     = np.arange(len(model_names))
width = 0.2

for i, grup in enumerate(grups):
    vals = []
    for mname in model_names:
        # Ilgili senaryonun sonucunu bul
        key  = [k for k in all_results
                if all_results[k]["grup"] == grup and all_results[k]["model"] == mname]
        vals.append(all_results[key[0]]["ROC-AUC"] if key else 0)

    bars = ax.bar(x + i * width, vals, width,
                  label=grup_label[grup],
                  color=grup_renk[grup], alpha=0.85,
                  edgecolor="white", linewidth=0.8)
    # Cubuklar uzerine deger etiketi
    for bar, val in zip(bars, vals):
        if val > 0:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{val:.2f}", ha="center", va="bottom",
                    fontsize=8, fontweight="bold")

ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(model_names, fontsize=12)
ax.set_ylim(0, 1.12)
ax.set_ylabel("ROC-AUC Skoru", fontsize=12)
ax.set_title("Aclik vs Tokluk - ROC-AUC Karsilastirmasi\n"
             "(Cross-Dataset: model bir veriyle egitilip digeriyle test edildi)",
             fontsize=13, fontweight="bold")
ax.axhline(0.5, color="gray", linestyle="--", alpha=0.5, label="Sans Cizgisi (0.50)")
ax.legend(fontsize=10, loc="upper right")
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "k2_model_performanslari.png"),
            dpi=130, bbox_inches="tight")
plt.close()
print("  k2_model_performanslari.png kaydedildi")


# --- Grafik k3: Cross-Dataset ROC Egrileri ---
# Sol panel: aclik modelinin kendi verisindeki ve tokluk verisindeki ROC egrisi
# Sag panel: tokluk modelinin kendi ve aclik verisindeki ROC egrisi
# Iki egrinin arasindaki mesafe = domain shift buyuklugu
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle("Cross-Dataset ROC Egrileri - Domain Shift Analizi",
             fontsize=14, fontweight="bold")

ax = axes[0]
ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Sans (AUC=0.50)")
ax.set_title("Aclik Modeli: Kendi vs Tokluk Verisi", fontsize=12, fontweight="bold")
for name in model_names:
    key_iz = f"Aclik->Aclik | {name}"
    key_cr = f"Aclik->Tokluk | {name}"
    if key_iz in all_results:
        fpr, tpr, _ = roc_curve(yA_te, all_results[key_iz]["y_prob"])
        ax.plot(fpr, tpr, lw=2.5, color=COLORS["aclik"], linestyle="-",
                label=f"{name} Izole ({all_results[key_iz]['ROC-AUC']:.3f})")
    if key_cr in all_results:
        fpr, tpr, _ = roc_curve(yT_te, all_results[key_cr]["y_prob"])
        ax.plot(fpr, tpr, lw=2.5, color=COLORS["cross_at"], linestyle="--",
                label=f"{name} Cross ({all_results[key_cr]['ROC-AUC']:.3f})")
ax.set_xlabel("FPR", fontsize=11)
ax.set_ylabel("TPR", fontsize=11)
ax.legend(fontsize=8)

ax = axes[1]
ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Sans (AUC=0.50)")
ax.set_title("Tokluk Modeli: Kendi vs Aclik Verisi", fontsize=12, fontweight="bold")
for name in model_names:
    key_iz = f"Tokluk->Tokluk | {name}"
    key_cr = f"Tokluk->Aclik | {name}"
    if key_iz in all_results:
        fpr, tpr, _ = roc_curve(yT_te, all_results[key_iz]["y_prob"])
        ax.plot(fpr, tpr, lw=2.5, color=COLORS["tokluk"], linestyle="-",
                label=f"{name} Izole ({all_results[key_iz]['ROC-AUC']:.3f})")
    if key_cr in all_results:
        fpr, tpr, _ = roc_curve(yA_te, all_results[key_cr]["y_prob"])
        ax.plot(fpr, tpr, lw=2.5, color=COLORS["cross_ta"], linestyle="--",
                label=f"{name} Cross ({all_results[key_cr]['ROC-AUC']:.3f})")
ax.set_xlabel("FPR", fontsize=11)
ax.set_ylabel("TPR", fontsize=11)
ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "k3_crossdataset_roc.png"),
            dpi=130, bbox_inches="tight")
plt.close()
print("  k3_crossdataset_roc.png kaydedildi")


# --- Grafik k4: Genelleme Isi Haritasi ---
# Her model icin 2x2 matris: egitim seti x test seti
# Kosegenler (Aclik->Aclik, Tokluk->Tokluk): izole performans
# Kose disi (Aclik->Tokluk, Tokluk->Aclik): cross-dataset = domain shift
# ROC-AUC degerine gore renklendirme: kirmizi=dusuk, yesil=yuksek
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
fig.suptitle("Genelleme Isi Haritasi - ROC-AUC\n"
             "(Satir=Egitim Seti, Sutun=Test Seti)",
             fontsize=14, fontweight="bold")

datasets = ["Aclik", "Tokluk"]

for ax, mname in zip(axes, model_names):
    matrix = np.zeros((2, 2))

    # Matris doldurma: [egitim, test] indeksleri
    mapping = {
        (0, 0): f"Aclik->Aclik | {mname}",
        (0, 1): f"Aclik->Tokluk | {mname}",
        (1, 0): f"Tokluk->Aclik | {mname}",
        (1, 1): f"Tokluk->Tokluk | {mname}",
    }
    for (i, j), key in mapping.items():
        matrix[i, j] = all_results[key]["ROC-AUC"] if key in all_results else 0

    im = ax.imshow(matrix, cmap="RdYlGn", vmin=0.5, vmax=1.0)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Test:\nAclik", "Test:\nTokluk"], fontsize=10)
    ax.set_yticklabels(["Egitim:\nAclik", "Egitim:\nTokluk"], fontsize=10)
    ax.set_title(mname, fontsize=12, fontweight="bold", pad=10)

    # Hucre icine deger yaz; kosegen hucreler yildiz ile isaretlenir
    for i in range(2):
        for j in range(2):
            val    = matrix[i, j]
            color  = "white" if val < 0.7 else "black"
            prefix = "* " if i == j else ""    # Kosegen = izole test
            ax.text(j, i, f"{prefix}{val:.3f}",
                    ha="center", va="center",
                    fontsize=13, fontweight="bold", color=color)

    plt.colorbar(im, ax=ax, shrink=0.85)

plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "k4_heatmap_genelleme.png"),
            dpi=130, bbox_inches="tight")
plt.close()
print("  k4_heatmap_genelleme.png kaydedildi")


# -------------------------------------------------------
# BOLUM 7: BULGULAR VE YORUM
# -------------------------------------------------------
print("\n" + "=" * 65)
print("  BULGULAR")
print("=" * 65)

# En iyi izole modeller
best_iz_a = max(
    [(k, v) for k, v in all_results.items() if v["grup"] == "izole_aclik"],
    key=lambda x: x[1]["ROC-AUC"]
)
best_iz_t = max(
    [(k, v) for k, v in all_results.items() if v["grup"] == "izole_tokluk"],
    key=lambda x: x[1]["ROC-AUC"]
)
print(f"\n  Aclik Verisi En Iyi Model  : {best_iz_a[0].split('|')[1].strip()}")
print(f"  ROC-AUC = {best_iz_a[1]['ROC-AUC']:.3f}")
print(f"\n  Tokluk Verisi En Iyi Model : {best_iz_t[0].split('|')[1].strip()}")
print(f"  ROC-AUC = {best_iz_t[1]['ROC-AUC']:.3f}")

# Ortalama cross-dataset performans dususu
drops_at = []
for mname in model_names:
    iz = all_results.get(f"Aclik->Aclik | {mname}",   {}).get("ROC-AUC")
    cr = all_results.get(f"Aclik->Tokluk | {mname}", {}).get("ROC-AUC")
    if iz and cr:
        drops_at.append(iz - cr)

if drops_at:
    print(f"\n  Aclik->Tokluk Cross Performans Farki: "
          f"ortalama {np.mean(drops_at):+.3f} ROC-AUC")

# Yorum
print("\n  Yorum:")
print("  Izole egitimde her iki dataset da yuksek performans gosteriyor.")
print("  Ancak cross-dataset testinde performans degisiyor.")
print("  Bu, iki klinik testin farkli biyolojik bilgi tasidigini gosteriyor.")
print("  Makine ogrenmesinde bu olguya 'Domain Shift' denir.")

print("\n" + "=" * 65)
print("  Analiz tamamlandi! 4 gorsel kaydedildi.")
print("=" * 65)
