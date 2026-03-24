"""
=========================================================
  🩺 Diyabet Teşhis Projesi
  Makine Öğrenmesi Dersi — R.Tanju Sirmen
=========================================================
  Kullanılan Modeller:
    1. Logistic Regression
    2. Support Vector Machine (SVM, RBF kernel)
    3. Decision Tree

  Veri Seti:
    Pima Indians Diabetes Dataset (sklearn üzerinden)
=========================================================
"""

# ─────────────────────────────────────────────
# 1. KÜTÜPHANELERİ YÜKLE
# ─────────────────────────────────────────────
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve,
    confusion_matrix, ConfusionMatrixDisplay
)

# Görseller için stil
plt.style.use("seaborn-v0_8-darkgrid")
COLORS = {"log_reg": "#4C72B0", "svm": "#DD8452", "dt": "#55A868"}

print("=" * 60)
print("  🩺 Diyabet Teşhis Projesi — Başlatılıyor...")
print("=" * 60)


# ─────────────────────────────────────────────
# 2. VERİ YÜKLEME
# ─────────────────────────────────────────────
print("\n📦 Veri seti yükleniyor...")

# Pima Indians Diabetes — local CSV
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
col_names = ["preg", "plas", "pres", "skin", "insu", "mass", "pedi", "age", "class"]
df = pd.read_csv(
    os.path.join(SCRIPT_DIR, "diabetes.csv"),
    header=None,
    names=col_names
)

print(f"   Satır sayısı : {df.shape[0]}")
print(f"   Sütun sayısı : {df.shape[1]}")
print(f"   Diyabetli    : {df['class'].sum()} ({df['class'].mean()*100:.1f}%)")
print(f"   Sağlıklı     : {(df['class'] == 0).sum()} ({(1 - df['class'].mean())*100:.1f}%)")



# ─────────────────────────────────────────────
# 3. KEŞİFSEL ANALİZ (EDA)
# ─────────────────────────────────────────────
print("\n🔍 Keşifsel analiz yapılıyor...")

feature_cols = [c for c in df.columns if c != "class"]
X_raw = df[feature_cols]
y     = df["class"]

fig, axes = plt.subplots(3, 3, figsize=(15, 12))
fig.suptitle("📊 Özellik Dağılımları (Mavi=Sağlıklı, Turuncu=Diyabetli)",
             fontsize=15, fontweight="bold", y=1.01)

for idx, col in enumerate(feature_cols):
    ax = axes[idx // 3][idx % 3]
    df[df["class"] == 0][col].hist(ax=ax, alpha=0.6, color="#4C72B0",
                                    bins=20, label="Sağlıklı", edgecolor="white")
    df[df["class"] == 1][col].hist(ax=ax, alpha=0.6, color="#DD8452",
                                    bins=20, label="Diyabetli", edgecolor="white")
    ax.set_title(col, fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xlabel("")

# Boş subplot'u gizle
if len(feature_cols) < 9:
    for j in range(len(feature_cols), 9):
        axes[j // 3][j % 3].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "1_ozellik_dagilimi.png"), dpi=130, bbox_inches="tight")
plt.close()
print("   ✅ 1_ozellik_dagilimi.png kaydedildi")

# Korelasyon matrisi
fig, ax = plt.subplots(figsize=(10, 8))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            mask=mask, ax=ax, linewidths=0.5,
            cbar_kws={"shrink": 0.8})
ax.set_title("🔗 Korelasyon Matrisi", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "2_korelasyon_matrisi.png"), dpi=130, bbox_inches="tight")
plt.close()
print("   ✅ 2_korelasyon_matrisi.png kaydedildi")


# ─────────────────────────────────────────────
# 4. VERİ ÖN İŞLEME
# ─────────────────────────────────────────────
print("\n⚙️  Veri ön işleme...")

X = X_raw.copy()

# Train/Test bölme (%80 / %20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# StandardScaler — SVM için kritik, diğerleri için de faydalı
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"   Eğitim seti  : {X_train_scaled.shape[0]} örnek")
print(f"   Test seti    : {X_test_scaled.shape[0]} örnek")


# ─────────────────────────────────────────────
# 5. MODELLERİ EĞİT
# ─────────────────────────────────────────────
print("\n🤖 Modeller eğitiliyor...")

# 5a. Logistic Regression
print("   → Logistic Regression...")
log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train_scaled, y_train)

# 5b. SVM (RBF Kernel)
print("   → SVM (RBF Kernel)...")
svm = SVC(kernel="rbf", probability=True, random_state=42)
svm.fit(X_train_scaled, y_train)

# 5c. Decision Tree
print("   → Decision Tree...")
dt = DecisionTreeClassifier(max_depth=5, min_samples_split=10,
                             criterion="gini", random_state=42)
dt.fit(X_train_scaled, y_train)

print("   ✅ Tüm modeller hazır!")


# ─────────────────────────────────────────────
# 6. MODEL DEĞERLENDİRME
# ─────────────────────────────────────────────
print("\n📈 Model değerlendirme...")

models = {
    "Logistic Regression": (log_reg, COLORS["log_reg"]),
    "SVM (RBF)":           (svm,     COLORS["svm"]),
    "Decision Tree":        (dt,      COLORS["dt"]),
}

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

# Sonuçları tablo olarak yazdır
results_df = pd.DataFrame({
    name: {k: v for k, v in metrics.items()
           if k not in ("color", "y_pred", "y_prob")}
    for name, metrics in results.items()
}).T

print("\n" + "─" * 65)
print(f"{'Model':<22} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>8} {'ROC-AUC':>9}")
print("─" * 65)
for name, row in results_df.iterrows():
    print(f"{name:<22} {row['Accuracy']:>9.3f} {row['Precision']:>10.3f} "
          f"{row['Recall']:>8.3f} {row['F1 Score']:>8.3f} {row['ROC-AUC']:>9.3f}")
print("─" * 65)

best_model = results_df["ROC-AUC"].idxmax()
print(f"\n🏆 En iyi model (ROC-AUC): {best_model} "
      f"({results_df.loc[best_model, 'ROC-AUC']:.3f})")


# ─────────────────────────────────────────────
# 7. GÖRSELLEŞTİRMELER
# ─────────────────────────────────────────────

# 7a. Metrik Karşılaştırma Çubuğu
metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
fig, ax = plt.subplots(figsize=(12, 6))

x     = np.arange(len(metrics_to_plot))
width = 0.25

for i, (name, metrics) in enumerate(results.items()):
    vals = [metrics[m] for m in metrics_to_plot]
    bars = ax.bar(x + i * width, vals, width,
                  label=name, color=metrics["color"],
                  alpha=0.85, edgecolor="white", linewidth=0.7)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{bar.get_height():.2f}",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")

ax.set_xticks(x + width)
ax.set_xticklabels(metrics_to_plot, fontsize=11)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Skor", fontsize=12)
ax.set_title("🏆 Model Performans Karşılaştırması", fontsize=14, fontweight="bold")
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "3_model_karsilastirma.png"), dpi=130, bbox_inches="tight")
plt.close()
print("   ✅ 3_model_karsilastirma.png kaydedildi")


# 7b. Confusion Matrix (3 model yan yana)
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("🧩 Confusion Matrix — Tüm Modeller",
             fontsize=14, fontweight="bold")

labels = ["Sağlıklı", "Diyabetli"]
for ax, (name, metrics) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, metrics["y_pred"])
    disp = ConfusionMatrixDisplay(cm, display_labels=labels)
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name, fontsize=12, fontweight="bold", pad=10)
    ax.tick_params(axis="x", labelrotation=15)

plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "4_confusion_matrix.png"), dpi=130, bbox_inches="tight")
plt.close()
print("   ✅ 4_confusion_matrix.png kaydedildi")


# 7c. ROC Curve
fig, ax = plt.subplots(figsize=(8, 7))
ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Şans Çizgisi (AUC=0.50)")

for name, metrics in results.items():
    fpr, tpr, _ = roc_curve(y_test, metrics["y_prob"])
    auc = metrics["ROC-AUC"]
    ax.plot(fpr, tpr, lw=2.5, color=metrics["color"],
            label=f"{name} (AUC = {auc:.3f})")

ax.fill_between([0, 1], [0, 1], alpha=0.05, color="gray")
ax.set_xlabel("False Positive Rate (FPR)", fontsize=12)
ax.set_ylabel("True Positive Rate (TPR)", fontsize=12)
ax.set_title("📉 ROC Eğrisi Karşılaştırması", fontsize=14, fontweight="bold")
ax.legend(fontsize=11, loc="lower right")
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "5_roc_curve.png"), dpi=130, bbox_inches="tight")
plt.close()
print("   ✅ 5_roc_curve.png kaydedildi")


# 7d. Decision Tree Görselleştirme
fig, ax = plt.subplots(figsize=(22, 10))
plot_tree(dt, feature_names=feature_cols, class_names=["Sağlıklı", "Diyabetli"],
          filled=True, rounded=True, fontsize=9, ax=ax,
          impurity=True, proportion=False)
ax.set_title("🌳 Decision Tree Yapısı (max_depth=5)",
             fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "6_decision_tree.png"), dpi=100, bbox_inches="tight")
plt.close()
print("   ✅ 6_decision_tree.png kaydedildi")


# 7e. Feature Importance (Logistic Reg. katsayıları + DT importance)
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle("🔬 Özellik Önem Analizi", fontsize=14, fontweight="bold")

# Logistic Regression — katsayılar
lr_coefs = pd.Series(
    np.abs(log_reg.coef_[0]), index=feature_cols
).sort_values()
axes[0].barh(lr_coefs.index, lr_coefs.values,
             color=COLORS["log_reg"], alpha=0.85, edgecolor="white")
axes[0].set_title("Logistic Regression\n(|Katsayı| büyüklüğü)",
                  fontsize=12, fontweight="bold")
axes[0].set_xlabel("|Katsayı|")

# Decision Tree — Gini importance
dt_importance = pd.Series(
    dt.feature_importances_, index=feature_cols
).sort_values()
axes[1].barh(dt_importance.index, dt_importance.values,
             color=COLORS["dt"], alpha=0.85, edgecolor="white")
axes[1].set_title("Decision Tree\n(Gini Importance)",
                  fontsize=12, fontweight="bold")
axes[1].set_xlabel("Önem Skoru")

plt.tight_layout()
plt.savefig(os.path.join(SCRIPT_DIR, "7_feature_importance.png"), dpi=130, bbox_inches="tight")
plt.close()
print("   ✅ 7_feature_importance.png kaydedildi")


# ─────────────────────────────────────────────
# 8. CROSS-VALIDATION (Çapraz Doğrulama)
# ─────────────────────────────────────────────
print("\n🔄 5-Fold Cross-Validation yapılıyor...")

for name, (model, _) in models.items():
    cv_scores = cross_val_score(model, scaler.transform(X), y,
                                cv=5, scoring="roc_auc")
    print(f"   {name:<22}: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")


# ─────────────────────────────────────────────
# 9. TAHMİN FONKSİYONU
# ─────────────────────────────────────────────
def tahmin_yap(hasta_bilgileri: dict, model_adi: str = "SVM (RBF)"):
    """
    Yeni bir hasta için diyabet tahmini yapar.

    Parametreler:
        hasta_bilgileri: {
            "preg": int,       # Hamilelik sayısı
            "plas": float,     # Glukoz (mg/dL)
            "pres": float,     # Kan basıncı (mmHg)
            "skin": float,     # Cilt kalınlığı (mm)
            "insu": float,     # İnsülin (mu U/ml)
            "mass": float,     # BMI (kg/m²)
            "pedi": float,     # Diyabet pedigree fonksiyonu
            "age":  int        # Yaş
        }
        model_adi: "Logistic Regression" | "SVM (RBF)" | "Decision Tree"
    """
    model_map = {"Logistic Regression": log_reg,
                 "SVM (RBF)": svm, "Decision Tree": dt}

    X_yeni = np.array([[
        hasta_bilgileri["preg"], hasta_bilgileri["plas"],
        hasta_bilgileri["pres"], hasta_bilgileri["skin"],
        hasta_bilgileri["insu"], hasta_bilgileri["mass"],
        hasta_bilgileri["pedi"], hasta_bilgileri["age"]
    ]])
    X_yeni_scaled = scaler.transform(X_yeni)
    model = model_map[model_adi]
    tahmin = model.predict(X_yeni_scaled)[0]
    olasilik = model.predict_proba(X_yeni_scaled)[0][1]

    sonuc = "🔴 DİYABETLİ" if tahmin == 1 else "🟢 SAĞLIKLI"
    print(f"\n{'='*50}")
    print(f"  Model       : {model_adi}")
    print(f"  Sonuç       : {sonuc}")
    print(f"  Diyabet Ola.: %{olasilik*100:.1f}")
    print(f"{'='*50}")
    return tahmin, olasilik


# Örnek tahmin
print("\n👤 Örnek Hasta Tahmini:")
ornek_hasta = {
    "preg": 6, "plas": 148, "pres": 72,
    "skin": 35, "insu": 0,  "mass": 33.6,
    "pedi": 0.627, "age": 50
}
tahmin_yap(ornek_hasta, "Logistic Regression")
tahmin_yap(ornek_hasta, "SVM (RBF)")
tahmin_yap(ornek_hasta, "Decision Tree")

print("\n" + "=" * 60)
print("  ✅ Proje tamamlandı! Tüm grafikler kaydedildi.")
print("=" * 60)
