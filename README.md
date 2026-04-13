# Diyabet Teşhis Projesi

**Makine Öğrenmesi Dersi — R. Tanju Sirmen**  
Piri Reis Üniversitesi

---

## Proje Hakkında

Bu proje, diyabet hastalığının makine öğrenmesi yöntemleriyle teşhis edilmesini inceler. Projenin özgün katkısı, iki farklı klinik test yöntemini karşılaştırmalı olarak analiz etmesidir:

- **Açlık Kan Şekeri Testi** — 8+ saat aç kaldıktan sonra alınan kan şekeri ölçümü (Pima Indians Diabetes Veri Seti)
- **OGTT Tokluk Testi** — 75g glukoz içildikten 2 saat sonra alınan ölçüm (Sentetik veri, ADA eşiklerine göre üretilmiş)

---

## Veri Setleri

### 1. Açlık Kan Şekeri (diabetes.csv)
Kaynak: Pima Indians Diabetes Dataset  
768 hasta kaydı, 8 özellik:

| Sütun | Açıklama |
|-------|----------|
| preg  | Hamilelik sayısı |
| plas  | Açlık plazma glukozu (mg/dL) |
| pres  | Diyastolik kan basıncı (mmHg) |
| skin  | Cilt kalınlığı (mm) |
| insu  | İnsülin (μU/ml) |
| mass  | Vücut kitle indeksi — BMI (kg/m²) |
| pedi  | Diyabet pedigree fonksiyonu (aile öyküsü) |
| age   | Yaş |
| class | 0 = Sağlıklı, 1 = Diyabetli |

### 2. Tokluk / OGTT (tokluk_diyabet.csv)
Kaynak: Sentetik veri — generate_ogtt.py ile üretilmiştir  
800 hasta kaydı, 8 özellik:

| Sütun | Açıklama |
|-------|----------|
| ogtt_2h | OGTT 2. saat glukozu (mg/dL) |
| hba1c | HbA1c — 3 aylık ortalama kan şekeri (%) |
| bmi | Vücut kitle indeksi (kg/m²) |
| age | Yaş |
| fasting_insulin | Açlık insülini (μU/ml) |
| waist_cm | Bel çevresi (cm) |
| family_history | Ailede diyabet öyküsü (0/1) |
| physical_activity | Fiziksel aktivite skoru (0–5) |
| class | 0 = Sağlıklı, 1 = Diyabetli |

---

## Klinik Eşikler

| Test | Sağlıklı | Prediyabet | Diyabet |
|------|----------|------------|---------|
| Açlık glukozu (mg/dL) | < 100 | 100 – 125 | ≥ 126 |
| OGTT 2h glukozu (mg/dL) | < 140 | 140 – 199 | ≥ 200 |
| HbA1c (%) | < 5.7 | 5.7 – 6.4 | ≥ 6.5 |

---

## Kullanılan Modeller

- Logistic Regression
- Support Vector Machine — SVM (RBF Kernel, GridSearchCV ile optimize edilmiş)
- Decision Tree (GridSearchCV ile optimize edilmiş)

## Teknik Özellikler

- Eksik değer analizi ve medyan imputation (Pima'daki sıfır değerleri)
- GridSearchCV ile hiperparametre optimizasyonu (SVM ve Decision Tree)
- 5-Fold Cross-Validation ile model güvenilirliği analizi
- Cross-dataset testi ve Domain Shift analizi
- 11 adet görselleştirme (EDA, Confusion Matrix, ROC, Feature Importance, Karşılaştırma)
- Streamlit web uygulaması (3 sekme: Açlık / Tokluk / Karşılaştır)

---

## Proje Dosyaları

| Dosya | Açıklama |
|-------|----------|
| `diabetes.csv` | Pima Indians Diabetes açlık veri seti |
| `tokluk_diyabet.csv` | Sentetik OGTT tokluk veri seti |
| `diyabet_teşhis.py` | Ana analiz: EDA, model eğitimi, görselleştirme |
| `save_model.py` | Açlık SVM modelini eğitip .pkl olarak kaydeder |
| `generate_ogtt.py` | OGTT veri seti üretir ve tokluk modelini kaydeder |
| `karsilastirma_analizi.py` | İki dataset karşılaştırma ve domain shift analizi |
| `app.py` | Streamlit web uygulaması |
| `svm_model.pkl` | Eğitilmiş açlık SVM modeli |
| `ogtt_model.pkl` | Eğitilmiş tokluk SVM modeli |
| `*.png` | Otomatik üretilen grafik dosyaları |

---

## Kurulum ve Çalıştırma

```bash
# Bağımlılıkları kur
pip install pandas numpy matplotlib seaborn scikit-learn streamlit joblib

# Adım 1: Açlık modelini eğit ve kaydet
python3 save_model.py

# Adım 2: OGTT veri seti üret ve tokluk modelini kaydet
python3 generate_ogtt.py

# Adım 3: Ana analizi çalıştır (7 grafik üretir)
python3 diyabet_teşhis.py

# Adım 4: Karşılaştırma analizini çalıştır (4 grafik üretir)
python3 karsilastirma_analizi.py

# Adım 5: Web uygulamasını başlat
streamlit run app.py
```

---

## Sunum İçin Örnek Test Değerleri

Aşağıdaki değerler web uygulamasında kullanılarak modelin canlı tahmin yapması gösterilebilir.

### Açlık Kan Şekeri Testi (Tab 1)

| # | Senaryo | Yaş | Açlık Glukozu (mg/dL) | Kan Basıncı (mmHg) | Boy (cm) | Kilo (kg) | Beklenen Sonuç |
|---|---------|-----|----------------------|---------------------|----------|-----------|----------------|
| 1 | Genç sağlıklı birey | 24 | 88 | 68 | 177 | 68 | Sağlıklı |
| 2 | Orta yaş, normal | 38 | 96 | 72 | 172 | 74 | Sağlıklı |
| 3 | Prediyabet sınırı | 44 | 118 | 78 | 168 | 83 | Orta risk |
| 4 | Yüksek glukoz | 52 | 148 | 84 | 165 | 93 | Diyabet riski |
| 5 | Ağır diyabetik profil | 59 | 180 | 90 | 160 | 108 | Yüksek diyabet riski |

### OGTT Tokluk Testi (Tab 2)

| # | Senaryo | OGTT 2h (mg/dL) | HbA1c (%) | Yaş | Boy (cm) | Kilo (kg) | Bel (cm) | Aile | Aktivite | Beklenen |
|---|---------|----------------|-----------|-----|----------|-----------|----------|------|----------|---------|
| 1 | Sağlıklı genç | 112 | 5.1 | 26 | 175 | 67 | 76 | Hayır | 4 | Sağlıklı |
| 2 | Aktif orta yaş | 128 | 5.4 | 38 | 170 | 75 | 84 | Hayır | 3 | Sağlıklı |
| 3 | Sınır değer | 162 | 6.1 | 46 | 167 | 85 | 93 | Evet | 2 | Orta risk |
| 4 | Diyabetik profil | 218 | 7.8 | 54 | 163 | 96 | 107 | Evet | 1 | Diyabet riski |
| 5 | Ağır diyabetik | 255 | 9.4 | 63 | 158 | 110 | 122 | Evet | 0 | Yüksek diyabet riski |

---

## Model Performans Özeti

### Açlık Veri Seti (Pima Indians, n=768)

| Model | Accuracy | ROC-AUC | CV ROC-AUC |
|-------|----------|---------|-----------|
| Logistic Regression | 0.708 | 0.813 | 0.839 ± 0.029 |
| SVM (RBF) | 0.695 | 0.815 | 0.842 ± 0.031 |
| Decision Tree | 0.688 | 0.753 | 0.777 ± 0.045 |

### Tokluk Veri Seti (Sentetik OGTT, n=800)

| Model | Accuracy | ROC-AUC |
|-------|----------|---------|
| SVM (RBF) | %100 | 1.000 |

> Not: Tokluk veri seti sentetik olduğu için çok yüksek performans beklenebilir. Gerçek OGTT verisi ile bu oranlar düşecektir.

---

## Araştırma Sorusu ve Bulgu

**Soru:** Açlık glukozundan öğrenen model mi daha iyi teşhis yapar, yoksa OGTT tokluk verisinden öğrenen model mi? Ve biri diğerinin verisine genel uygulama yapabilir mi?

**Bulgu:** Her iki model kendi veri setinde yüksek performans göstermektedir. Ancak cross-dataset testinde (açlık modelini tokluk verisinde test etme ve tersi) performans düşmektedir. Bu olgu, makine öğrenmesinde **Domain Shift** olarak tanımlanır ve iki klinik testin birbirinden farklı biyolojik bilgi taşıdığına işaret etmektedir.
