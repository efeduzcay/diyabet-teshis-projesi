"""
Diyabet Teshis Sistemi — Aclik vs OGTT Tokluk Karsilastirmali Analiz
Makine Ogrenmesi Dersi — R. Tanju Sirmen

Kullanim: streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os

# ─────────────────────────────────────────────
# SAYFA AYARLARI
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Diyabet Teşhis Sistemi",
    page_icon="DX",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────
# AKADEMİK TEMA — CSS
# Renk paleti: Koyu lacivert zemin, beyaz metin,
# mavi/yeşil vurgu — temiz ve okunabilir
# ─────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600;700&display=swap');

  html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
  }

  /* Genel arka plan: derin lacivert */
  .stApp {
    background-color: #0d1b2a;
    min-height: 100vh;
  }

  /* Ana kart: hafif kenarlıklı, sade */
  .main-card {
    background: #112233;
    border: 1px solid #1e3a52;
    border-radius: 10px;
    padding: 1.8rem 2rem;
    margin-bottom: 1.4rem;
  }

  /* Başlık */
  .hero-title {
    text-align: center;
    font-size: 2rem;
    font-weight: 700;
    color: #e8f4fd;
    margin-bottom: 0.2rem;
    letter-spacing: -0.5px;
  }
  .hero-accent { color: #3b9edd; }

  .hero-sub {
    text-align: center;
    color: #7a9cb8;
    font-size: 0.88rem;
    margin-bottom: 1.4rem;
    letter-spacing: 0.3px;
  }

  /* Bölüm etiketleri */
  .section-label {
    color: #3b9edd;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    margin-bottom: 1rem;
    border-left: 3px solid #3b9edd;
    padding-left: 10px;
  }

  /* Mod rozeti */
  .mode-aclik {
    display: inline-block;
    background: #0f2d48;
    border: 1px solid #2a6496;
    border-radius: 6px;
    padding: 0.3rem 0.9rem;
    font-size: 0.78rem;
    font-weight: 600;
    color: #72b8e8;
    letter-spacing: 0.5px;
    margin-bottom: 1rem;
  }
  .mode-tokluk {
    display: inline-block;
    background: #2a1800;
    border: 1px solid #7a4500;
    border-radius: 6px;
    padding: 0.3rem 0.9rem;
    font-size: 0.78rem;
    font-weight: 600;
    color: #e0943a;
    letter-spacing: 0.5px;
    margin-bottom: 1rem;
  }

  /* Bilgi kutusu */
  .info-pill {
    background: #0f2030;
    border: 1px solid #1e3a52;
    border-left: 3px solid #3b9edd;
    border-radius: 6px;
    padding: 0.6rem 1rem;
    font-size: 0.81rem;
    color: #a0bfd8;
    margin-bottom: 1.2rem;
    line-height: 1.5;
  }

  /* Sonuç kutuları */
  .result-danger {
    background: #1a0a0a;
    border: 1px solid #8b2222;
    border-left: 4px solid #c0392b;
    border-radius: 8px;
    padding: 1.4rem;
    text-align: center;
  }
  .result-safe {
    background: #071510;
    border: 1px solid #145a32;
    border-left: 4px solid #1e8449;
    border-radius: 8px;
    padding: 1.4rem;
    text-align: center;
  }
  .result-emoji  { font-size: 2.5rem; }
  .result-title  { font-size: 1.5rem; font-weight: 700; color: #e8f4fd; margin: 0.3rem 0; }
  .result-sub    { color: #7a9cb8; font-size: 0.85rem; }

  .prob-label {
    color: #a0bfd8;
    font-size: 0.85rem;
    font-weight: 600;
    margin-bottom: 0.3rem;
  }

  /* Karşılaştırma bloğu */
  .compare-box {
    background: #0f2030;
    border: 1px solid #1e3a52;
    border-radius: 8px;
    padding: 1rem 1.4rem;
    margin-top: 1rem;
    color: #7a9cb8;
    font-size: 0.84rem;
    line-height: 1.7;
  }

  /* Giriş etiketleri */
  div[data-testid="stNumberInput"] label,
  div[data-testid="stSelectbox"] label,
  div[data-testid="stSlider"] label {
    color: #a0bfd8 !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
  }

  /* Giriş kutuları — metin ve kenarlık */
  div[data-testid="stNumberInput"] input {
    background: #0d1b2a !important;
    border: 1px solid #1e3a52 !important;
    border-radius: 6px !important;
    color: #e8f4fd !important;
    font-size: 0.9rem !important;
  }
  div[data-testid="stNumberInput"] input:focus {
    border-color: #3b9edd !important;
    box-shadow: 0 0 0 2px rgba(59,158,221,0.25) !important;
  }

  /* Selectbox */
  div[data-testid="stSelectbox"] > div {
    background: #0d1b2a !important;
    border: 1px solid #1e3a52 !important;
    border-radius: 6px !important;
    color: #e8f4fd !important;
  }

  /* Slider değer etiketi */
  div[data-testid="stSlider"] [data-testid="stTickBarMax"],
  div[data-testid="stSlider"] [data-testid="stTickBarMin"] {
    color: #7a9cb8 !important;
  }

  /* Ana buton */
  .stButton > button {
    background: #1a4a7a !important;
    color: #e8f4fd !important;
    border: 1px solid #2a6496 !important;
    border-radius: 7px !important;
    height: 2.8rem !important;
    font-size: 0.9rem !important;
    font-weight: 600 !important;
    width: 100% !important;
    letter-spacing: 0.3px;
    transition: background 0.2s ease !important;
  }
  .stButton > button:hover {
    background: #205a8a !important;
    border-color: #3b9edd !important;
  }

  /* Tab stilleri */
  button[data-baseweb="tab"] {
    color: #7a9cb8 !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
  }
  button[data-baseweb="tab"][aria-selected="true"] {
    color: #3b9edd !important;
    border-bottom-color: #3b9edd !important;
    font-weight: 600 !important;
  }

  /* Disclaimer */
  .disclaimer {
    background: #0f2030;
    border: 1px solid #1e3a52;
    border-radius: 8px;
    padding: 1rem 1.2rem;
    color: #4a7a9b;
    font-size: 0.78rem;
    line-height: 1.7;
    margin-top: 1.5rem;
    text-align: center;
  }

  /* Expander başlık */
  details summary {
    color: #7a9cb8 !important;
    font-size: 0.84rem !important;
  }

  hr { border-color: #1e3a52 !important; }

  /* Genel metin rengi */
  p, label, span, div { color: #c0d8ea; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# MODEL YÜKLEME
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_aclik():
    return (
        joblib.load(os.path.join(BASE_DIR, "svm_model.pkl")),
        joblib.load(os.path.join(BASE_DIR, "scaler.pkl")),
        joblib.load(os.path.join(BASE_DIR, "imputer.pkl")),
    )

@st.cache_resource
def load_tokluk():
    return (
        joblib.load(os.path.join(BASE_DIR, "ogtt_model.pkl")),
        joblib.load(os.path.join(BASE_DIR, "ogtt_scaler.pkl")),
        joblib.load(os.path.join(BASE_DIR, "ogtt_imputer.pkl")),
    )

aclik_ok  = all(os.path.exists(os.path.join(BASE_DIR, f))
                for f in ["svm_model.pkl", "scaler.pkl", "imputer.pkl"])
tokluk_ok = all(os.path.exists(os.path.join(BASE_DIR, f))
                for f in ["ogtt_model.pkl", "ogtt_scaler.pkl", "ogtt_imputer.pkl"])

if not aclik_ok:
    st.error("Açlık modeli bulunamadı. Çalıştırın: python3 save_model.py")
    st.stop()


# ─────────────────────────────────────────────
# YARDIMCI: SONUÇ KUTUSU
# ─────────────────────────────────────────────
def goster_sonuc(tahmin, olasilik, mod_label):
    st.markdown("---")
    st.markdown(f'<p class="section-label">{mod_label} — Tahmin Sonucu</p>',
                unsafe_allow_html=True)

    if tahmin == 1:
        st.markdown("""
        <div class="result-danger">
          <div class="result-emoji">!</div>
          <div class="result-title">DİYABET RİSKİ SAPTANDI</div>
          <div class="result-sub">Model bu hasta profilini diyabetli olarak sınıflandırdı.</div>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="result-safe">
          <div class="result-emoji">OK</div>
          <div class="result-title">DİYABET RİSKİ DÜŞÜK</div>
          <div class="result-sub">Model bu hasta profilinde diyabet belirtisi tespit etmedi.</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    _, col_p, _ = st.columns([1, 3, 1])
    with col_p:
        st.markdown(
            f'<p class="prob-label">Diyabet Olasılığı: '
            f'<strong style="color:#3b9edd; font-size:1.05rem;">'
            f'%{olasilik * 100:.1f}</strong></p>',
            unsafe_allow_html=True
        )
        st.progress(float(olasilik))

        if olasilik >= 0.75:
            yorum = "Yüksek risk — Uzman hekime başvurulması önerilmektedir."
        elif olasilik >= 0.50:
            yorum = "Orta risk — Takip ve yaşam tarzı değişikliği önerilmektedir."
        elif olasilik >= 0.25:
            yorum = "Düşük risk — Periyodik kontrollerin sürdürülmesi önerilmektedir."
        else:
            yorum = "Çok düşük risk — Hasta profili sağlıklı referans aralığı içindedir."

        st.markdown(
            f'<p style="color:#7a9cb8; font-size:0.81rem; '
            f'text-align:center; margin-top:0.5rem;">{yorum}</p>',
            unsafe_allow_html=True
        )


# ─────────────────────────────────────────────
# BAŞLIK
# ─────────────────────────────────────────────
st.markdown(
    '<h1 class="hero-title">Diyabet <span class="hero-accent">Teşhis</span> Sistemi</h1>',
    unsafe_allow_html=True)
st.markdown(
    '<p class="hero-sub">Makine Öğrenmesi Destekli Karşılaştırmalı Klinik Analiz — '
    'Açlık Kan Şekeri Testi · OGTT Tokluk Testi</p>',
    unsafe_allow_html=True
)

# ─────────────────────────────────────────────
# SEKMELER
# ─────────────────────────────────────────────
tab_aclik, tab_tokluk, tab_karsilastir = st.tabs([
    "Açlık Kan Şekeri",
    "OGTT Tokluk Testi",
    "Karşılaştırmalı Analiz",
])


# ══════════════════════════════════════════════
# TAB 1 — AÇLIK KAN ŞEKERİ TESTİ
# ══════════════════════════════════════════════
with tab_aclik:
    st.markdown(
        '<span class="mode-aclik">AÇLIK MODELİ — '
        'Pima Indians Veri Seti · SVM (RBF, GridSearchCV) · ROC-AUC: 0.815</span>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="info-pill">Klinik Eşik: Açlık plazma glukozu ≥ 126 mg/dL → Diyabet (ADA 2023). '
        'Bu test 8+ saat açlık sonrası uygulanır.</div>',
        unsafe_allow_html=True
    )

    st.markdown('<div class="main-card">', unsafe_allow_html=True)
    st.markdown('<p class="section-label">Hasta Verileri</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")
    with col1:
        a_age = st.number_input("Yaş", min_value=1, max_value=120, value=30,
                                step=1, key="a_age")
        a_glucose = st.number_input("Açlık Glukozu (mg/dL)", min_value=0.0,
                                    max_value=350.0, value=90.0, step=1.0,
                                    help="8+ saat açlık sonrası ölçülen plazma glukozu",
                                    key="a_glucose")
        a_bp = st.number_input("Kan Basıncı — Diyastolik (mmHg)",
                               min_value=0.0, max_value=140.0,
                               value=72.0, step=1.0, key="a_bp")
        a_insulin = st.number_input("İnsülin (μU/ml)", min_value=0.0,
                                    max_value=900.0, value=80.0, step=1.0,
                                    help="Serum insülin düzeyi. Bilinmiyorsa 80 bırakın (veri seti medyanı)",
                                    key="a_insulin")
    with col2:
        a_height = st.number_input("Boy (cm)", min_value=50.0, max_value=250.0,
                                   value=170.0, step=1.0, key="a_height")
        a_weight = st.number_input("Kilo (kg)", min_value=20.0, max_value=300.0,
                                   value=70.0, step=1.0, key="a_weight")
        a_bmi = a_weight / ((a_height / 100) ** 2)
        st.markdown(
            f'<p style="color:#7a9cb8; font-size:0.83rem; margin-top:0.4rem;">'
            f'Hesaplanan BMI: <strong style="color:#e8f4fd">{a_bmi:.1f}</strong> kg/m²</p>',
            unsafe_allow_html=True)
        a_dpf = st.number_input("Diyabet Pedigree Fonksiyonu",
                                min_value=0.0, max_value=3.0,
                                value=0.25, step=0.01,
                                help="Aile öyküsüne dayalı genetik risk skoru. "
                                     "Bilinmiyorsa 0.25 bırakın (popülasyon ortalaması)",
                                key="a_dpf")
        a_preg = st.number_input("Gebelik Sayısı", min_value=0, max_value=20,
                                 value=0, step=1,
                                 help="Toplam gebelik sayısı (erkek hastalar için 0)",
                                 key="a_preg")

    st.markdown("</div>", unsafe_allow_html=True)

    if st.button("Analiz Et — Açlık Modeli", key="btn_aclik"):
        mdl_a, sc_a, imp_a = load_aclik()
        # Model 8 özellik bekler: preg, plas, pres, skin, insu, mass, pedi, age
        # Cilt kalınlığı (skin) kullanıcıdan alınmıyor, medyanla sabitlendi
        inp = np.array([[a_preg, a_glucose, a_bp, 20.0, a_insulin, a_bmi, a_dpf, a_age]])
        scaled = sc_a.transform(inp)
        pred = mdl_a.predict(scaled)[0]
        prob = mdl_a.predict_proba(scaled)[0][1]
        goster_sonuc(pred, prob, "Açlık Kan Şekeri Testi")

        with st.expander("Girilen Hasta Verileri"):
            st.dataframe(pd.DataFrame({
                "Parametre": ["Yaş", "Açlık Glukozu (mg/dL)", "Kan Basıncı (mmHg)",
                              "İnsülin (μU/ml)", "Boy (cm)", "Kilo (kg)",
                              "BMI (kg/m²)", "Diyabet Pedigree Fonk.", "Gebelik Sayısı"],
                "Değer": [str(a_age), str(a_glucose), str(a_bp), str(a_insulin),
                          str(a_height), str(a_weight), f"{a_bmi:.1f}",
                          str(a_dpf), str(a_preg)]
            }), use_container_width=True, hide_index=True)
            st.caption(
                "Cilt kalınlığı (20 mm) veri seti medyan değeriyle sabitlenmiştir."
            )


# ══════════════════════════════════════════════
# TAB 2 — OGTT TOKLUK TESTİ
# ══════════════════════════════════════════════
with tab_tokluk:
    if not tokluk_ok:
        st.warning("OGTT modeli bulunamadı.")
        st.code("python3 generate_ogtt.py", language="bash")
    else:
        st.markdown(
            '<span class="mode-tokluk">TOKLUK MODELİ — '
            'Sentetik OGTT Veri Seti · SVM (RBF, GridSearchCV) · ROC-AUC: 1.000</span>',
            unsafe_allow_html=True
        )
        st.markdown(
            '<div class="info-pill">Klinik Eşik: 75g oral glukoz yüklemesi sonrası '
            '2. saat glukozu ≥ 200 mg/dL → Diyabet (ADA 2023).</div>',
            unsafe_allow_html=True
        )

        st.markdown('<div class="main-card">', unsafe_allow_html=True)
        st.markdown('<p class="section-label">Hasta Verileri</p>', unsafe_allow_html=True)

        col1, col2 = st.columns(2, gap="large")
        with col1:
            t_ogtt = st.number_input("OGTT 2. Saat Glukozu (mg/dL)", min_value=60.0,
                                     max_value=400.0, value=130.0, step=1.0,
                                     help="75 g glukoz içildikten 2 saat sonra ölçülen kan şekeri",
                                     key="t_ogtt")
            t_hba1c = st.number_input("HbA1c (%)", min_value=4.0, max_value=14.0,
                                      value=5.5, step=0.1,
                                      help="Glikolize hemoglobin — son 3 aylık glisemik ortalama",
                                      key="t_hba1c")
            t_age = st.number_input("Yaş", min_value=18, max_value=90, value=35,
                                    step=1, key="t_age")
            t_insulin = st.number_input("Açlık İnsülini (μU/ml)", min_value=2.0,
                                        max_value=100.0, value=10.0, step=1.0,
                                        key="t_insulin")
        with col2:
            t_height = st.number_input("Boy (cm)", min_value=50.0, max_value=250.0,
                                       value=170.0, step=1.0, key="t_height")
            t_weight = st.number_input("Kilo (kg)", min_value=20.0, max_value=300.0,
                                       value=72.0, step=1.0, key="t_weight")
            t_bmi = t_weight / ((t_height / 100) ** 2)
            st.markdown(
                f'<p style="color:#7a9cb8; font-size:0.83rem; margin-top:0.4rem;">'
                f'Hesaplanan BMI: <strong style="color:#e8f4fd">{t_bmi:.1f}</strong> kg/m²</p>',
                unsafe_allow_html=True)
            t_waist = st.number_input("Bel Çevresi (cm)", min_value=50.0,
                                      max_value=180.0, value=85.0, step=1.0,
                                      help="Göbek hizasından ölçülen bel çevresi",
                                      key="t_waist")
            t_family = st.selectbox("Ailede Diyabet Öyküsü",
                                    options=["Hayır", "Evet"], key="t_family")
            t_family_val = 1.0 if t_family == "Evet" else 0.0
            t_activity = st.slider("Fiziksel Aktivite Düzeyi (0 = Hareketsiz, 5 = Çok Aktif)",
                                   min_value=0, max_value=5, value=2, key="t_activity")

        st.markdown("</div>", unsafe_allow_html=True)

        if st.button("Analiz Et — OGTT Modeli", key="btn_tokluk"):
            mdl_t, sc_t, imp_t = load_tokluk()
            inp = np.array([[t_ogtt, t_hba1c, t_bmi, t_age,
                              t_insulin, t_waist, t_family_val, float(t_activity)]])
            scaled = sc_t.transform(inp)
            pred = mdl_t.predict(scaled)[0]
            prob = mdl_t.predict_proba(scaled)[0][1]
            goster_sonuc(pred, prob, "OGTT Tokluk Testi")

            with st.expander("Girilen Hasta Verileri"):
                st.dataframe(pd.DataFrame({
                    "Parametre": ["OGTT 2h Glukozu (mg/dL)", "HbA1c (%)", "BMI (kg/m²)",
                                  "Yaş", "Açlık İnsülin (μU/ml)", "Bel Çevresi (cm)",
                                  "Ailede Diyabet", "Fiziksel Aktivite Düzeyi"],
                    "Değer": [str(t_ogtt), str(t_hba1c), f"{t_bmi:.1f}", str(t_age),
                              str(t_insulin), str(t_waist), t_family, str(t_activity)]
                }), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════
# TAB 3 — KARŞILAŞTIRMALI ANALİZ
# ══════════════════════════════════════════════
with tab_karsilastir:
    st.markdown('<p class="section-label">Karşılaştırmalı Klinik Analiz</p>',
                unsafe_allow_html=True)

    if not tokluk_ok:
        st.warning("OGTT modeli gerekli. Önce `python3 generate_ogtt.py` çalıştırın.")
    else:
        st.markdown(
            '<div class="info-pill">'
            'Aynı hasta için açlık ve OGTT modelleri paralel çalıştırılır. '
            'Sonuçlar arasındaki fark, iki klinik yöntemin ölçtüğü biyolojik '
            'bilginin farklılığını (Domain Shift) yansıtır.'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown('<div class="main-card">', unsafe_allow_html=True)
        st.markdown('<p class="section-label">Hasta Parametreleri</p>',
                    unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3, gap="medium")
        with col1:
            k_age  = st.number_input("Yaş", min_value=18, max_value=90,
                                     value=45, step=1, key="k_age")
            k_height = st.number_input("Boy (cm)", min_value=140.0, max_value=220.0,
                                       value=170.0, step=1.0, key="k_height")
            k_weight = st.number_input("Kilo (kg)", min_value=40.0, max_value=200.0,
                                       value=85.0, step=1.0, key="k_weight")
            k_bmi = k_weight / ((k_height / 100) ** 2)
            st.markdown(
                f'<p style="color:#7a9cb8; font-size:0.82rem;">'
                f'BMI: <strong style="color:#e8f4fd">{k_bmi:.1f}</strong></p>',
                unsafe_allow_html=True)
        with col2:
            k_fasting_gluc = st.number_input("Açlık Glukozu (mg/dL)",
                                             min_value=60.0, max_value=350.0,
                                             value=110.0, step=1.0, key="k_fg")
            k_ogtt   = st.number_input("OGTT 2h Glukozu (mg/dL)",
                                       min_value=60.0, max_value=400.0,
                                       value=155.0, step=1.0, key="k_ogtt")
            k_hba1c  = st.number_input("HbA1c (%)", min_value=4.0, max_value=14.0,
                                       value=5.9, step=0.1, key="k_hba1c")
            k_insulin = st.number_input("İnsülin (μU/ml)", min_value=0.0,
                                        max_value=900.0, value=80.0, step=1.0,
                                        key="k_insulin")
        with col3:
            k_bp    = st.number_input("Kan Basıncı (mmHg)", min_value=50.0,
                                      max_value=140.0, value=80.0, step=1.0, key="k_bp")
            k_waist = st.number_input("Bel Çevresi (cm)", min_value=50.0,
                                      max_value=180.0, value=92.0, step=1.0, key="k_waist")
            k_family = st.selectbox("Ailede Diyabet", ["Hayır", "Evet"], key="k_fam")
            k_activity = st.slider("Fiziksel Aktivite (0-5)", 0, 5, 2, key="k_act")
            k_dpf   = st.number_input("Pedigree Fonk.", min_value=0.0, max_value=3.0,
                                      value=0.25, step=0.01, key="k_dpf")

        st.markdown("</div>", unsafe_allow_html=True)
        k_family_val = 1.0 if k_family == "Evet" else 0.0

        if st.button("İki Modeli Karşılaştır", key="btn_karsilastir"):
            mdl_a, sc_a, _ = load_aclik()
            mdl_t, sc_t, _ = load_tokluk()

            # Açlık modeli tahmini (8 özellik: preg, plas, pres, skin, insu, mass, pedi, age)
            inp_a = np.array([[0, k_fasting_gluc, k_bp, 20.0,
                               k_insulin, k_bmi, k_dpf, k_age]])
            pred_a = mdl_a.predict(sc_a.transform(inp_a))[0]
            prob_a = mdl_a.predict_proba(sc_a.transform(inp_a))[0][1]

            # Tokluk modeli tahmini (8 özellik: ogtt, hba1c, bmi, age, insulin, waist, family, activity)
            inp_t = np.array([[k_ogtt, k_hba1c, k_bmi, k_age,
                               10.0, k_waist, k_family_val, float(k_activity)]])
            pred_t = mdl_t.predict(sc_t.transform(inp_t))[0]
            prob_t = mdl_t.predict_proba(sc_t.transform(inp_t))[0][1]

            # Yan yana sonuç göster
            st.markdown("---")
            st.markdown('<p class="section-label">Karşılaştırma Sonucu</p>',
                        unsafe_allow_html=True)
            col_r1, col_r2 = st.columns(2, gap="large")

            def mini_sonuc(col, pred, prob, baslik):
                css = "result-danger" if pred == 1 else "result-safe"
                ikon = "!" if pred == 1 else "OK"
                sonuc = "DİYABET RİSKİ" if pred == 1 else "DÜŞÜK RİSK"
                with col:
                    st.markdown(f"**{baslik}**")
                    st.markdown(f"""
                    <div class="{css}">
                      <div class="result-emoji">{ikon}</div>
                      <div class="result-title" style="font-size:1.15rem">{sonuc}</div>
                      <div class="result-sub">Olasılık: %{prob*100:.1f}</div>
                    </div>""", unsafe_allow_html=True)
                    st.progress(float(prob))

            mini_sonuc(col_r1, pred_a, prob_a, "Açlık Modeli")
            mini_sonuc(col_r2, pred_t, prob_t, "OGTT Tokluk Modeli")

            # Yorum
            st.markdown("<br>", unsafe_allow_html=True)
            if pred_a == pred_t:
                if pred_a == 1:
                    yorum = "Her iki model diyabet riski saptadı. Endokrinoloji konsültasyonu önerilmektedir."
                else:
                    yorum = "Her iki model düşük risk saptadı. Yaşam tarzı önerilerine devam edilmesi uygundur."
            else:
                yorum = (
                    "Modeller farklı sonuç verdi. Bu, iki klinik testin farklı biyolojik "
                    "göstergeler ölçtüğüne işaret eder (Domain Shift). "
                    "Klinik değerlendirme için bir endokrinoloji uzmanına başvurulması önerilmektedir."
                )
            st.info(yorum)

            # Sayısal karşılaştırma
            diff = abs(prob_a - prob_t)
            st.markdown(
                f'<div class="compare-box">'
                f'<strong style="color:#a0bfd8">Sayısal Karşılaştırma</strong><br>'
                f'Açlık Modeli Olasılığı: <strong style="color:#e8f4fd">%{prob_a*100:.1f}</strong> &nbsp;|&nbsp; '
                f'Tokluk Modeli Olasılığı: <strong style="color:#e8f4fd">%{prob_t*100:.1f}</strong> &nbsp;|&nbsp; '
                f'Mutlak Fark: <strong style="color:#e8f4fd">%{diff*100:.1f}</strong><br><br>'
                f'<em>İki model arasındaki fark, domain shift büyüklüğünün hasta düzeyindeki yansımasıdır.</em>'
                f'</div>',
                unsafe_allow_html=True
            )


# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("""
<div class="disclaimer">
  <strong>Yasal Uyarı:</strong> Bu uygulama yalnızca akademik ve eğitim amaçlıdır.
  Tıbbi teşhis, tedavi veya klinik karar destek aracı olarak kullanılamaz.
  Sağlık endişeleriniz için bir sağlık profesyoneline danışınız.<br><br>
  <em>Açlık Modeli: SVM (RBF Kernel) · Pima Indians Diabetes Dataset (n=768)
  &nbsp;|&nbsp; Tokluk Modeli: SVM (RBF Kernel) · Sentetik OGTT Dataset (n=800, ADA 2023 eşikleri)
  &nbsp;|&nbsp; Makine Öğrenmesi Dersi — R. Tanju Sirmen</em>
</div>
""", unsafe_allow_html=True)
