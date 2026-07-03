import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model

# Sayfa ayarları
st.set_page_config(
    page_title="SMS Spam Tespit Sistemi",
    page_icon="📱",
    layout="centered"
)

# Model ve vectorizer yükle (bir kez yükle, cache'le)
@st.cache_resource
def load_resources():
    model = load_model("spam_model.h5")
    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

model, vectorizer = load_resources()

# --- ARAYÜZ ---
st.title("📱 SMS Spam Tespit Sistemi")
st.markdown("**Derin Öğrenme (ANN) Tabanlı** — TF-IDF + Yapay Sinir Ağı")
st.divider()

# Örnek mesajlar
st.markdown("#### Hızlı Test İçin Örnekler:")
col1, col2 = st.columns(2)

with col1:
    if st.button("🚨 Spam Örnek 1"):
        st.session_state.sms_input = "Congratulations! You've won a FREE iPhone. Click here to claim your prize now!"
    if st.button("🚨 Spam Örnek 2"):
        st.session_state.sms_input = "URGENT: Your account has been compromised. Send your password to verify immediately."

with col2:
    if st.button("✅ Normal Örnek 1"):
        st.session_state.sms_input = "Hey, are we still meeting for lunch tomorrow at noon?"
    if st.button("✅ Normal Örnek 2"):
        st.session_state.sms_input = "Can you pick up some milk on your way home please?"

st.divider()

# Metin girişi
sms_text = st.text_area(
    "📝 SMS Metnini Girin:",
    value=st.session_state.get("sms_input", ""),
    height=120,
    placeholder="Buraya bir SMS mesajı yazın veya yapıştırın..."
)

# Tahmin butonu
if st.button("🔍 Analiz Et", type="primary", use_container_width=True):
    if sms_text.strip() == "":
        st.warning("Lütfen bir SMS metni girin.")
    else:
        # Tahmin
        X_input = vectorizer.transform([sms_text]).toarray()
        prediction = model.predict(X_input, verbose=0)[0][0]

        spam_prob = float(prediction)
        ham_prob = 1 - spam_prob

        st.divider()
        st.markdown("### 📊 Sonuç:")

        if spam_prob >= 0.5:
            st.error(f"🚨 **SPAM** — Model bu mesajın spam olduğuna karar verdi.")
        else:
            st.success(f"✅ **NORMAL (HAM)** — Model bu mesajın normal olduğuna karar verdi.")

        # Güven skorları
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("🚨 Spam İhtimali", f"%{spam_prob*100:.1f}")
        with col_b:
            st.metric("✅ Normal İhtimali", f"%{ham_prob*100:.1f}")

        st.progress(spam_prob, text="Spam skoru")

st.divider()

# Model bilgisi
with st.expander("ℹ️ Model Hakkında"):
    st.markdown("""
    | Özellik | Değer |
    |---|---|
    | **Model Tipi** | Yapay Sinir Ağı (ANN) |
    | **Vektörizasyon** | TF-IDF (3000 özellik) |
    | **Accuracy** | %96.95 |
    | **Precision** | 1.00 |
    | **Recall** | 0.77 |
    | **F1-Score** | 0.87 |
    | **Veri Seti** | SMS Spam Collection (UCI) |
    """)
