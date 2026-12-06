"""EmotionLens: aplicação web (Streamlit) para classificar expressões faciais.

Arrancar:  streamlit run app.py
Precisa de modelo_final.keras e classes.json na mesma pasta (gerados pelo main.py).
"""
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import streamlit as st
import tensorflow as tf

PASTA = Path(__file__).resolve().parent
PT = {
    "angry": "Raiva", "disgust": "Nojo", "fear": "Medo", "happy": "Felicidade",
    "neutral": "Neutro", "sad": "Tristeza", "surprise": "Surpresa",
}

st.set_page_config(page_title="EmotionLens", page_icon="🎭", layout="centered")
st.title("EmotionLens — Reconhecimento de Expressões Faciais")
st.caption(
    "O modelo foi treinado com rostos recortados em tons de cinzento (FER-2013). "
    "Usa fotografias de frente, com boa luz e a cara bem visível."
)


@st.cache_resource
def carregar_modelo():
  return tf.keras.models.load_model(PASTA / "modelo_final.keras", compile=False)


@st.cache_data
def carregar_classes():
  cfg = json.loads((PASTA / "classes.json").read_text(encoding="utf-8"))
  return cfg["classes"], cfg["img_size"]


def classificar(img):
  """Mesmo pré-processamento do treino: cinzento -> 3 canais, 128x128."""
  classes, tamanho = carregar_classes()
  img = ImageOps.exif_transpose(img).convert("L").convert("RGB")
  img = img.resize((tamanho, tamanho), Image.BILINEAR)
  x = np.asarray(img, dtype=np.float32)[None]  # valores 0-255
  probs = tf.nn.softmax(carregar_modelo()(x, training=False)[0]).numpy()
  top = int(np.argmax(probs))
  return classes[top], float(probs[top]), dict(zip(classes, map(float, probs)))


def rotulo(classe):
  return f"{PT[classe]} ({classe})" if classe in PT else classe


def mostrar_imagem(img):
  try:
    st.image(img, caption="Imagem submetida", width="stretch")
  except TypeError:  # versões antigas do Streamlit
    st.image(img, caption="Imagem submetida", use_container_width=True)


# ---------------- Interface ----------------
if not (PASTA / "modelo_final.keras").exists():
  st.error("Falta o modelo_final.keras na pasta da app. Corre primeiro o main.py.")
  st.stop()

origem = st.radio(
    "Origem da imagem:", ["Carregar ficheiro", "Capturar pela câmara"],
    horizontal=True,
)
if origem == "Carregar ficheiro":
  entrada = st.file_uploader(
      "Carrega uma imagem (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"]
  )
else:
  entrada = st.camera_input("Tira uma fotografia")

if entrada is not None:
  try:
    imagem = Image.open(io.BytesIO(entrada.getvalue()))
    mostrar_imagem(ImageOps.exif_transpose(imagem).convert("RGB"))
  except Exception:
    st.error("Não foi possível abrir a imagem.")
    st.stop()

  with st.spinner("A classificar..."):
    emocao, confianca, scores = classificar(imagem)

  st.subheader(f"Emoção prevista: {rotulo(emocao)}")
  st.write(f"Confiança: **{confianca * 100:.1f}%**")
  st.markdown("### Probabilidades por classe")
  for classe, p in sorted(scores.items(), key=lambda kv: kv[1], reverse=True):
    st.progress(min(max(p, 0.0), 1.0), text=f"{rotulo(classe)}: {p * 100:.1f}%")
