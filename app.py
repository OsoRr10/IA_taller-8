import streamlit as st
import pandas as pd
import numpy as np
import time

from groq import Groq
import tiktoken
import plotly.express as px
from sklearn.decomposition import PCA

# -------------------------
# CONFIG
# -------------------------
st.set_page_config(page_title="Taller LLM - Groq", layout="wide")

st.title("🧠 Taller LLM - Explorador Interactivo")

# API KEY (usa la tuya desde .env o directo)
client = Groq(api_key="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")

# -------------------------
# SIDEBAR
# -------------------------
st.sidebar.title("⚙️ Parámetros")

temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.3)
top_p = st.sidebar.slider("Top-P", 0.0, 1.0, 0.9)

# -------------------------
# MÓDULO 1: TOKENIZACIÓN
# -------------------------
st.header("🔹 Módulo 1: Tokenización")

text_input = st.text_area("Ingresa texto:")

if text_input:
    encoding = tiktoken.get_encoding("cl100k_base")
    tokens = encoding.encode(text_input)

    st.subheader("Tokens:")
    cols = st.columns(len(tokens))

    for i, token in enumerate(tokens):
        cols[i].write(f"{token}")

    st.write("### Métricas")
    st.write(f"Caracteres: {len(text_input)}")
    st.write(f"Tokens: {len(tokens)}")

# -------------------------
# MÓDULO 2: EMBEDDINGS
# -------------------------
st.header("🔹 Módulo 2: Embeddings (PCA)")

words_input = st.text_input("Palabras separadas por coma:", "king, man, woman, queen")

if words_input:
    words = [w.strip() for w in words_input.split(",")]

    # Embeddings simulados (porque Groq no da embeddings)
    # Puedes cambiar por HuggingFace si quieres bonus
    embeddings = np.random.rand(len(words), 50)

    pca = PCA(n_components=2)
    reduced = pca.fit_transform(embeddings)

    df = pd.DataFrame({
        "word": words,
        "x": reduced[:, 0],
        "y": reduced[:, 1]
    })

    fig = px.scatter(df, x="x", y="y", text="word", title="Embeddings 2D")
    st.plotly_chart(fig)

# -------------------------
# MÓDULO 3: GROQ (LLM)
# -------------------------
st.header("🔹 Módulo 3: Groq API")

system_prompt = st.text_input("System Prompt", "Eres un asistente útil.")
user_prompt = st.text_area("User Prompt", "Explica qué es un transformer.")

if st.button("Generar respuesta"):
    start = time.time()

    completion = client.chat.completions.create(
        model="llama3-70b-8192",  # puedes cambiar a uno más barato
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=temperature,
        top_p=top_p
    )

    end = time.time()

    response = completion.choices[0].message.content
    st.write("### Respuesta")
    st.write(response)

    # -------------------------
    # MÓDULO 4: MÉTRICAS
    # -------------------------
    st.header("📊 Métricas")

    total_time = end - start
    tokens_output = completion.usage.completion_tokens
    tokens_input = completion.usage.prompt_tokens

    st.write(f"Tiempo total: {total_time:.2f} s")
    st.write(f"Tokens entrada: {tokens_input}")
    st.write(f"Tokens salida: {tokens_output}")

    if tokens_output > 0:
        st.write(f"Time per token: {(total_time / tokens_output)*1000:.2f} ms")
        st.write(f"Throughput: {tokens_output / total_time:.2f} tokens/s")
