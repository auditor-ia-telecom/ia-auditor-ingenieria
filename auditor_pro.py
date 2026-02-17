import streamlit as st
import os
import tempfile
import pandas as pd
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import io
import base64

# 1. CONFIGURACIÓN E INTERFAZ
st.set_page_config(page_title="Auditor Troncales 2026", layout="wide", page_icon="📡")
st.title("📡 Auditor de Ingeniería Pro + Visión")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_history_txt" not in st.session_state:
    st.session_state.chat_history_txt = ""

with st.sidebar:
    st.header("🔑 Configuración")
    api_key = st.text_input("Ingresá tu Groq API Key", type="password")
    
    st.markdown("---")
    if st.button("🗑️ Limpiar Historial"):
        st.session_state.messages = []
        st.session_state.chat_history_txt = ""
        if "index_ok" in st.session_state: del st.session_state.index_ok
        st.rerun()
    
    if st.session_state.chat_history_txt:
        st.download_button(
            label="📥 Descargar Informe (TXT)",
            data=st.session_state.chat_history_txt,
            file_name="auditoria_reporte.txt",
            mime="text/plain",
            use_container_width=True
        )

# 2. MOTOR DE IA Y PROCESAMIENTO
@st.cache_resource
def cargar_modelo():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = cargar_modelo()

def encode_image(image_file):
    return base64.b64encode(image_file.getvalue()).decode('utf-8')

def procesar_archivos(archivos):
    textos_con_origen = []
    for archivo in archivos:
        if archivo.name.lower().endswith('.pdf'):
            reader = PdfReader(archivo)
            for i, page in enumerate(reader.pages):
                texto = page.extract_text()
                if texto:
                    textos_con_origen.append(f"ARCHIVO: {archivo.name} | PÁG: {i+1} | CONTENIDO: {texto}")
        else:
            textos_con_origen.append(f"ARCHIVO_IMAGEN: {archivo.name} | Pendiente de visión.")
    
    txt_only = [t for t in textos_con_origen if "ARCHIVO_IMAGEN" not in t]
    if txt_only:
        embeddings = model.encode(txt_only)
        index = faiss.IndexFlatL2(embeddings.shape[1])
        index.add(np.array(embeddings).astype('float32'))
        return textos_con_origen, index, txt_only
    return textos_con_origen, None, []

# 3. CARGA DE ARCHIVOS
archivos = st.file_uploader("Subí Planos (PDF/JPG) y Normas (PDF)", 
                            type=["pdf", "jpg", "png", "jpeg"], 
                            accept_multiple_files=True)

if archivos and api_key:
    if "index_ok" not in st.session_state:
        with st.status("Indexando ingeniería..."):
            st.session_state.textos, st.session_state.index, st.session_state.txt_only = procesar_archivos(archivos)
            st.session_state.index_ok = True

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if pregunta := st.chat_input("Analizá este plano..."):
        st.session_state.messages.append({"role": "user", "content": pregunta})
        with st.chat_message("user"):
            st.markdown(pregunta)
        
        contexto_texto = "No hay contexto de texto disponible."
        if st.session_state.index is not None:
            pregunta_vec = model.encode([pregunta])
            _, I = st.session_state.index.search(np.array(pregunta_vec).astype('float32'), k=20)
            contexto_texto = "\n\n".join([st.session_state.txt_only[int(i)] for i in I.flatten() if i != -1])

        client = Groq(api_key=api_key)
        
        # BUSCAR SI HAY IMÁGENES PARA ESTA CONSULTA
        imagen_a_enviar = None
        for a in archivos:
            if a.name.lower().endswith(('.png', '.jpg', '.jpeg')):
                imagen_a_enviar = a # Usamos la última imagen encontrada
        
        # PROMPT DEL SISTEMA UNIFICADO (Aquí está el corazón del Auditor)
        PROMPT_SISTEMA_GLOBAL = f"""
        ACTÚA COMO UN INGENIERO SENIOR DE AUDITORÍA TÉCNICA (MODO 2026).
        
        REGLAS DE ORO:
        1. ANALIZA ESTRICTAMENTE EL CONTEXTO PROPORCIONADO.
        2. SI HAY UNA IMAGEN ADJUNTA, ES TU DEBER ANALIZARLA. NO DIGAS QUE NO TIENES ACCESO.
        3. SI LA INFO NO ESTÁ, DI 'NO ESPECIFICADO'. PROHIBIDO INVENTAR ANTENAS O ROUTERS.
        4. CITA EL NOMBRE DEL ARCHIVO (EJ: CMTIC01 O LA FOTO).
        
        CONTEXTO DE TEXTO EXTRAÍDO:
        {contexto_texto}
        """

        if imagen_a_enviar:
            modelo_a_usar = "meta-llama/llama-4-scout-17b-16e-instruct"
            base64_img = encode_image(imagen_a_enviar)
            mensajes = [
                {"role": "system", "content": PROMPT_SISTEMA_GLOBAL},
                {"role": "user", "content": [
                    {"type": "text", "text": pregunta},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_img}"}}
                ]}
            ]
        else:
            modelo_a_usar = "llama-3.3-70b-versatile"
            mensajes = [
                {"role": "system", "content": PROMPT_SISTEMA_GLOBAL},
                {"role": "user", "content": pregunta}
            ]

        with st.spinner("Ingeniero Senior procesando..."):
            response = client.chat.completions.create(model=modelo_a_usar, messages=mensajes, temperature=0.2)
            respuesta_ia = response.choices[0].message.content

        st.session_state.messages.append({"role": "assistant", "content": respuesta_ia})
        st.session_state.chat_history_txt += f"\nU: {pregunta}\nA: {respuesta_ia}\n"

        with st.chat_message("assistant"):
            st.markdown(respuesta_ia)
            if "|" in respuesta_ia:
                try:
                    lineas = [l.strip() for l in respuesta_ia.split('\n') if '|' in l]
                    df = pd.read_csv(io.StringIO('\n'.join(lineas)), sep="|", skipinitialspace=True).dropna(axis=1, how='all')
                    st.download_button(label="📥 Descargar CSV", data=df.to_csv(index=False).encode('utf-8-sig'), file_name="computo.csv", mime="text/csv")
                except: st.caption("💡 Copiá la tabla para Excel.")
else:
    if not api_key: st.warning("🔑 Ingresá tu API Key.")
    if not archivos: st.info("📂 Subí PDFs o Fotos de planos para auditar.")

