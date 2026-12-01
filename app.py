import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Configuración de la página
st.set_page_config(
    page_title="Cotizador Actuarial de Seguros Médicos",
    page_icon="🛡️",
    layout="wide",
)

# ==============================================================================
# CARGA DE MODELO Y METADATOS (CON CACHÉ PARA RENDIMIENTO)
# ==============================================================================
@st.cache_resource
def cargar_artefactos():
    modelo = joblib.load("modelo_svm_riesgo.joblib")
    with open("model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return modelo, metadata

try:
    modelo_svm, meta = cargar_artefactos()
except FileNotFoundError:
    st.error(
        "⚠️ No se encontraron los archivos 'modelo_svm_riesgo.joblib' o 'model_metadata.json'. "
        "Asegúrate de colocar 'app.py' en la misma carpeta donde exportaste los modelos."
    )
    st.stop()

# ==============================================================================
# ENCABEZADO Y BARRA LATERAL (PARÁMETROS ACTUARIALES)
# ==============================================================================
st.title("🛡️ Cotizador Actuarial de Riesgo Médico")
st.markdown(
    "Evaluación de perfil de riesgo mediante **Segmentación K-Means + Clasificación SVM** "
    "y cálculo de prima por esperanza matemática."
)
st.divider()

with st.sidebar:
    st.header("⚙️ Parámetros de Tarificación")
    st.caption("Ajusta los recargos comerciales sobre la Prima Pura:")
    
    recargo_gastos = st.slider(
        "Gastos Administrativos y Adquisición (%)", min_value=5, max_value=40, value=20
    )
    margen_utilidad = st.slider(
        "Margen de Seguridad y Utilidad (%)", min_value=5, max_value=30, value=15
    )
    
    st.divider()
    st.subheader("📊 Métricas del Modelo")
    st.write(f"**Accuracy Test (SVM):** {meta['svm']['accuracy_test']:.2%}")
    st.write(f"**Silhouette (K-Means):** {meta['kmeans']['silhouette']}")
    st.write("**Costos Base por Segmento:**")
    for nivel, costo in meta["kmeans"]["costo_promedio_por_riesgo"].items():
        st.write(f"- Riesgo {nivel}: **${costo:,.2f}**")

# ==============================================================================
# FORMULARIO DE INGRESO DE DATOS DEL PROSPECTO
# ==============================================================================
col_form, col_res = st.columns([1, 1.3], gap="large")

with col_form:
    st.subheader("👤 Datos del Prospecto")
    
    edad = st.number_input("Edad (años)", min_value=18, max_value=100, value=35, step=1)
    sexo = st.selectbox(
        "Sexo biológico",
        options=["female", "male"],
        format_func=lambda x: "Femenino" if x == "female" else "Masculino",
    )
    
    col_peso, col_alt = st.columns(2)
    with col_peso:
        peso = st.number_input("Peso (kg)", min_value=35.0, max_value=200.0, value=72.0, step=0.5)
    with col_alt:
        altura = st.number_input("Estatura (m)", min_value=1.30, max_value=2.20, value=1.70, step=0.01)
    
    # Cálculo automático de BMI
    bmi = round(peso / (altura ** 2), 2)
    estado_bmi = "Obesidad" if bmi >= 30 else ("Sobrepeso" if bmi >= 25 else "Normal")
    st.info(f"**IMC (BMI) Calculado:** {bmi} kg/m² ({estado_bmi})")
    
    fumador = st.radio(
        "¿Es fumador activo?",
        options=["no", "yes"],
        format_func=lambda x: "No fumador" if x == "no" else "Sí, fumador",
        horizontal=True,
    )
    
    hijos = st.number_input("Número de dependientes / hijos", min_value=0, max_value=10, value=0, step=1)
    
    region = st.selectbox(
        "Región geográfica",
        options=["northeast", "northwest", "southeast", "southwest"],
        format_func=lambda x: {
            "northeast": "Noreste (Northeast)",
            "northwest": "Noroeste (Northwest)",
            "southeast": "Sureste (Southeast)",
            "southwest": "Suroeste (Southwest)",
        }[x],
    )

# ==============================================================================
# CÁLCULO ACTUARIAL Y VISUALIZACIÓN DE RESULTADOS
# ==============================================================================
with col_res:
    st.subheader("📋 Resultado de la Cotización")
    
    # Construir DataFrame exactamente con las 6 columnas que espera el SVM
    datos_cliente = pd.DataFrame(
        [{
            "age": edad,
            "bmi": bmi,
            "children": hijos,
            "sex": sexo,
            "smoker": fumador,
            "region": region,
        }]
    )
    
    # Predicción de clase y vector de probabilidades
    riesgo_predicho = modelo_svm.predict(datos_cliente)[0]
    probabilidades = modelo_svm.predict_proba(datos_cliente)[0]
    clases = modelo_svm.classes_
    
    # Cálculo de Prima Pura (Esperanza Matemática)
    costos_vec = np.array([meta["kmeans"]["costo_promedio_por_riesgo"][c] for c in clases])
    prima_pura_anual = float(probabilidades @ costos_vec)
    
    # Cálculo de Prima Comercial con recargos
    factor_recargo = 1 + (recargo_gastos / 100) + (margen_utilidad / 100)
    prima_comercial_anual = prima_pura_anual * factor_recargo
    prima_comercial_mensual = prima_comercial_anual / 12
    
    # Tarjeta de alerta visual según nivel de riesgo
    if riesgo_predicho == "Bajo":
        st.success(f"### Nivel de Riesgo Asignado: **BAJO** 🟢")
    elif riesgo_predicho == "Medio":
        st.warning(f"### Nivel de Riesgo Asignado: **MEDIO** 🟡")
    else:
        st.error(f"### Nivel de Riesgo Asignado: **ALTO** 🔴")
        
    # KPIs financieros
    kpi1, kpi2, kpi3 = st.columns(3)
    kpi1.metric("Prima Pura Anual", f"${prima_pura_anual:,.2f}")
    kpi2.metric("Prima Comercial Anual", f"${prima_comercial_anual:,.2f}")
    kpi3.metric("Cuota Mensual Estimada", f"${prima_comercial_mensual:,.2f}")
    
    st.divider()
    
    # Desglose de probabilidades del modelo SVM
    st.markdown("#### Distribución de Probabilidad por Segmento")
    df_probs = pd.DataFrame({
        "Nivel de Riesgo": clases,
        "Probabilidad (%)": np.round(probabilidades * 100, 2),
        "Costo Esperado Segmento ($)": costos_vec,
    }).set_index("Nivel de Riesgo").reindex(["Bajo", "Medio", "Alto"])
    
    st.bar_chart(df_probs["Probabilidad (%)"], color="#2b5c8f")
    
    with st.expander("Ver detalle técnico del cálculo actuarial"):
        st.dataframe(df_probs.style.format({
            "Probabilidad (%)": "{:.2f}%",
            "Costo Esperado Segmento ($)": "${:,.2f}",
        }), use_container_width=True)
        st.caption(
            "Fórmula aplicada: Prima Pura = Σ [P(Riesgo_i) × Costo_Promedio(Riesgo_i)]. "
            "La Prima Comercial incorpora los porcentajes de gastos y margen configurados en el panel izquierdo."
        )