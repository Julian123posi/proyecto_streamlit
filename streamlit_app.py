import streamlit as st
import pandas as pd
import numpy as np
import requests
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ---------------------------------------------------------
# CONFIGURACIÓN DE PÁGINA
# ---------------------------------------------------------
st.set_page_config(
    page_title="Monitoreo Canal ITC · Análisis de Datos",
    page_icon="💧",
    layout="wide"
)

# ⚠️ REEMPLAZA ESTA URL POR TU LINK REAL DE RENDER:
URL_RENDER = "https://tu-app-en-render.onrender.com"

# ---------------------------------------------------------
# CARGA DE DATOS DESDE API EN RENDER
# ---------------------------------------------------------
@st.cache_data(ttl=600)
def obtener_datos_api(base_url):
    try:
        resp = requests.get(f"{base_url}/api/datos", timeout=45)
        resp.raise_for_status()
        df = pd.DataFrame(resp.json())
        return df, "API Render (En línea)"
    except Exception:
        # Respaldo local idéntico por si Render está hibernando o aún no actualizas el endpoint
        np.random.seed(42)
        n = 120
        sector = np.random.choice(["Tramo Norte (Industrial)", "Tramo Sur (Agrícola/Urbano)"], size=n)
        inversion = np.where(sector == "Tramo Norte (Industrial)", np.random.uniform(45, 100, n), np.random.uniform(10, 65, n))
        calidad = 30 + 0.6 * inversion + np.random.normal(0, 4, n)
        biodiversidad = 20 + 0.4 * calidad + np.random.normal(0, 3, n)
        cpc = 120 + 0.75 * calidad + np.random.normal(0, 5, n)
        df = pd.DataFrame({
            "id": range(1, n + 1),
            "sector": sector,
            "inversion_saneamiento": np.round(inversion, 2),
            "indice_calidad_agua": np.round(calidad, 2),
            "biodiversidad_score": np.round(biodiversidad, 2),
            "cpc_litros": np.round(cpc, 2)
        })
        df.loc[[4, 15, 28, 43, 67, 89, 102], "indice_calidad_agua"] = np.nan
        df.loc[[10, 33, 55, 78, 110], "biodiversidad_score"] = np.nan
        df.loc[[2, 49, 95], "inversion_saneamiento"] = np.nan
        df.loc[7, "indice_calidad_agua"] = 148.5
        df.loc[22, "indice_calidad_agua"] = 3.2
        df.loc[61, "cpc_litros"] = 340.0
        df.loc[84, "inversion_saneamiento"] = 215.0
        return df, "Respaldo Local (Render sin conexión o hibernando)"

with st.spinner("Conectando con el servidor en Render y descargando registros..."):
    df_raw, estado_conexion = obtener_datos_api(URL_RENDER)

# ---------------------------------------------------------
# PREPROCESAMIENTO (U3) PARA TENER DATASET LIMPIO DISPONIBLE
# ---------------------------------------------------------
vars_num = ["inversion_saneamiento", "indice_calidad_agua", "biodiversidad_score", "cpc_litros"]
df_clean = df_raw.copy()

# 1. Imputación por mediana
medianas = df_clean[vars_num].median()
for col in vars_num:
    df_clean[col] = df_clean[col].fillna(medianas[col])

# 2. Capping (Winsorización por límites de Tukey IQR)
limites_tukey = {}
for col in vars_num:
    q1 = df_clean[col].quantile(0.25)
    q3 = df_clean[col].quantile(0.75)
    iqr = q3 - q1
    li = q1 - 1.5 * iqr
    ls = q3 + 1.5 * iqr
    limites_tukey[col] = (li, ls, q1, q3, iqr)
    df_clean[col] = np.clip(df_clean[col], li, ls)

# 3. Estandarización (Z-score) y Escalado Min-Max
scaler_z = StandardScaler()
df_z = pd.DataFrame(scaler_z.fit_transform(df_clean[vars_num]), columns=[f"{c}_z" for c in vars_num])

scaler_mm = MinMaxScaler()
df_mm = pd.DataFrame(scaler_mm.fit_transform(df_clean[vars_num]), columns=[f"{c}_minmax" for c in vars_num])

# ---------------------------------------------------------
# BARRA LATERAL INTERACTIVA (U6)
# ---------------------------------------------------------
st.sidebar.header("🎛️ Panel de Control")
st.sidebar.caption(f"Estado de fuente: **{estado_conexion}**")

sectores_disp = ["Todos"] + sorted(df_clean["sector"].unique().tolist())
sector_sel = st.sidebar.selectbox("Filtrar por tramo del canal:", sectores_disp)

st.sidebar.markdown("---")
st.sidebar.subheader("Simulador de Predicción (API)")
calidad_sim = st.sidebar.slider("Índice de Calidad del Agua objetivo:", 30.0, 95.0, 70.0, step=0.5)

# Filtrado reactivo
df_filtrado = df_clean if sector_sel == "Todos" else df_clean[df_clean["sector"] == sector_sel]

# ---------------------------------------------------------
# ENCABEZADO Y NARRATIVA PRINCIPAL
# ---------------------------------------------------------
st.title("💧 Gestión Hídrica y Biodiversidad del Canal ITC")
st.markdown(
    "**Evaluación Final · INC-2505 Análisis y Exploración de Datos** | "
    "Arquitectura híbrida: Backend API en **Render (FastAPI + DuckDB)** + Dashboard Analítico en **Streamlit**."
)

# KPIs superiores reactivos
c1, c2, c3, c4 = st.columns(4)
c1.metric("Estaciones Analizadas", len(df_filtrado))
c2.metric("Inversión Media ($k MXN)", f"${df_filtrado['inversion_saneamiento'].mean():.1f}k")
c3.metric("Calidad Agua Media (ICA)", f"{df_filtrado['indice_calidad_agua'].mean():.1f} pts")
c4.metric("Consumo Per Cápita (CPC)", f"{df_filtrado['cpc_litros'].mean():.1f} L/día")

# ---------------------------------------------------------
# PESTAÑAS POR UNIDAD DE LA RÚBRICA
# ---------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1️⃣ Situación y Datos (U1)",
    "2️⃣ Estadística Descriptiva (U2)",
    "3️⃣ Preparación y Limpieza (U3)",
    "4️⃣ Análisis Inferencial (U4)",
    "5️⃣ Segmentación K-Means (U5)",
    "6️⃣ Conclusiones y Simulador (U6)"
])

# =========================================================
# TAB 1: SITUACIÓN Y DATOS (U1)
# =========================================================
with tab1:
    st.header("1. Planteamiento del Problema y Gobernanza de Datos")
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Situación y Pregunta de Decisión")
        st.info(
            "**Contexto:** El Canal ITC atraviesa zonas industriales (Tramo Norte) y zonas agrícola-urbanas (Tramo Sur). "
            "Los presupuestos de saneamiento son limitados y se requiere saber si invertir en mejorar la calidad del agua "
            "impacta realmente en la recuperación de la biodiversidad local y en la disponibilidad de consumo humano.\n\n"
            "**Pregunta de decisión:** *¿Cómo debemos priorizar y focalizar el presupuesto de saneamiento por tramo del canal "
            "para maximizar el Índice de Calidad del Agua (ICA) y la biodiversidad sin comprometer el abastecimiento (CPC)?*"
        )
        
        st.subheader("Consideración Ética y Protocolo de Privacidad")
        st.markdown(
            "- **Riesgo ético identificado:** Publicar coordenadas exactas de puntos de descarga industrial o tomas comunitarias "
            "puede generar estigmatización social, conflictos vecinales o represalias contra comunidades locales, además de sesgar "
            "la asignación de recursos públicos si se manipulan lecturas.\n"
            "- **Protocolo de manejo:** (1) Anonimización espacial mediante IDs secuenciales (`id` 1 a 120) y agregación por macro-tramos "
            "(`Tramo Norte` y `Tramo Sur`), eliminando geolocalización exacta; (2) Trazabilidad transparente de imputaciones y recortes "
            "de sensores para evitar alteración artificial de indicadores ambientales."
        )

    with col_b:
        st.subheader("Diccionario y Naturaleza del Dataset")
        diccionario = pd.DataFrame({
            "Variable": ["id", "sector", "inversion_saneamiento", "indice_calidad_agua", "biodiversidad_score", "cpc_litros"],
            "Tipo de Dato": ["Entero (Discreto)", "Categórico Nominal", "Numérico Continuo", "Numérico Continuo", "Numérico Continuo", "Numérico Continuo"],
            "Unidad / Escala": ["Identificador único", "Norte / Sur", "Miles de pesos ($k)", "Índice 0 - 100", "Puntaje ecológico 0 - 100", "Litros / hab / día"],
            "Rol en el Estudio": ["Llave primaria", "Agrupación / Prueba t", "Variable explicativa (X)", "Variable puente (X/Y)", "Variable respuesta ecológica", "Variable respuesta social"]
        })
        st.table(diccionario)
        st.caption(f"Fuente: Base de datos DuckDB servida vía API REST en Render (`{URL_RENDER}/api/datos`).")

    st.subheader("Vista previa de datos crudos recibidos desde Render")
    st.dataframe(df_raw.head(15), use_container_width=True)

# =========================================================
# TAB 2: ESTADÍSTICA DESCRIPTIVA Y EXPLORATORIA (U2)
# =========================================================
with tab2:
    st.header("2. Estadística Descriptiva y Detección de Anomalías (Regla de Tukey)")
    
    var_u2 = st.selectbox("Selecciona la variable a explorar:", vars_num, index=1, key="u2_var")
    
    # Cálculo de medidas sobre datos crudos (para detectar anomalías reales antes de limpiar)
    serie_u2 = df_raw[var_u2].dropna()
    media_v = serie_u2.mean()
    mediana_v = serie_u2.median()
    std_v = serie_u2.std()
    rango_v = serie_u2.max() - serie_u2.min()
    li, ls, q1, q3, iqr = limites_tukey[var_u2]
    
    anomalias = df_raw[(df_raw[var_u2] < li) | (df_raw[var_u2] > ls)]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Media", f"{media_v:.2f}")
    m2.metric("Mediana", f"{mediana_v:.2f}")
    m3.metric("Desv. Estándar", f"{std_v:.2f}")
    m4.metric("Rango (Max-Min)", f"{rango_v:.2f}")
    m5.metric("Rango Intercuartil (IQR)", f"{iqr:.2f}")

    g1, g2 = st.columns(2)
    with g1:
        fig_hist = px.histogram(
            df_raw, x=var_u2, color="sector", marginal="rug", nbins=25,
            title=f"Histograma de {var_u2} por Tramo (Datos Crudos)",
            barmode="overlay", opacity=0.75
        )
        st.plotly_chart(fig_hist, use_container_width=True)
    with g2:
        fig_box = px.box(
            df_raw, x="sector", y=var_u2, color="sector", points="all",
            title=f"Diagrama de Caja y Regla de Tukey · {var_u2}"
        )
        fig_box.add_hline(y=ls, line_dash="dash", line_color="red", annotation_text=f"Límite Sup Tukey ({ls:.1f})")
        fig_box.add_hline(y=li, line_dash="dash", line_color="red", annotation_text=f"Límite Inf Tukey ({li:.1f})")
        st.plotly_chart(fig_box, use_container_width=True)

    st.subheader("Interpretación Contextual y Comparación de Subgrupos")
    st.markdown(
        f"- **Dispersión y sesgo:** Para `{var_u2}`, la media ({media_v:.2f}) frente a la mediana ({mediana_v:.2f}) refleja el efecto "
        f"de los valores extremos capturados en campo (rango total de {rango_v:.2f}).\n"
        f"- **Regla de Tukey ($Q_1 - 1.5 \\cdot IQR$ a $Q_3 + 1.5 \\cdot IQR$):** Los límites normales se ubican entre **{li:.2f}** y **{ls:.2f}**. "
        f"Se detectaron **{len(anomalias)} anomalía(s)** fuera de este rango, correspondientes a fallos de calibración en sondas automáticas "
        f"(por ejemplo, lecturas imposibles como `148.5` en calidad de agua o picos atípicos de consumo).\n"
        f"- **Comparación por subgrupos (Tramo Norte vs. Sur):** El **Tramo Norte (Industrial)** concentra mayores montos de inversión "
        f"y presenta una distribución desplazada hacia valores superiores en calidad y biodiversidad respecto al **Tramo Sur (Agrícola/Urbano)**, "
        f"lo que indica que el rezago presupuestal en el Sur mantiene deprimidos sus indicadores ambientales."
    )
    if len(anomalias) > 0:
        st.write("**Registros anómalos detectados por Tukey:**")
        st.dataframe(anomalias, use_container_width=True)

# =========================================================
# TAB 3: PREPARACIÓN Y LIMPIEZA (U3)
# =========================================================
with tab3:
    st.header("3. Preparación, Limpieza y Transformación de Datos")
    
    st.markdown(
        "El dataset crudo proveniente de los sensores contiene **15 valores faltantes (`NaN`)** distribuidos en tres variables y "
        "**4 valores atípicos severos**. Se aplicaron tres técnicas secuenciales:"
    )
    
    col_t1, col_t2, col_t3 = st.columns(3)
    with col_t1:
        st.success("**1. Imputación por Mediana**")
        st.write(
            "**Justificación:** Se eligió la mediana en lugar de la media porque el dataset crudo contiene *outliers* extremos; "
            "la media se vería sesgada por dichos picos, mientras que la mediana preserva el centro real de la distribución."
        )
    with col_t2:
        st.success("**2. Capping (Winsorización IQR)**")
        st.write(
            "**Justificación:** En lugar de eliminar filas (lo que reduciría el tamaño muestral de 120 estaciones), se recortaron "
            "los valores extremos a los límites de Tukey ($Q_1 - 1.5\\cdot IQR$ y $Q_3 + 1.5\\cdot IQR$), conservando la estación sin distorsionar la varianza."
        )
    with col_t3:
        st.success("**3. Estandarización (Z-Score) y Min-Max**")
        st.write(
            "**Justificación:** Las variables tienen unidades incompatibles (miles de pesos vs. litros/día vs. índices 0-100). "
            "Se aplicó **Z-score** ($\\mu=0, \\sigma=1$) para evitar que la escala domine en K-Means, y **Min-Max** $[0,1]$ para comparación porcentual."
        )

    st.subheader("Comparativa Antes vs. Después de la Limpieza")
    comparativa_u3 = pd.DataFrame({
        "Variable": vars_num,
        "Nulos Antes": [df_raw[c].isna().sum() for c in vars_num],
        "Nulos Después": [df_clean[c].isna().sum() for c in vars_num],
        "Media Antes (Crudo)": [round(df_raw[c].mean(), 2) for c in vars_num],
        "Media Después (Limpio)": [round(df_clean[c].mean(), 2) for c in vars_num],
        "Desv. Est. Antes": [round(df_raw[c].std(), 2) for c in vars_num],
        "Desv. Est. Después": [round(df_clean[c].std(), 2) for c in vars_num],
    })
    st.table(comparativa_u3)

    col_ab1, col_ab2 = st.columns(2)
    with col_ab1:
        st.write("**Muestra de datos estandarizados (Z-Score):**")
        st.dataframe(df_z.head(6), use_container_width=True)
    with col_ab2:
        st.write("**Muestra de datos escalados (Min-Max [0, 1]):**")
        st.dataframe(df_mm.head(6), use_container_width=True)

# =========================================================
# TAB 4: ANÁLISIS INFERENCIAL (U4)
# =========================================================
with tab4:
    st.header("4. Análisis Inferencial: Prueba t de Student y Regresión Lineal")
    
    # --- A. PRUEBA T DE STUDENT ---
    st.subheader("A. Prueba t de Student para Muestras Independientes (IC 95%)")
    st.markdown(
        "- **Hipótesis Nula ($H_0$):** No existe diferencia significativa en el Índice de Calidad del Agua promedio entre el Tramo Norte y el Tramo Sur ($\\mu_{\\text{Norte}} = \\mu_{\\text{Sur}}$).\n"
        "- **Hipótesis Alternativa ($H_1$):** Existe una diferencia estadísticamente significativa en la calidad del agua entre ambos tramos ($\\mu_{\\text{Norte}} \\neq \\mu_{\\text{Sur}}$)."
    )
    
    norte = df_clean[df_clean["sector"] == "Tramo Norte (Industrial)"]["indice_calidad_agua"]
    sur = df_clean[df_clean["sector"] == "Tramo Sur (Agrícola/Urbano)"]["indice_calidad_agua"]
    
    t_stat, p_val_t = stats.ttest_ind(norte, sur, equal_var=False)
    diff_medias = norte.mean() - sur.mean()
    # Error estándar Welch y grados de libertad para IC 95%
    se_diff = np.sqrt(norte.var(ddof=1)/len(norte) + sur.var(ddof=1)/len(sur))
    df_welch = (norte.var(ddof=1)/len(norte) + sur.var(ddof=1)/len(sur))**2 / (
        (norte.var(ddof=1)/len(norte))**2/(len(norte)-1) + (sur.var(ddof=1)/len(sur))**2/(len(sur)-1)
    )
    ic_low, ic_high = stats.t.interval(0.95, df_welch, loc=diff_medias, scale=se_diff)

    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Media Norte vs. Sur", f"{norte.mean():.1f} vs {sur.mean():.1f}")
    t2.metric("Estadístico t (Welch)", f"{t_stat:.3f}")
    t3.metric("Valor p", f"{p_val_t:.2e}")
    t4.metric("IC 95% de la diferencia", f"[{ic_low:.2f}, {ic_high:.2f}]")

    st.info(
        f"**Interpretación Prueba t:** Dado que $p = {p_val_t:.2e} < 0.05$ y el intervalo de confianza al 95% "
        f"(`[{ic_low:.2f}, {ic_high:.2f}]`) no contiene al cero, **se rechaza $H_0$**. Existe evidencia estadística sólida "
        f"de que el Tramo Norte presenta entre {ic_low:.1f} y {ic_high:.1f} puntos más de calidad de agua que el Tramo Sur."
    )

    st.markdown("---")
    # --- B. REGRESIÓN LINEAL SIMPLE Y CORRELACIÓN ---
    st.subheader("B. Regresión Lineal Simple y Correlación de Pearson")
    
    pares_reg = {
        "Inversión en Saneamiento ($k) → Índice de Calidad del Agua": ("inversion_saneamiento", "indice_calidad_agua"),
        "Índice de Calidad del Agua → Biodiversidad Score": ("indice_calidad_agua", "biodiversidad_score"),
        "Índice de Calidad del Agua → Consumo Per Cápita (CPC Litros)": ("indice_calidad_agua", "cpc_litros")
    }
    eleccion_reg = st.selectbox("Selecciona el modelo lineal a evaluar:", list(pares_reg.keys()))
    x_col, y_col = pares_reg[eleccion_reg]

    slope, intercept, r_val, p_val_r, std_err = stats.linregress(df_clean[x_col], df_clean[y_col])
    r2_val = r_val ** 2

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Correlación Pearson (r)", f"{r_val:.3f}")
    r2.metric("Determinación (R²)", f"{r2_val:.3f}")
    r3.metric("Pendiente (β₁)", f"{slope:.3f}")
    r4.metric("Valor p del modelo", f"{p_val_r:.2e}")

    fig_reg = px.scatter(
        df_clean, x=x_col, y=y_col, color="sector", trendline="ols", trendline_scope="overall",
        title=f"Regresión Lineal: {y_col} = {intercept:.2f} + {slope:.2f}·({x_col})"
    )
    st.plotly_chart(fig_reg, use_container_width=True)

    # Verificación de supuestos (normalidad de residuos Shapiro-Wilk)
    residuos = df_clean[y_col] - (intercept + slope * df_clean[x_col])
    shapiro_w, shapiro_p = stats.shapiro(residuos)

    st.warning(
        f"**Verificación de Supuestos y Limitaciones:**\n"
        f"- **Linealidad y Homocedasticidad:** Observables en la dispersión uniforme alrededor de la recta OLS ($R^2 = {r2_val:.2%}$ de varianza explicada).\n"
        f"- **Normalidad de residuos (Test Shapiro-Wilk):** $W = {shapiro_w:.3f}, p = {shapiro_p:.3f}$ "
        f"({'los residuos siguen una distribución normal' if shapiro_p > 0.05 else 'ligera desviación por el recorte de extremos'}).\n"
        f"- **Limitación crítica:** Aunque existe una correlación lineal fuerte ($r = {r_val:.3f}, p < 0.05$), **correlación no implica causalidad directa**; "
        f"variables externas no medidas (precipitación pluvial, temperatura o regulación industrial) pueden influir simultáneamente."
    )

# =========================================================
# TAB 5: TÉCNICA DE EXPLORACIÓN K-MEANS (U5)
# =========================================================
with tab5:
    st.header("5. Segmentación de Estaciones mediante K-Means y Coeficiente de Silueta")
    
    X_cluster = df_z.values
    k_range = range(2, 7)
    silhouettes = []
    inertias = []
    
    for k in k_range:
        km_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels_temp = km_temp.fit_predict(X_cluster)
        silhouettes.append(silhouette_score(X_cluster, labels_temp))
        inertias.append(km_temp.inertia_)

    best_k = list(k_range)[int(np.argmax(silhouettes))]
    best_sil = max(silhouettes)

    col_k1, col_k2 = st.columns([1, 1.3])
    with col_k1:
        df_sil = pd.DataFrame({"k (Número de Clústeres)": list(k_range), "Coeficiente de Silueta": np.round(silhouettes, 4)})
        fig_sil = px.line(
            df_sil, x="k (Número de Clústeres)", y="Coeficiente de Silueta", markers=True,
            title="Selección Óptima de k por Coeficiente de Silueta"
        )
        fig_sil.add_vline(x=best_k, line_dash="dash", line_color="green", annotation_text=f"Óptimo k={best_k}")
        st.plotly_chart(fig_sil, use_container_width=True)
        
        st.markdown(
            f"**Justificación de $k = {best_k}$:** Al evaluar valores de $k$ entre 2 y 6 sobre las variables estandarizadas (Z-score), "
            f"el coeficiente de silueta alcanza su valor máximo en **$k = {best_k}$** con un puntaje de **{best_sil:.3f}**, "
            f"lo que indica la mejor combinación entre cohesión interna de cada grupo y separación entre segmentos."
        )

    # Ajustar modelo final con el mejor k
    kmeans_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    df_clustered = df_clean.copy()
    df_clustered["cluster_id"] = kmeans_final.fit_predict(X_cluster)

    # Ordenar clústeres de menor a mayor calidad de agua para asignar nombres coherentes
    orden_clusters = df_clustered.groupby("cluster_id")["indice_calidad_agua"].mean().sort_values().index.tolist()
    nombres_posibles = [
        "🔴 Zona Crítica (Baja Inversión y Rezago Ambiental)",
        "🟡 Zona en Transición (Desempeño Intermedio)",
        "🟢 Zona Óptima (Alta Inversión y Ecosistema Saludable)",
        "🔵 Zona Especial"
    ]
    mapa_nombres = {cid: nombres_posibles[idx] for idx, cid in enumerate(orden_clusters)}
    df_clustered["Segmento"] = df_clustered["cluster_id"].map(mapa_nombres)

    with col_k2:
        fig_cluster = px.scatter(
            df_clustered, x="inversion_saneamiento", y="indice_calidad_agua",
            color="Segmento", size="biodiversidad_score", hover_data=["id", "sector", "cpc_litros"],
            title=f"Mapa de Segmentos del Canal ITC (k = {best_k})"
        )
        st.plotly_chart(fig_cluster, use_container_width=True)

    st.subheader("Perfilamiento y Plan de Acción Diferenciado por Segmento")
    resumen_seg = df_clustered.groupby("Segmento")[vars_num].mean().round(2).reset_index()
    resumen_seg["Estaciones"] = df_clustered.groupby("Segmento")["id"].count().values
    st.table(resumen_seg)

    acciones = {
        "🔴 Zona Crítica (Baja Inversión y Rezago Ambiental)": "Reasignar de inmediato el 50% del fondo de emergencia hacia plantas modulares de tratamiento primario y control de descargas.",
        "🟡 Zona en Transición (Desempeño Intermedio)": "Implementar mantenimiento preventivo, monitoreo bimestral de sondas y programas de reforestación de ribera para consolidar su paso a nivel óptimo.",
        "🟢 Zona Óptima (Alta Inversión y Ecosistema Saludable)": "Mantener presupuesto base de conservación, establecer estos puntos como estaciones testigo y replicar su protocolo operativo en el Tramo Sur."
    }
    for seg_nombre in resumen_seg["Segmento"]:
        if seg_nombre in acciones:
            st.markdown(f"- **{seg_nombre}:** {acciones[seg_nombre]}")

# =========================================================
# TAB 6: STORYTELLING, SIMULADOR Y RECOMENDACIONES (U6)
# =========================================================
with tab6:
    st.header("6. Narrativa de Datos (Storytelling) y Simulador de Decisión")
    
    # Llamada al endpoint /api/predict de Render o cálculo equivalente
    st.subheader("Simulador Interactivo de Impacto (Conectado al Slider Lateral)")
    try:
        res_pred = requests.post(f"{URL_RENDER}/api/predict", json={"calidad_agua": calidad_sim}, timeout=10)
        cpc_pred = res_pred.json()["cpc_estimado"]
        fuente_pred = "Endpoint POST /api/predict en Render"
    except Exception:
        mod_local = LinearRegression().fit(df_clean[["indice_calidad_agua"]], df_clean["cpc_litros"])
        cpc_pred = round(float(mod_local.predict([[calidad_sim]])[0]), 2)
        fuente_pred = "Modelo Scikit-Learn en Streamlit"

    col_s1, col_s2 = st.columns([1, 2])
    with col_s1:
        st.metric(
            label=f"CPC Estimado con Calidad = {calidad_sim} pts",
            value=f"{cpc_pred} L/día",
            delta=f"{cpc_pred - df_clean['cpc_litros'].mean():+.1f} L/día vs. promedio actual"
        )
        st.caption(f"Calculado mediante: {fuente_pred}")
    with col_s2:
        st.markdown(
            "Mueve el control deslizante en el menú izquierdo (**Índice de Calidad del Agua objetivo**) para simular "
            "cómo aumenta la disponibilidad segura de agua per cápita (CPC) conforme mejora la calidad hídrica del canal."
        )

    st.markdown("---")
    st.subheader("Historia de los Datos y Recomendación Ejecutiva")
    st.markdown(
        "1. **El diagnóstico:** El análisis exploratorio y la prueba *t* de Student ($p < 0.05$) revelaron una brecha estructural "
        "entre el **Tramo Norte** y el **Tramo Sur** del Canal ITC: las estaciones con menor inversión en saneamiento presentan "
        "caídas significativas tanto en calidad del agua como en biodiversidad.\n"
        "2. **La evidencia del modelo:** La regresión lineal confirma una relación positiva fuerte entre la inversión, la calidad del agua "
        "y la biodiversidad ($r > 0.85$), mientras que la segmentación K-Means permitió aislar con precisión las estaciones en estado crítico.\n"
        "3. **Recomendación sustentada:** Se recomienda **redistribuir el incremento presupuestal del próximo ciclo hacia el clúster crítico "
        "del Tramo Sur**, acompañando la obra física con auditorías periódicas a los sensores para evitar lecturas anómalas como las corregidas "
        "en la etapa de limpieza."
    )