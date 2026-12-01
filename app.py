"""AgroColombia | Dashboard EDA de datos agrícolas sintéticos."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="AgroColombia | EDA", page_icon="🌱", layout="wide")

CULTIVOS = {
    "Café": (1.3, 20, 1900, 5.5), "Arroz": (5.4, 27, 1700, 6.0),
    "Maíz": (4.0, 25, 1300, 6.3), "Papa": (23.0, 14, 1000, 5.8),
    "Plátano": (11.0, 26, 2200, 6.0), "Yuca": (12.0, 27, 1500, 5.8),
    "Cacao": (0.8, 26, 2100, 6.0), "Aguacate": (9.0, 20, 1600, 6.2),
    "Caña de azúcar": (80.0, 26, 1400, 6.5), "Fríjol": (1.6, 21, 1100, 6.3),
}
DEPARTAMENTOS = {
    "Antioquia": ["Café", "Plátano", "Cacao", "Aguacate", "Fríjol", "Maíz"],
    "Cundinamarca": ["Papa", "Maíz", "Fríjol", "Café", "Aguacate"],
    "Boyacá": ["Papa", "Maíz", "Fríjol", "Café"],
    "Tolima": ["Arroz", "Café", "Maíz", "Aguacate", "Cacao"],
    "Huila": ["Café", "Arroz", "Cacao", "Fríjol", "Maíz"],
    "Valle del Cauca": ["Caña de azúcar", "Maíz", "Café", "Plátano", "Aguacate"],
    "Meta": ["Arroz", "Maíz", "Yuca", "Plátano", "Cacao"],
    "Córdoba": ["Maíz", "Yuca", "Arroz", "Plátano", "Cacao"],
    "Santander": ["Cacao", "Café", "Yuca", "Maíz", "Fríjol"],
    "Nariño": ["Papa", "Café", "Fríjol", "Maíz", "Cacao"],
    "Cauca": ["Café", "Caña de azúcar", "Papa", "Plátano", "Yuca"],
    "Magdalena": ["Plátano", "Yuca", "Maíz", "Cacao", "Café"],
}
LABELS = {
    "id_muestra": "ID de muestra", "departamento": "Departamento", "cultivo": "Cultivo",
    "anio": "Año", "area_ha": "Área (ha)", "produccion_t": "Producción (t)",
    "rendimiento_t_ha": "Rendimiento (t/ha)", "temperatura_c": "Temperatura (°C)",
    "precipitacion_mm": "Precipitación anual (mm)", "ph_suelo": "pH del suelo",
}
NUMERICAS = ["area_ha", "produccion_t", "rendimiento_t_ha", "temperatura_c", "precipitacion_mm", "ph_suelo"]

@st.cache_data
def generar_datos(semilla=42, n=1000):
    rng = np.random.default_rng(semilla)
    deptos = rng.choice(list(DEPARTAMENTOS), n)
    cultivos = [rng.choice(DEPARTAMENTOS[d]) for d in deptos]
    parametros = np.array([CULTIVOS[c] for c in cultivos])
    base, temp_ref, lluvia_ref, ph_ref = parametros.T
    area = np.round(np.clip(rng.lognormal(2.1, 1.0, n), 0.2, 180), 2)
    temp = np.round(np.clip(rng.normal(temp_ref, 2.2), 8, 35), 1)
    lluvia = np.round(np.clip(rng.normal(lluvia_ref, 380), 350, 4000), 0).astype(int)
    ph = np.round(np.clip(rng.normal(ph_ref, .55), 4.2, 8.0), 2)
    # Relación hipotética: penalización por desviación de condiciones de referencia.
    factor = np.exp(-0.025 * np.abs(temp-temp_ref) - 0.00012 * np.abs(lluvia-lluvia_ref) - 0.09 * np.abs(ph-ph_ref))
    rendimiento = np.round(np.maximum(0.1, base * factor * rng.lognormal(0, .20, n)), 2)
    produccion = np.round(area * rendimiento, 2)
    return pd.DataFrame({
        "id_muestra": [f"COL-{i:04d}" for i in range(1, n+1)],
        "departamento": deptos, "cultivo": cultivos, "anio": rng.integers(2020, 2027, n),
        "area_ha": area, "produccion_t": produccion, "rendimiento_t_ha": rendimiento,
        "temperatura_c": temp, "precipitacion_mm": lluvia, "ph_suelo": ph,
    })


def mostrar(fig, key):
    fig.update_layout(margin=dict(l=10, r=10, t=55, b=10), legend_title_text="")
    st.plotly_chart(fig, use_container_width=True, key=key)


def main():
    st.title("🌱 AgroColombia | Explorador de cultivos")
    st.caption("Dashboard interactivo · Análisis exploratorio de datos (EDA) · 2020–2026")
    st.info("Datos 100 % sintéticos con fines educativos. Cada fila representa un registro agrícola simulado; no corresponde a cifras oficiales ni a predios reales.")

    with st.sidebar:
        st.header("Configuración y filtros")
        if "semilla" not in st.session_state:
            st.session_state.semilla = 42
        if st.button("Generar nueva base aleatoria", use_container_width=True):
            st.session_state.semilla = int(np.random.default_rng().integers(0, 2**31-1))
        st.number_input("Semilla de generación", min_value=0, max_value=2**31-1, key="semilla", step=1)
        df = generar_datos(int(st.session_state.semilla))
        deptos = st.multiselect("Departamentos (vacío = todos)", sorted(DEPARTAMENTOS))
        cultivos = st.multiselect("Cultivos (vacío = todos)", sorted(CULTIVOS))
        anios = st.slider("Periodo", 2020, 2026, (2020, 2026))
        st.caption("La base original siempre conserva 1.000 filas y 10 columnas. Los filtros solo cambian la vista.")

    f = df[df.anio.between(*anios)]
    if deptos:
        f = f[f.departamento.isin(deptos)]
    if cultivos:
        f = f[f.cultivo.isin(cultivos)]
    if f.empty:
        st.warning("No hay registros para esta combinación. Modifica los filtros.")
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Muestras visibles", f"{len(f):,} / 1.000")
    c2.metric("Columnas", str(df.shape[1]))
    c3.metric("Área total (ha)", f"{f.area_ha.sum():,.1f}")
    c4.metric("Producción total (t)", f"{f.produccion_t.sum():,.1f}")
    c5.metric("Rendimiento global (t/ha)", f"{f.produccion_t.sum()/f.area_ha.sum():.2f}")
    st.caption("Rendimiento global = producción total / área total. Comparar rendimientos entre especies requiere cautela.")

    resumen, distribuciones, relaciones, calidad, datos = st.tabs(["Panorama agrícola", "Distribuciones", "Correlaciones", "Estadística y calidad", "Base de datos"])
    with resumen:
        a, b = st.columns(2)
        with a:
            g = f.groupby("cultivo", as_index=False).agg(produccion_t=("produccion_t", "sum")).sort_values("produccion_t")
            mostrar(px.bar(g, x="produccion_t", y="cultivo", orientation="h", color="cultivo", labels=LABELS, title="Producción total por cultivo", color_discrete_sequence=px.colors.qualitative.Safe), "produccion_cultivo")
        with b:
            g = f.groupby("departamento", as_index=False).agg(area_ha=("area_ha", "sum")).sort_values("area_ha")
            mostrar(px.bar(g, x="area_ha", y="departamento", orientation="h", labels=LABELS, title="Área por departamento", color_discrete_sequence=["#27866a"]), "area_depto")
        g = f.groupby(["anio", "cultivo"], as_index=False).produccion_t.sum().sort_values("anio")
        mostrar(px.line(g, x="anio", y="produccion_t", color="cultivo", markers=True, labels=LABELS, title="Producción simulada por año y cultivo"), "serie_anual")
        st.caption("Las variaciones anuales dependen de la simulación y del número de registros por año; no representan tendencias históricas reales.")
        g = f.groupby("cultivo", as_index=False).agg(area_ha=("area_ha", "sum"), produccion_t=("produccion_t", "sum"), muestras=("id_muestra", "count"))
        g["rendimiento_t_ha"] = g.produccion_t / g.area_ha
        st.subheader("Resumen por cultivo")
        st.dataframe(g.rename(columns=LABELS).round(2), hide_index=True, use_container_width=True)

    with distribuciones:
        variable = st.selectbox("Variable numérica", NUMERICAS, format_func=LABELS.get, key="dist")
        a, b = st.columns(2)
        with a:
            mostrar(px.histogram(f, x=variable, nbins=30, marginal="rug", labels=LABELS, title=f"Distribución de {LABELS[variable]}", color_discrete_sequence=["#27866a"]), "histograma")
        with b:
            mostrar(px.box(f, x="cultivo", y=variable, color="cultivo", points="outliers", labels=LABELS, title="Variabilidad por cultivo"), "boxplot")
        st.caption("El diagrama de caja muestra mediana, cuartiles y valores atípicos según la regla habitual de 1,5 veces el rango intercuartílico.")

    with relaciones:
        metodo = st.radio("Método de correlación", ["Pearson", "Spearman"], horizontal=True)
        corr = f[NUMERICAS].corr(method=metodo.lower()).rename(index=LABELS, columns=LABELS)
        if len(f) < 2:
            st.warning("Se requieren al menos dos registros para estimar correlaciones.")
        else:
            mostrar(px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r", aspect="auto", title=f"Matriz de correlación — {metodo}"), "correlacion")
        a, b = st.columns(2)
        with a:
            x = st.selectbox("Eje X", NUMERICAS, index=3, format_func=LABELS.get, key="scatter_x")
        with b:
            y = st.selectbox("Eje Y", NUMERICAS, index=2, format_func=LABELS.get, key="scatter_y")
        mostrar(px.scatter(f, x=x, y=y, color="cultivo", hover_data=["departamento", "anio", "id_muestra"], opacity=.7, labels=LABELS, title="Relación entre variables"), "dispersion")
        st.caption("Correlación no implica causalidad. La producción se calcula a partir del área y el rendimiento; sus relaciones son parcialmente matemáticas. Las demás asociaciones reflejan los supuestos del generador.")

    with calidad:
        st.subheader("Estadística descriptiva")
        stats = f[NUMERICAS].describe().T.rename(index=LABELS, columns={"count":"N", "mean":"Media", "std":"Desv. estándar", "min":"Mínimo", "25%":"Q1", "50%":"Mediana", "75%":"Q3", "max":"Máximo"})
        st.dataframe(stats.round(2), use_container_width=True)
        st.subheader("Calidad de datos")
        a, b, c = st.columns(3)
        a.metric("Valores faltantes", int(f.isna().sum().sum()))
        b.metric("Filas duplicadas", int(f.duplicated().sum()))
        c.metric("IDs únicos", int(f.id_muestra.nunique()))
        q = pd.DataFrame({"Variable": [LABELS[c] for c in f.columns], "Tipo": f.dtypes.astype(str).values, "Nulos": f.isna().sum().values, "Valores únicos": f.nunique().values})
        st.dataframe(q, hide_index=True, use_container_width=True)
        st.caption("La base se genera sin valores faltantes y con identificadores únicos por diseño.")

    with datos:
        st.subheader(f"Registros visibles: {len(f):,} de {len(df):,}")
        st.dataframe(f.rename(columns=LABELS), hide_index=True, use_container_width=True)
        a, b = st.columns(2)
        with a:
            st.download_button("Descargar CSV filtrado", f.to_csv(index=False).encode("utf-8-sig"), "cultivos_filtrados.csv", "text/csv", key="csv_filtrado")
        with b:
            st.download_button("Descargar CSV completo (1.000 filas)", df.to_csv(index=False).encode("utf-8-sig"), "cultivos_colombia_1000.csv", "text/csv", key="csv_completo")
        st.subheader("Diccionario de datos")
        st.dataframe(pd.DataFrame({"Columna": list(LABELS), "Descripción / unidad": list(LABELS.values())}), hide_index=True, use_container_width=True)

    st.divider()
    st.caption("AgroColombia · Simulación reproducible mediante semilla aleatoria · Sin fuentes externas ni credenciales")

if __name__ == "__main__":
    main()
