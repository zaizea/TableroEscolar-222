"""Tablero de cine con la API de TMDB (The Movie Database).

El token NO va en este archivo: vive en .streamlit/secrets.toml (en tu equipo)
o en la sección Secrets de Streamlit Cloud (publicado).
"""
import os

import numpy as np
import pandas as pd
import requests
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Cine: qué se aplaude y qué no", layout="wide")

# Paleta del curso
GRIS = "#B9C3D1"
AZUL = "#1C4C9A"
NARANJA = "#E69F00"
TEXTO = "#3A4452"

BASE = "https://api.themoviedb.org/3"
PAGINAS = 20  # 20 por página -> 400 películas antes de limpiar


class ErrorApi(Exception):
    """Falla de la API con un mensaje listo para mostrarse al usuario."""


def leer_token():
    """Busca el token en st.secrets y, si no está, en una variable de entorno."""
    try:
        return st.secrets["tmdb_token"]
    except Exception:
        return os.environ.get("TMDB_TOKEN")


@st.cache_data(ttl=3600, show_spinner=False)
def consultar(token, paginas=PAGINAS):
    """Pide a TMDB las películas con más votos y devuelve un DataFrame limpio.

    Va con caché: mover un control no vuelve a llamar a la API.
    """
    cab = {"Authorization": f"Bearer {token}", "accept": "application/json"}
    try:
        g = requests.get(f"{BASE}/genre/movie/list", headers=cab,
                         params={"language": "es-MX"}, timeout=15)
        g.raise_for_status()
        generos = {x["id"]: x["name"] for x in g.json()["genres"]}

        filas = []
        for p in range(1, paginas + 1):
            r = requests.get(
                f"{BASE}/discover/movie", headers=cab, timeout=15,
                params={"language": "es-MX", "sort_by": "vote_count.desc",
                        "include_adult": "false", "vote_count.gte": 200,
                        "page": p},
            )
            r.raise_for_status()
            filas += r.json().get("results", [])
    except requests.exceptions.HTTPError as e:
        codigo = e.response.status_code if e.response is not None else "?"
        if codigo == 401:
            raise ErrorApi("TMDB rechazó el token (error 401). Revisa que sea "
                           "el 'API Read Access Token' y que esté completo.")
        if codigo == 429:
            raise ErrorApi("TMDB pidió esperar (error 429, demasiadas "
                           "peticiones). Intenta de nuevo en un minuto.")
        raise ErrorApi(f"TMDB respondió con el error {codigo}.")
    except requests.exceptions.RequestException:
        raise ErrorApi("No se pudo conectar con TMDB. Revisa tu internet "
                       "e intenta de nuevo.")
    except (KeyError, ValueError):
        raise ErrorApi("TMDB respondió algo que no se pudo leer.")

    df = pd.DataFrame(filas)
    cols = ["title", "release_date", "vote_average", "vote_count",
            "popularity", "genre_ids"]
    if df.empty or any(c not in df.columns for c in cols):
        raise ErrorApi("TMDB no devolvió películas con el formato esperado.")
    df = df[cols].copy()

    # Limpieza
    df["fecha"] = pd.to_datetime(df["release_date"], errors="coerce")
    for c in ["vote_average", "vote_count", "popularity"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["genero"] = df["genre_ids"].apply(
        lambda ids: generos.get(ids[0]) if isinstance(ids, list) and ids else None)
    df = df.dropna(subset=["fecha", "vote_average", "vote_count", "genero"])
    df = df[(df["vote_count"] > 0) & (df["vote_average"] > 0)]
    df = df.drop_duplicates(subset=["title", "fecha"])
    df["anio"] = df["fecha"].dt.year
    df["decada"] = (df["anio"] // 10) * 10

    # Agrupa los géneros poco frecuentes para quedarse con máximo 11 grupos
    top = df["genero"].value_counts().head(10).index
    df["genero"] = df["genero"].where(df["genero"].isin(top), "Otros")
    return df.drop(columns=["genre_ids", "release_date"]).reset_index(drop=True)


def preparar_eje(ax):
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color(GRIS)
    ax.tick_params(colors=TEXTO, labelsize=9)
    ax.xaxis.label.set_color(TEXTO)
    ax.yaxis.label.set_color(TEXTO)


def titulo(ax, texto):
    ax.set_title(texto, loc="left", fontsize=11, fontweight="bold",
                 color=TEXTO, wrap=True)


# ---------------------------------------------------------------- Encabezado
st.title("Cine: qué se aplaude y qué no")
st.caption("Las películas más votadas de TMDB. Mueve los controles de la "
           "barra lateral y todo el tablero se actualiza.")

# -------------------------------------------------------------------- Token
token = leer_token()
if not token:
    st.error("Falta el token de TMDB. En tu equipo ponlo en "
             ".streamlit/secrets.toml (tmdb_token = \"...\"); en Streamlit "
             "Cloud, en Settings > Secrets.")
    st.stop()

# -------------------------------------------------------------------- Datos
try:
    with st.spinner("Consultando TMDB..."):
        datos = consultar(token)
except ErrorApi as e:
    st.error(str(e))
    st.stop()

if len(datos) < 50:
    st.warning("La API devolvió muy pocos datos para analizar.")
    st.stop()

# ------------------------------------------------------------ Barra lateral
st.sidebar.header("Controles")
anio_min, anio_max = int(datos["anio"].min()), int(datos["anio"].max())
rango = st.sidebar.slider("Años de estreno", anio_min, anio_max,
                          (anio_min, anio_max))
generos_disp = sorted(datos["genero"].unique())
elegidos = st.sidebar.multiselect("Géneros", generos_disp,
                                  default=generos_disp)
min_votos = st.sidebar.slider("Votos mínimos", 200, 20000, 200, step=200)

df = datos[(datos["anio"].between(rango[0], rango[1]))
           & (datos["genero"].isin(elegidos))
           & (datos["vote_count"] >= min_votos)]

if df.empty:
    st.warning("Con estos filtros no quedó ninguna película. "
               "Amplía el rango de años, elige más géneros o baja los "
               "votos mínimos.")
    st.stop()

# -------------------------------------------------------------- Indicadores
por_genero = df.groupby("genero")["vote_average"].agg(["mean", "count"])
por_genero_ok = por_genero[por_genero["count"] >= 3]
mas_votada = df.loc[df["vote_count"].idxmax()]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Películas en pantalla", f"{len(df):,}")
c2.metric("Calificación promedio", f"{df['vote_average'].mean():.2f} / 10")
if len(por_genero_ok):
    mejor = por_genero_ok["mean"].idxmax()
    c3.metric("Género mejor calificado", mejor,
              f"{por_genero_ok['mean'].max():.2f} / 10", delta_color="off")
else:
    c3.metric("Género mejor calificado", "Sin datos suficientes")
c4.metric("Película más votada", str(mas_votada["title"])[:28],
          f"{int(mas_votada['vote_count']):,} votos", delta_color="off")

st.divider()
izq, der = st.columns(2)

# ----------------------------------------------- 1. Distribución (histograma)
with izq:
    q25, med, q75 = df["vote_average"].quantile([0.25, 0.5, 0.75])
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.hist(df["vote_average"], bins=20, color=GRIS, edgecolor="white")
    ax.axvline(med, color=AZUL, lw=2)
    ax.text(med, ax.get_ylim()[1] * 0.95, f" mediana {med:.1f}", color=AZUL,
            va="top", fontsize=9)
    titulo(ax, f"La mitad de las películas saca entre {q25:.1f} y {q75:.1f} "
               f"de calificación")
    ax.set_xlabel("Calificación promedio de los usuarios (0 a 10)")
    ax.set_ylabel("Número de películas")
    preparar_eje(ax)
    st.pyplot(fig)
    plt.close(fig)
    peor = df.loc[df["vote_average"].idxmin()]
    st.caption(f"Caso extremo más bajo: {peor['title']} "
               f"({peor['vote_average']:.1f}).")

# ------------------------------------------ 2. Comparación (puntos por grupo)
with der:
    if len(por_genero_ok) >= 2:
        g = por_genero_ok.sort_values("mean")
        colores = [GRIS] * len(g)
        colores[-1] = AZUL
        colores[0] = NARANJA
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.hlines(g.index, g["mean"].min() - 0.3, g["mean"], color=GRIS, lw=1.5)
        ax.scatter(g["mean"], g.index, c=colores, s=70, zorder=3)
        titulo(ax, f"{g.index[-1]} es el género mejor calificado "
                   f"({g['mean'].iloc[-1]:.2f}) y {g.index[0]} el peor "
                   f"({g['mean'].iloc[0]:.2f})")
        ax.set_xlabel("Calificación promedio (0 a 10)")
        ax.set_ylabel("Género (primer género de cada película)")
        ax.set_xlim(g["mean"].min() - 0.3, g["mean"].max() + 0.3)
        preparar_eje(ax)
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Para comparar géneros hacen falta al menos dos con 3 "
                "películas cada uno. Amplía los filtros.")

izq2, der2 = st.columns(2)

# ---------------------------------------------- 3. Relación (dispersión)
with izq2:
    if len(df) >= 5 and df["vote_count"].nunique() > 1:
        x = np.log10(df["vote_count"])
        y = df["vote_average"]
        r = float(np.corrcoef(x, y)[0, 1])
        if abs(r) < 0.2:
            frase = "no se relacionan casi nada"
        elif r > 0:
            frase = "van juntas: más votos, mejor calificación"
        else:
            frase = "van al revés: más votos, peor calificación"
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.scatter(df["vote_count"], y, s=18, color=GRIS, alpha=0.8)
        pend, orig = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 50)
        ax.plot(10 ** xs, pend * xs + orig, color=AZUL, lw=2)
        ax.set_xscale("log")
        titulo(ax, f"Votos y calificación {frase} (r = {r:.2f})")
        ax.set_xlabel("Número de votos (escala logarítmica)")
        ax.set_ylabel("Calificación promedio (0 a 10)")
        preparar_eje(ax)
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Faltan películas para medir la relación entre votos y "
                "calificación.")

# ------------------------------------------------------- 4. Evolución (línea)
with der2:
    dec = df.groupby("decada")["vote_average"].agg(["mean", "count"])
    dec = dec[dec["count"] >= 3]
    if len(dec) >= 2:
        d0, d1 = dec.index[0], dec.index[-1]
        m0, m1 = dec["mean"].iloc[0], dec["mean"].iloc[-1]
        verbo = "sube" if m1 > m0 else "baja"
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.plot(dec.index, dec["mean"], color=GRIS, lw=2, marker="o")
        ax.scatter([d1], [m1], color=AZUL, s=80, zorder=3)
        ax.set_xticks(dec.index)
        ax.set_xticklabels([f"{d}s" for d in dec.index])
        titulo(ax, f"La calificación promedio {verbo} de {m0:.2f} en los "
                   f"{d0}s a {m1:.2f} en los {d1}s")
        ax.set_xlabel("Década de estreno")
        ax.set_ylabel("Calificación promedio (0 a 10)")
        preparar_eje(ax)
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Para ver la evolución hacen falta al menos dos décadas con "
                "3 películas. Amplía el rango de años.")

# ------------------------------------------------------------------- Datos
with st.expander("Ver los datos que se están usando"):
    st.dataframe(df[["title", "anio", "genero", "vote_average", "vote_count",
                     "popularity"]].rename(columns={
        "title": "Película", "anio": "Año", "genero": "Género",
        "vote_average": "Calificación", "vote_count": "Votos",
        "popularity": "Popularidad"}), use_container_width=True)

st.caption("Datos: TMDB. Este producto usa la API de TMDB pero no está "
           "avalado ni certificado por TMDB.")
