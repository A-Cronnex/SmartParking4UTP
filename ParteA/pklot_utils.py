"""
Utilidades comunes del proyecto Smart Parking (PKLot) – Examen Semestral,
Ingeniería de Sistemas Inteligentes, UTP Centro Regional de Azuero.

Todos los notebooks (04, 05, 06, 07 y 08) importan este archivo para usar
las mismas rutas, la misma lectura de datos y las mismas características.
"""
import glob
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.feature import hog

# ----------------------------------------------------------------------------
# Rutas
# ----------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent          # carpeta ParteA
OUT = BASE / "salidas"                           # figuras, tablas y modelos
FIG = OUT / "figuras"
for p in (OUT, FIG):
    p.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
PATCH = 40                 # tamaño (px) al que se normaliza cada plaza recortada
MAX_PLAZAS = 60_000        # tope de plazas para que todo corra en una laptop
# Particiones del PKLot (Kaggle/Roboflow) que se usan. La partición original train/valid/test
# se hizo al azar POR IMAGEN, de modo que el mismo día aparece en las tres (fuga de datos).
# Por eso se toma una sola carpeta (test: 1 242 imágenes, 96 días, ~70 000 plazas) y se
# vuelve a partir POR DÍA. Para usar todo el dataset: SPLITS = None.
SPLITS = ["test"]


def buscar_dataset():
    """Encuentra la carpeta del PKLot (la que contiene los _annotations.coco.json).

    Orden de búsqueda: variable de entorno PKLOT_DIR, ../dataset (la carpeta del
    proyecto en la laptop) y /kaggle/input (si se ejecuta en Kaggle).
    """
    candidatos = [os.environ.get("PKLOT_DIR"), str(BASE.parent / "dataset"), str(BASE.parent / "data"),
                  str(BASE / "dataset"), "/kaggle/input"]
    for c in candidatos:
        if c and os.path.isdir(c):
            jsons = glob.glob(os.path.join(c, "**", "_annotations.coco.json"), recursive=True)
            if SPLITS:
                jsons = [j for j in jsons if os.path.basename(os.path.dirname(j)) in SPLITS]
            if jsons:
                return c, sorted(jsons)
    raise FileNotFoundError(
        "No se encontró el PKLot. Descomprima el dataset de Kaggle en Proyecto/dataset/ "
        "(carpetas train/ valid/ test/) o defina la variable de entorno PKLOT_DIR.")


# Los nombres del PKLot de Kaggle/Roboflow son del tipo
# 2012-12-07_16_42_25_jpg.rf.<hash>.jpg  -> fecha y hora de captura
PATRON = re.compile(r"(\d{4})-(\d{2})-(\d{2})_(\d{2})_(\d{2})_(\d{2})")


def leer_coco(ruta_json):
    """Convierte un archivo COCO en una tabla con una fila por plaza anotada."""
    with open(ruta_json, encoding="utf-8") as f:
        coco = json.load(f)
    carpeta = os.path.dirname(ruta_json)
    split = os.path.basename(carpeta)
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    imgs = pd.DataFrame(coco["images"]).rename(columns={"id": "image_id"})
    anns = pd.DataFrame(coco["annotations"])
    df = anns.merge(imgs[["image_id", "file_name", "width", "height"]], on="image_id", how="left")
    df["clase"] = df["category_id"].map(cats)
    df[["x", "y", "w", "h"]] = pd.DataFrame(df["bbox"].tolist(), index=df.index)
    df["split_original"] = split
    df["ruta"] = df["file_name"].map(lambda n: os.path.join(carpeta, n))
    df["image_uid"] = split + "/" + df["image_id"].astype(str)
    imgs["split_original"] = split
    imgs["image_uid"] = split + "/" + imgs["image_id"].astype(str)
    return df.drop(columns=["bbox", "segmentation"], errors="ignore"), imgs


def extraer_fecha(df, col="file_name"):
    m = df[col].str.extract(PATRON)
    fecha = pd.to_datetime(m[0] + "-" + m[1] + "-" + m[2] + " " + m[3] + ":" + m[4] + ":" + m[5],
                           errors="coerce")
    df["fecha_hora"] = fecha
    df["dia"] = fecha.dt.strftime("%Y-%m-%d")
    df["hora"] = fecha.dt.hour
    return df


# ----------------------------------------------------------------------------
# Recorte de plazas y extracción de características
# ----------------------------------------------------------------------------
def recortar(img, x, y, w, h, size=PATCH):
    H, W = img.shape[:2]
    x0, y0 = max(int(round(x)), 0), max(int(round(y)), 0)
    x1, y1 = min(int(round(x + w)), W), min(int(round(y + h)), H)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None                                  # recorte inválido -> se imputará
    return cv2.resize(img[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)


HOG_KW = dict(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), feature_vector=True)


def caracteristicas(patch):
    """Vector de características de una plaza (BGR, PATCH x PATCH).

    * HOG (forma/bordes del vehículo)              -> hog_*
    * Histograma HSV (color)                        -> hsv_*
    * Estadísticos simples interpretables           -> brillo, contraste, bordes, saturación
    """
    gris = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    f_hog = hog(gris, **HOG_KW)
    h_h = cv2.calcHist([hsv], [0], None, [8], [0, 180]).ravel()
    h_s = cv2.calcHist([hsv], [1], None, [8], [0, 256]).ravel()
    h_v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).ravel()
    hist = np.concatenate([h_h, h_s, h_v]) / gris.size
    bordes = cv2.Canny(gris, 50, 150)
    simples = np.array([gris.mean() / 255, gris.std() / 255, (bordes > 0).mean(),
                        hsv[..., 1].mean() / 255,
                        cv2.Laplacian(gris, cv2.CV_64F).var() / 1e4])
    return np.concatenate([f_hog, hist, simples]).astype(np.float32)


def nombres_caracteristicas():
    n_hog = len(hog(np.zeros((PATCH, PATCH)), **HOG_KW))
    return ([f"hog_{i}" for i in range(n_hog)]
            + [f"hsv_h{i}" for i in range(8)] + [f"hsv_s{i}" for i in range(8)]
            + [f"hsv_v{i}" for i in range(8)]
            + ["brillo", "contraste", "densidad_bordes", "saturacion", "nitidez"])


def extraer_lote(df, size=PATCH, devolver_parches=False, transformar=None):
    """Recorre las imágenes una sola vez y extrae las características de sus plazas."""
    n_feat = len(nombres_caracteristicas())
    X = np.full((len(df), n_feat), np.nan, dtype=np.float32)
    parches = np.zeros((len(df), size, size, 3), np.uint8) if devolver_parches else None
    pos = {idx: k for k, idx in enumerate(df.index)}
    for ruta, grupo in df.groupby("ruta", sort=False):
        img = cv2.imread(ruta)
        if img is None:
            continue                                 # imagen corrupta -> NaN -> imputación
        if transformar is not None:
            img = transformar(img)
        for idx, r in grupo.iterrows():
            p = recortar(img, r.x, r.y, r.w, r.h, size)
            if p is None:
                continue
            X[pos[idx]] = caracteristicas(p)
            if devolver_parches:
                parches[pos[idx]] = p
    return X, parches


def guardar_fig(fig, nombre):
    fig.savefig(FIG / nombre, dpi=150, bbox_inches="tight")
