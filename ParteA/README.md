# Examen semestral – Parte A (Smart Parking, PKLot)

Ingeniería de Sistemas Inteligentes · UTP Centro Regional de Azuero · Prof. Eduardo Caballero

## Estructura

```
Proyecto/
├── dataset/                 ← PKLot de Kaggle (train/ valid/ test/)
├── ParteA/
│   ├── pklot_utils.py       ← funciones comunes (rutas, lectura COCO, características)
│   ├── 04_ingenieria_de_caracteristicas.ipynb   (sección 4.1, 4.2, 4.3)
│   ├── 05_modelo_inicial.ipynb                  (sección 5)
│   ├── 06_benchmark.ipynb                       (sección 6)
│   ├── 07_metricas_primarias.ipynb              (sección 7)
│   ├── 08_metricas_secundarias.ipynb            (sección 8)
│   └── salidas/             ← figuras (PNG) y tablas (CSV) que generan los notebooks
└── Semestral_ParteA_SmartParking.pptx
```

## Cómo ejecutar

1. Instalar dependencias (una vez):
   `pip install numpy pandas pyarrow matplotlib seaborn scikit-learn scikit-image opencv-python psutil joblib jupyter`
2. Abrir la carpeta `ParteA` en Jupyter o VS Code.
3. Ejecutar en orden: **04 → 05 → 06 → 07 → 08**.
   El 05 tarda unos 13 minutos en una laptop de 2 núcleos (valida 4 modelos); los demás, 1 a 4 minutos.

Los notebooks ya están ejecutados: se pueden mostrar en clase sin volver a correrlos.

## Notas

* Se usa la carpeta `dataset/test` (1 242 imágenes, 94 días, 70 684 plazas) y se vuelve a partir **por día**,
  porque la partición original de Kaggle se hizo al azar por imagen. Para usar todo el dataset,
  cambiar `SPLITS = None` en `pklot_utils.py` (tardará mucho más).
* Los archivos pesados (`*.npz`, `*.joblib`, `*.parquet`) no se incluyen; los regenera el notebook 04/05.
