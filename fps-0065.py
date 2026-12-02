import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

print("=========================================")
print("Desarrollado por: Nahum Flores 0065")
print("=========================================")
print("[PASO 1] Librerías cargadas correctamente.\n")

datos_video_frames = {
    "Frame_ID": [f"FRM-{i:03d}" for i in range(1, 13)],
    "Flujo_Optico_Prom": [
        0.2,
        0.3,
        0.1,
        0.25,
        18.5,
        21.0,
        19.8,
        22.0,
        6.5,
        7.2,
        6.0,
        7.0,
    ],
    "Cambio_Histograma": [
        0.01,
        0.02,
        0.01,
        0.015,
        0.75,
        0.82,
        0.78,
        0.85,
        0.30,
        0.35,
        0.28,
        0.32,
    ],
    "Escena": [
        "Estática",
        "Paisaje",
        "Estática",
        "Retrato",
        "Persecución",
        "Explosión",
        "Deporte",
        "Persecución",
        "Caminata",
        "Diálogo",
        "Tráfico",
        "Caminata",
    ],
}

df = pd.DataFrame(datos_video_frames)
df.to_csv("frames_video.csv", index=False)

print("--- [PASO 2] DATOS ORIGINALES DE FRAMES DE VIDEO ---")
print(df.head(6))
X = df[["Flujo_Optico_Prom", "Cambio_Histograma"]]

scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

print("\n--- [PASO 3] DATOS ESCALADOS (Primeros 5 frames) ---")
print(np.round(X_escalado[:5], 3))

modelo_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\n--- [PASO 4] FRAMES AGRUPADOS POR EL MODELO ---")
print(df[["Frame_ID", "Flujo_Optico_Prom", "Cambio_Histograma", "Segmento"]])

modelo_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\n--- [PASO 4] FRAMES AGRUPADOS POR EL MODELO ---")
print(df[["Frame_ID", "Flujo_Optico_Prom", "Cambio_Histograma", "Segmento"]])
print("\n--- [PASO 6] GENERANDO GRÁFICO DE DISPERSIÓN ---")
plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="Cambio_Histograma",
    y="Flujo_Optico_Prom",
    hue="Segmento",
    palette="viridis",
    s=150,
)

plt.title(
    "Agrupación de Frames de Video por Movimiento Óptico\n(Nahum Flores 0065)",
    fontsize=14,
)
plt.xlabel("Cambio de Histograma (Variación de color/luz)", fontsize=11)
plt.ylabel("Flujo Óptico Promedio (Magnitud de movimiento)", fontsize=11)
plt.legend(title="Clúster Asignado")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

print("\n=========================================")
print("Fin del programa - Nahum Flores 0065")
print("=========================================")