import io
import base64
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB

TIENDAS = np.array([
    [3.549839138208187,  -76.29397617195426],  # Zamorano
    [3.5077452278973276, -76.29909580154822],  # La Italia
])
NOMBRES_TIENDAS = ["Zamorano", "La Italia"]


def distancia_euclidea(punto, puntos):
    return np.sqrt(((puntos - punto) ** 2).sum(axis=1))


def analizar(clientes: np.ndarray) -> dict:
    # --- Situación actual (2 tiendas) ---
    d1 = distancia_euclidea(TIENDAS[0], clientes)
    d2 = distancia_euclidea(TIENDAS[1], clientes)
    etiq_actual = np.where(d1 < d2, 0, 1)

    n_zamorano = int((etiq_actual == 0).sum())
    n_italia   = int((etiq_actual == 1).sum())
    metros_actual = np.minimum(d1, d2).mean() * 111_000

    # --- Nueva tienda (centroide de todos los clientes) ---
    nueva = clientes.mean(axis=0)
    todas = np.vstack([TIENDAS, nueva])

    dists = np.array([distancia_euclidea(t, clientes) for t in todas])
    etiq_nueva = np.argmin(dists, axis=0)

    n_z1 = int((etiq_nueva == 0).sum())
    n_z2 = int((etiq_nueva == 1).sum())
    n_z3 = int((etiq_nueva == 2).sum())
    metros_nuevo = dists.min(axis=0).mean() * 111_000
    reduccion = (metros_actual - metros_nuevo) / metros_actual * 100
    ahorro    = metros_actual - metros_nuevo

    # --- Gráficas ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), dpi=110)
    colores = ["#3498db", "#2ecc71", "#f39c12"]

    def _scatter(ax, clientes, etiq, num_zonas, tiendas_extra=None):
        etiquetas_label = [
            f"Clientes Zamorano ({n_zamorano})",
            f"Clientes La Italia ({n_italia})",
        ] if num_zonas == 2 else [
            f"Zona Zamorano ({n_z1})",
            f"Zona La Italia ({n_z2})",
            f"Zona Nueva ({n_z3})",
        ]
        for i in range(num_zonas):
            mask = etiq == i
            ax.scatter(
                clientes[mask, 1], clientes[mask, 0],
                c=colores[i], s=45, alpha=0.75,
                label=etiquetas_label[i], linewidths=0,
            )

    ax1.set_facecolor("#f4f6f8")
    _scatter(ax1, clientes, etiq_actual, 2)
    ax1.scatter(TIENDAS[:, 1], TIENDAS[:, 0],
                c="red", marker="D", s=200, edgecolors="black", zorder=5)
    for idx, nombre in enumerate(NOMBRES_TIENDAS):
        ax1.annotate(nombre, (TIENDAS[idx, 1], TIENDAS[idx, 0]),
                     textcoords="offset points", xytext=(8, 8), fontsize=8)
    ax1.set_title("SITUACIÓN ACTUAL", fontweight="bold", fontsize=13)
    ax1.set_xlabel("Longitud")
    ax1.set_ylabel("Latitud")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.set_facecolor("#f4f6f8")
    _scatter(ax2, clientes, etiq_nueva, 3)
    ax2.scatter(TIENDAS[:, 1], TIENDAS[:, 0],
                c="red", marker="D", s=200, edgecolors="black", zorder=5)
    ax2.scatter(nueva[1], nueva[0],
                c="gold", marker="*", s=420, edgecolors="black", zorder=5)
    for idx, nombre in enumerate(NOMBRES_TIENDAS):
        ax2.annotate(nombre, (TIENDAS[idx, 1], TIENDAS[idx, 0]),
                     textcoords="offset points", xytext=(8, 8), fontsize=8)
    ax2.annotate("Nueva Tienda", (nueva[1], nueva[0]),
                 textcoords="offset points", xytext=(8, 8), fontsize=8)
    ax2.set_title("PROPUESTA NUEVA", fontweight="bold", fontsize=13)
    ax2.set_xlabel("Longitud")
    ax2.set_ylabel("Latitud")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    chart = base64.b64encode(buf.read()).decode()

    return {
        "total_clientes":   len(clientes),
        "clientes_zamorano": n_zamorano,
        "clientes_italia":   n_italia,
        "clientes_z1": n_z1,
        "clientes_z2": n_z2,
        "clientes_z3": n_z3,
        "metros_actual": round(metros_actual, 1),
        "metros_nuevo":  round(metros_nuevo,  1),
        "reduccion":     round(reduccion, 2),
        "ahorro":        round(ahorro, 1),
        "nueva_lat":     round(float(nueva[0]), 6),
        "nueva_lon":     round(float(nueva[1]), 6),
        "chart":         chart,
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analizar", methods=["POST"])
def analizar_route():
    if "archivo" not in request.files:
        return jsonify({"error": "No se recibió ningún archivo."}), 400

    archivo = request.files["archivo"]
    nombre  = archivo.filename.lower()

    try:
        if nombre.endswith(".csv"):
            df = pd.read_csv(archivo)
        elif nombre.endswith((".xlsx", ".xls")):
            df = pd.read_excel(archivo)
        else:
            return jsonify({"error": "Formato no soportado. Usa CSV o Excel (.xlsx / .xls)."}), 400

        cols = [c.strip().lower() for c in df.columns]
        df.columns = cols

        if "latitud" not in cols or "longitud" not in cols:
            return jsonify({
                "error": f"El archivo debe tener columnas 'latitud' y 'longitud'. "
                         f"Se encontraron: {list(df.columns)}"
            }), 400

        clientes = df[["latitud", "longitud"]].dropna().values

        if len(clientes) < 3:
            return jsonify({"error": "Se necesitan al menos 3 puntos de clientes."}), 400

        return jsonify(analizar(clientes))

    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
