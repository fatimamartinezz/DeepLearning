"""Comprueba vuestro modelo ONNX antes de enviarlo.
Checks your ONNX model before you submit it.

Usa exactamente el mismo código que la plataforma (onnx_eval.py): si aquí funciona,
allí también. Con datos etiquetados (por ejemplo, train o vuestra validación) muestra
las métricas, para que comprobéis que coinciden con las que obtenéis en PyTorch.

It uses exactly the same code as the platform (onnx_eval.py): if it works here, it
works there. With labelled data (for example, train or your validation set) it shows
the metrics, so you can check they match the ones you get in PyTorch.

Uso / Usage:
    python validar_onnx.py modelo.onnx X.npz [Y.npz]

Requisitos / Requirements: pip install onnxruntime numpy
"""

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

from onnx_eval import M2_INFINITE, SubmissionError, metrics, run_model, static_check


def main():
    if len(sys.argv) not in (3, 4):
        print(__doc__)
        sys.exit(1)
    model_path, x_path = sys.argv[1], sys.argv[2]
    y_path = sys.argv[3] if len(sys.argv) == 4 else None

    model_bytes = Path(model_path).read_bytes()
    X = np.load(x_path, allow_pickle=False)["X"]
    try:
        info = static_check(model_bytes)
        print("Operaciones del modelo / Model operations:",
              ", ".join(sorted({op for _, op in info["ops"]})))
        probs = run_model(model_bytes, X, ort)
    except SubmissionError as e:
        print(f"ERROR:\n{e}")
        sys.exit(1)

    print(f"Predicciones generadas para {len(X)} imágenes / "
          f"Predictions generated for {len(X)} images.")
    if y_path:
        y = np.load(y_path, allow_pickle=False)["Y"]
        m = metrics(probs, y)
        m2 = "infinita / infinite" if m["m2"] >= M2_INFINITE else f"{m['m2']:.4f}"
        print(f"M1 = {m['m1']:.4f}   M2 = {m2}")
        print("Comprobad que coinciden con las métricas que obtenéis en PyTorch con estos datos.")
        print("Check that they match the metrics you get in PyTorch on this data.")
    name = Path(model_path).name
    print(f"OK: el modelo cumple el formato. Comprimidlo con: zip envio.zip {name}")
    print(f"OK: the model has the right format. Zip it with: zip envio.zip {name}")


if __name__ == "__main__":
    main()
