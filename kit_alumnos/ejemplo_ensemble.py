"""Ejemplo: cómo se exportaría un ensemble de 4 modelos en un único modelo.onnx.
Example: how an ensemble of 4 models would be exported into a single modelo.onnx.

El fichero modelo.onnx debe reproducir TODOS los pasos desde las X originales hasta las
probabilidades. Si un modelo combina varias redes, la combinación también va dentro:
aquí cada red recibe los datos normalizados, se aplica softmax a cada una y se promedian
las 4 distribuciones de probabilidad.

The modelo.onnx file must reproduce ALL the steps from the original X to the
probabilities. If a model combines several networks, the combination goes inside too:
here each network receives the normalized data, softmax is applied to each one and the
4 probability distributions are averaged.

Requisitos / Requirements: pip install onnx onnxruntime onnxscript
"""

import numpy as np
import torch
from torch import nn

from exportar_onnx import MiMLP, exportar_a_onnx


class EnsembleParaEntrega(nn.Module):
    """Recibe píxeles en bruto [n, 5600] y devuelve probabilidades [n, 40]:
    la media de las probabilidades de cada modelo.
    Takes raw pixels [n, 5600] and returns probabilities [n, 40]:
    the mean of the probabilities of each model."""

    def __init__(self, modelos, media, desviacion):
        super().__init__()
        # nn.ModuleList para que los pesos de todos los modelos se guarden en el ONNX.
        # nn.ModuleList so that the weights of every model are saved in the ONNX.
        self.modelos = nn.ModuleList(modelos)
        self.register_buffer("media", torch.as_tensor(media, dtype=torch.float32))
        self.register_buffer("desviacion", torch.as_tensor(desviacion, dtype=torch.float32))

    def forward(self, x):
        # 1. Preprocesado (el mismo que al entrenar) / preprocessing (same as in training)
        x = (x - self.media) / self.desviacion
        # 2. Probabilidades de cada modelo / probabilities of each model
        probabilidades = [torch.softmax(m(x), dim=1) for m in self.modelos]
        # 3. Combinación: media de las 4 distribuciones (cada fila sigue sumando 1)
        #    Combination: mean of the 4 distributions (each row still sums to 1)
        return torch.stack(probabilidades).mean(dim=0)


if __name__ == "__main__":
    X_train = np.load("X_train.npz")["X"].astype(np.float32)
    media = X_train.mean(axis=0)
    desviacion = X_train.std(axis=0) + 1e-6

    # 4 modelos (aquí con distinto tamaño de capa oculta; usad los vuestros ya entrenados).
    # 4 models (here with different hidden sizes; use your own trained ones).
    modelos = [MiMLP(n_oculta=h) for h in (128, 256, 384, 512)]
    # for i, m in enumerate(modelos):
    #     m.load_state_dict(torch.load(f"modelo_{i}.pt", weights_only=True))

    entrega = EnsembleParaEntrega(modelos, media, desviacion)
    entrega.eval()  # imprescindible / essential

    exportar_a_onnx(entrega, "modelo.onnx")
    print("Ensemble exportado a modelo.onnx / Ensemble exported to modelo.onnx")
    print("Validadlo con / Validate it with: "
          "python validar_onnx.py modelo.onnx X_train.npz Y_train.npz")
