"""Ejemplo: cómo exportar vuestro modelo a ONNX para subirlo a Codabench.
Example: how to export your model to ONNX to submit it to Codabench.

Lo importante es la clase ModeloParaEntrega: envuelve vuestra red, le añade el
preprocesado (el modelo exportado recibe los píxeles en bruto, 0-255) y el softmax
(el modelo exportado devuelve probabilidades, como en la entrega final).

The key part is the ModeloParaEntrega class: it wraps your network and adds the
preprocessing (the exported model receives the raw pixels, 0-255) and the softmax
(the exported model returns probabilities, as in the final submission).

Requisitos / Requirements: pip install onnx onnxruntime onnxscript
"""

import numpy as np
import torch
from torch import nn


# 1. Vuestro modelo (esto es solo un ejemplo: usad el vuestro).
#    Your model (this is only an example: use your own).
class MiMLP(nn.Module):
    def __init__(self, n_entrada=5600, n_oculta=256, n_clases=40):
        super().__init__()
        self.red = nn.Sequential(
            nn.Linear(n_entrada, n_oculta),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(n_oculta, n_clases),  # logits, sin softmax / logits, no softmax
        )

    def forward(self, x):
        return self.red(x)


# 2. Envoltorio que incluye el preprocesado y el softmax dentro del modelo.
#    Wrapper that puts the preprocessing and the softmax inside the model.
class ModeloParaEntrega(nn.Module):
    """Recibe píxeles en bruto [n, 5600] y devuelve probabilidades [n, 40].
    Takes raw pixels [n, 5600] and returns probabilities [n, 40]."""

    def __init__(self, modelo, media, desviacion):
        super().__init__()
        self.modelo = modelo
        # register_buffer guarda estos valores dentro del modelo (y del ONNX exportado).
        # register_buffer stores these values inside the model (and the exported ONNX).
        self.register_buffer("media", torch.as_tensor(media, dtype=torch.float32))
        self.register_buffer("desviacion", torch.as_tensor(desviacion, dtype=torch.float32))

    def forward(self, x):
        # Misma normalización que en el entrenamiento / same normalization as in training
        x = (x - self.media) / self.desviacion
        return torch.softmax(self.modelo(x), dim=1)


# 3. Exportación a un único fichero .onnx que acepta cualquier número de imágenes.
#    Export to a single .onnx file that accepts any number of images.
def exportar_a_onnx(modelo, ruta):
    modelo.eval()
    ejemplo = torch.zeros(2, 5600, dtype=torch.float32)
    try:
        # PyTorch reciente. external_data=False es IMPRESCINDIBLE: si no, los pesos se
        # guardan en un fichero aparte (modelo.onnx.data) y el envío es un error de formato.
        # Recent PyTorch. external_data=False is ESSENTIAL: otherwise the weights are saved
        # in a separate file (modelo.onnx.data) and the submission is a format error.
        torch.onnx.export(
            modelo, (ejemplo,), ruta,
            input_names=["x"], output_names=["probabilidades"],
            dynamo=True, external_data=False,
            dynamic_shapes={"x": {0: torch.export.Dim("n")}},
        )
        return
    except Exception:
        pass
    # Modelos que el exportador nuevo no admite, o PyTorch antiguo: exportador clásico,
    # que guarda todo en un único fichero.
    # Models the new exporter does not support, or older PyTorch: classic exporter,
    # which saves everything in a single file.
    clasico = dict(input_names=["x"], output_names=["probabilidades"],
                   dynamic_axes={"x": {0: "n"}, "probabilidades": {0: "n"}})
    try:
        torch.onnx.export(modelo, (ejemplo,), ruta, dynamo=False, **clasico)
    except TypeError:  # PyTorch sin el argumento dynamo / PyTorch without the dynamo argument
        torch.onnx.export(modelo, (ejemplo,), ruta, **clasico)


if __name__ == "__main__":
    X_train = np.load("X_train.npz")["X"].astype(np.float32)

    # Ejemplo de normalización: estandarizar con la media y la desviación de train.
    # Usad exactamente la que hayáis usado al entrenar vuestro modelo.
    # Example normalization: standardize with the training mean and standard deviation.
    # Use exactly the one you used to train your model.
    media = X_train.mean(axis=0)
    desviacion = X_train.std(axis=0) + 1e-6

    modelo = MiMLP()
    # Vuestros pesos / your weights:
    # modelo.load_state_dict(torch.load("mi_modelo.pt", weights_only=True))

    entrega = ModeloParaEntrega(modelo, media, desviacion)
    # Imprescindible: desactiva dropout y fija batchnorm.
    # Essential: disables dropout and freezes batchnorm.
    entrega.eval()

    exportar_a_onnx(entrega, "modelo.onnx")
    print("Modelo exportado a modelo.onnx / Model exported to modelo.onnx")
    print("Validadlo con / Validate it with: "
          "python validar_onnx.py modelo.onnx X_train.npz Y_train.npz")
