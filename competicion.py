# 1. Imports
import csv
import os
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

device = 'cpu'


# 2. Modelo: FCLayer y FCDNN de la web (versión final, con dropout, batch norm y residual)
def linear_link(x):
    return x


def softmax_link(x):
    """Convierte logits de forma (n, K) en probabilidades.
    dim=1: softmax sobre las clases, así cada fila (imagen) suma 1.
    Se usa para M1/M2 y dentro del ONNX. En el entrenamiento no hace falta,
    porque CrossEntropyLoss ya incluye el softmax."""
    return torch.softmax(x, dim=1)


class FCLayer(nn.Module):
    def __init__(self, dim_in, dim_out, act, drop, batch_norm, add_residual):
        super().__init__()
        self.linear = nn.Linear(dim_in, dim_out)
        self.act = act
        self.drop = nn.Dropout(p=drop)
        if batch_norm:
            self.bn = nn.BatchNorm1d(dim_out)
        else:
            self.bn = linear_link

        self.add_residual = add_residual

        # when residual is needed we need to readapt input
        if add_residual and dim_in != dim_out:
            self.bottleneck = nn.Linear(dim_in, dim_out)
        else:
            self.bottleneck = linear_link

        # self.traced_grads = {} #para dibujar gráficos, no lo necesitaremos en la competición

    def forward(self, x):
        fx = self.drop(self.act(self.bn(self.linear(x))))
        if self.add_residual:
            fx = self.bottleneck(x) + fx
        return fx


class FCDNN(nn.Module):
    def __init__(self, dim_in, dim_out, neurons_hidden: list, hidden_activations: list, dropout_hidden,
                 batch_norm: bool, add_residual: bool, link_function, loss_function):
        super().__init__()

        assert len(neurons_hidden) == len(hidden_activations), "List specifying hidden activations and number of hidden layers must coincide"
        assert len(neurons_hidden) == len(dropout_hidden), "List specifying hidden activations and dropout per layer"

        module_list = nn.ModuleList([])

        # input layer hidden layers
        for num_neur, act, drop in zip(neurons_hidden, hidden_activations, dropout_hidden):
            module_list.append(FCLayer(dim_in, num_neur, act, drop, batch_norm, add_residual))
            dim_in = num_neur

        # output layer
        o_layer = FCLayer(dim_in, dim_out, act=linear_link, drop=0.0, batch_norm=False, add_residual=False)
        module_list.append(o_layer)

        self.layers = module_list

        ## Loss and link function
        self.link = link_function
        self.loss = loss_function

    def forward_train(self, x, apply_link):
        self.train()

        for l in self.layers:
            x = l(x)
        y = x
        if apply_link:
            y = self.link(y)

        return y

    def forward_eval(self, x, apply_link):
        self.eval()

        for l in self.layers:
            x = l(x)
        y = x
        if apply_link:
            y = self.link(y)

        return y

    def compute_loss(self, t, y):
        return self.loss(y, t)


# 3. Datos: Dataset + transformaciones + partición (mismo patrón que MNISTDataset)
SEED = 0
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

K = 40                                                   # número de clases
X = np.load("datos/X_train.npz")["X"]                    # (240, 5600) uint8
Y = np.load("datos/Y_train.npz")["Y"].astype(np.int64)   # etiquetas 0..39

# Partición estratificada: 4 imágenes por clase para train y 2 para validación
X_tr, X_va, Y_tr, Y_va = train_test_split(X, Y, test_size=1 / 3, stratify=Y, random_state=SEED)
assert np.bincount(Y_va, minlength=K).min() == 2, "La partición no es 2 por clase"

# Estadísticas de normalización: SOLO con train (escala 0-1)
X_tr01 = X_tr.astype(np.float32) / 255.0
MEDIA, STD = float(X_tr01.mean()), float(X_tr01.std())


class Normalizar:
    """Transformación configurable (clase con __call__). Hay que repetirla DENTRO del ONNX."""
    def __init__(self, media, std):
        self.media = media
        self.std = std

    def __call__(self, x):
        return ((x.astype(np.float32) / 255.0) - self.media) / self.std


class CompeticionDataset(torch.utils.data.Dataset): #como MNISTDataset del notebook de pytorch
    # clase base de PyTorch; datos propios (.npz), no de torchvision
    def __init__(self, X, T, transforms: list = None):
        super().__init__()
        self.X = X
        self.T = T
        self.transforms = transforms

    def __len__(self):
        return len(self.T)

    def __getitem__(self, idx):
        X = self.X[idx]
        if self.transforms is not None:
            for t in self.transforms:
                X = t(X)
        return X, self.T[idx]


train_dataset = CompeticionDataset(X_tr, Y_tr, transforms=[Normalizar(MEDIA, STD)])
val_dataset = CompeticionDataset(X_va, Y_va, transforms=[Normalizar(MEDIA, STD)])
print("train:", len(train_dataset), "| val:", len(val_dataset), "| media/std:", MEDIA, STD)


# 4. Métricas: compute_metric (web) + estabilizar y compute_M1_M2 (NUEVO)
def compute_metric(dataloader, model):
    
    acc = 0.0 # accuracy
    tot_samples = 0

    for x, t in dataloader:
        x, t = x.to(device), t.to(device)
        y = model.forward_eval(x, apply_link=False)       # softmax es monótona: no hace falta aplicarlo
        acc += (t == torch.argmax(y, dim=1)).sum()
        tot_samples += len(t)

    return (acc / tot_samples).item()                      # .item() para poder guardar/dibujar floats


def estabilizar(p, eps=1e-6):
    """Evita p = 0 (M2 infinita) y renormaliza para que cada fila siga sumando 1.
    Se usa igual al evaluar y dentro del ONNX, así las métricas coinciden con las de Codabench."""
    p = torch.clamp(p, min=eps)
    return p / p.sum(dim=1, keepdim=True)


def compute_M1_M2(dataloader, model):
    """M1 = 0.7*accuracy + 0.3*top3 ; M2 = log-verosimilitud negativa media."""
    acc = top3 = nll = 0.0
    n = 0
    with torch.no_grad():
        for x, t in dataloader:
            x, t = x.to(device), t.to(device)
            p = estabilizar(model.forward_eval(x, apply_link=True))
            acc += (p.argmax(dim=1) == t).sum().item()
            top3 += (p.topk(3, dim=1).indices == t[:, None]).any(dim=1).sum().item()
            nll += -torch.log(p[torch.arange(len(t)), t]).sum().item()
            n += len(t)
    return 0.7 * acc / n + 0.3 * top3 / n, nll / n


# 5. test_model + registrar
def test_model(
    model: torch.nn.Module,
    epochs: int,
    train_batch_size: int,
    lr: float,
    mmu: float,
    apply_scheduler: bool,
    eval_each: int,
    train_dataset: torch.utils.data.Dataset,
    test_dataset: torch.utils.data.Dataset,   # conjunto de VALIDACIÓN
    milestones=(20, 80),                       # valor por defecto, en las que el learning rate se multiplica por 0.1
):
    # Train and test loaders
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True)
    train_loader_eval = torch.utils.data.DataLoader(train_dataset, batch_size=1000, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=1000, shuffle=False)

    N_training = len(train_dataset)

    loss_epochs = []
    train_acc_epochs = []
    test_acc_epochs = []
    test_m2_epochs = []                            # NUEVO: M2 de validación por época

    ## Stats at initialization
    with torch.no_grad():
        loss_acc = 0.0
        for x, t in train_loader_eval:
            x, t = x.to(device), t.to(device)
            y = model.forward_train(x, apply_link=False)
            L = model.compute_loss(t, y)
            loss_acc += len(x) * L.item()

        train_acc = compute_metric(train_loader_eval, model)
        test_acc = compute_metric(test_loader, model)
        _, test_m2 = compute_M1_M2(test_loader, model)

    loss_epochs.append(loss_acc / N_training)
    train_acc_epochs.append(train_acc)
    test_acc_epochs.append(test_acc)
    test_m2_epochs.append(test_m2)

    ## Training pipeline
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=mmu)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=list(milestones), gamma=0.1)

    for e in range(epochs):
        loss_acc = 0.0
        for batch_idx, (x, t) in enumerate(train_loader):
            x, t = x.to(device), t.to(device)

            ## forward
            y = model.forward_train(x, apply_link=False)
            L = model.compute_loss(t, y)
            loss_acc += len(x) * L.item()

            ## backward
            L.backward()

            ## Optimizer step
            optimizer.step()

            ## Optimizer zero grad
            optimizer.zero_grad()

        ## learning rate scheduling
        if apply_scheduler:
            scheduler.step()

        ## Evaluate
        if (e + 1) % eval_each == 0 or e == 0:
            with torch.no_grad():
                train_acc = compute_metric(train_loader_eval, model)
                test_acc = compute_metric(test_loader, model)
                _, test_m2 = compute_M1_M2(test_loader, model)

            print(f"On epoch {e+1} got loss {loss_acc/N_training:.5f} with train accuracy {train_acc:.5f}, "
                  f"val accuracy {test_acc:.5f} and val M2 {test_m2:.5f}")
        else:
            print(f"On epoch {e+1} got loss {loss_acc/N_training:.5f}")

        loss_epochs.append(loss_acc / N_training)
        train_acc_epochs.append(train_acc)
        test_acc_epochs.append(test_acc)
        test_m2_epochs.append(test_m2)

    return loss_epochs, train_acc_epochs, test_acc_epochs, test_m2_epochs


def registrar(nombre, config, model, fichero="experimentos.csv"):
    """NUEVO: una fila por experimento (base de la memoria)."""
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1000, shuffle=False)   # toda la validación de una vez
    acc = compute_metric(val_loader, model)                                # accuracy
    m1, m2 = compute_M1_M2(val_loader, model)                              # M1 y M2
    nueva = not os.path.exists(fichero)                                    # ¿el CSV todavía no existe?
    with open(fichero, "a", newline="", encoding="utf-8") as f:            # "a" = añadir al final, sin borrar
        w = csv.writer(f)
        if nueva:
            w.writerow(["nombre", "config", "val_acc", "val_M1", "val_M2"])
        w.writerow([nombre, str(config), acc, m1, m2])
    print(f"{nombre}: val acc {acc:.4f} | M1 {m1:.4f} | M2 {m2:.4f}")


# 6. Línea base: red sin capas ocultas (como la Tarea 8)
torch.manual_seed(0)

model = FCDNN(
    dim_in=5600,
    dim_out=K,
    neurons_hidden=[],
    hidden_activations=[],
    dropout_hidden=[],
    batch_norm=False,
    add_residual=False,
    link_function=softmax_link,
    loss_function=nn.CrossEntropyLoss(),
)
model.to(device)

loss, tr_acc, va_acc, va_m2 = test_model(
    model,
    epochs=100, # pasadas completas por train; la red memoriza hacia la época 10 (bajar a 20/30)
    train_batch_size=16, # imágenes por actualización: 160 / 16 = 10 actualizaciones por época
    lr=0.01,
    mmu=0.9,
    apply_scheduler=False,
    eval_each=1, # medir accuracy y M2 cada 10 épocas
    train_dataset=train_dataset,
    test_dataset=val_dataset,
)

os.makedirs("mejores", exist_ok=True)
torch.save(model.state_dict(), "mejores/baseline.pt")
registrar("baseline_0_ocultas", dict(lr=0.01, mmu=0.9, batch=16, epochs=100), model)
print("Referencia: un modelo uniforme tendría M2 =", np.log(K))


#  7. Exportar a ONNX (preprocesado + softmax)
class ModeloParaEntrega(nn.Module):
    """Recibe píxeles en bruto [n, 5600] y devuelve probabilidades [n, 40].
        Takes raw pixels [n, 5600] and returns probabilities [n, 40]."""
    
    def __init__(self, fcdnn, media, std, eps=1e-6):
        super().__init__()
        self.fcdnn = fcdnn
        self.eps = eps
        self.register_buffer("media", torch.tensor(media, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))

    def forward(self, x):
        x = (x.float() / 255.0 - self.media) / self.std          # Normalizamos
        for l in self.fcdnn.layers:     # no llamamos a forward_eval: hace self.eval() y no conviene al exportar
            x = l(x)

        return estabilizar(softmax_link(x), self.eps)


def exportar_a_onnx(modelo, ruta):
    
    modelo.eval()
    ejemplo = torch.zeros(2, 5600, dtype=torch.float32)
    try:
        # PyTorch reciente. external_data=False es IMPRESCINDIBLE: si no, los pesos se
        # guardan en un fichero aparte (modelo.onnx.data) y el envío es un error de formato.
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
    clasico = dict(input_names=["x"], output_names=["probabilidades"],
                   dynamic_axes={"x": {0: "n"}, "probabilidades": {0: "n"}})
    try:
        torch.onnx.export(modelo, (ejemplo,), ruta, dynamo=False, **clasico)
    except TypeError:
        torch.onnx.export(modelo, (ejemplo,), ruta, **clasico)


def exportar_onnx(fcdnn, ruta="modelo.onnx"):
    fcdnn.eval()                                    # dropout/batch norm en modo evaluación
    entrega = ModeloParaEntrega(fcdnn, MEDIA, STD).eval()
    exportar_a_onnx(entrega, ruta)
    # El ZIP debe contener SOLO modelo.onnx: no puede haber un fichero de pesos aparte
    assert not os.path.exists(ruta + ".data"), "Se ha creado modelo.onnx.data: error de formato"
    return entrega


def verificar_onnx(ruta, fcdnn, X_raw):
    """Compara el ONNX (entrada cruda) con el pipeline de entrenamiento (dataset + FCDNN)."""
    import onnxruntime as ort
    sess = ort.InferenceSession(ruta, providers=["CPUExecutionProvider"])
    entrada = sess.get_inputs()[0].name
    out = sess.run(None, {entrada: X_raw.astype(np.float32)})[0]

    x_norm = torch.from_numpy(Normalizar(MEDIA, STD)(X_raw))
    with torch.no_grad():
        ref = estabilizar(fcdnn.forward_eval(x_norm, apply_link=True)).numpy()

    print("forma de salida:", out.shape)
    print("suma por fila (min, max):", out.sum(1).min(), out.sum(1).max())
    print("probabilidad mínima:", out.min(), "(debe ser > 0)")
    print("diferencia máxima con el pipeline de entrenamiento:", np.abs(out - ref).max())


exportar_onnx(model)
verificar_onnx("modelo.onnx", model, X_va)

# Ficheros de VALIDACIÓN para pasar validar_onnx.py del kit (validar con train daría cifras infladas).
# Llaves "X" e "Y", como pide el script.
np.savez("X_val.npz", X=X_va)
np.savez("Y_val.npz", Y=Y_va)
print("\nAhora, en una terminal, con validar_onnx.py y onnx_eval.py en la MISMA carpeta:")
print("    python validar_onnx.py modelo.onnx X_val.npz Y_val.npz")
print("y comprobad que M1 y M2 coinciden con los de PyTorch (registrar(...) en la celda 6).")