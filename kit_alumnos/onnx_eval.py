"""Shared logic for evaluating a submitted ONNX model.

Used by the Codabench ingestion program and by the students' validation script,
so that both behave exactly the same way.

Depends only on numpy and onnxruntime. The static check of the model reads the
ONNX file (a protobuf message) with a small hand-written parser, so the `onnx`
package is not needed inside the Codabench container.
"""

import numpy as np

N_FEATURES = 5600
N_CLASSES = 40
MAX_MODEL_BYTES = 200 * 1024 * 1024
ROW_SUM_TOL = 1e-4  # numerical tolerance for 'each row sums to 1'
# Codabench stores scores as numeric(20, 10), so values must stay below 1e10.
# - An infinite M2 (probability 0 on the correct class) is reported as
#   M2_INFINITE + (1 - M1), in [9999999997, 9999999998]: above any finite M2, so those
#   submissions are last in M2 and, among them, ordered by M1.
# - A format error is reported as M1 = 0 and M2 = 9999999999 (the maximum), so it is
#   last of all, as in the final submission ("nota 0").
M2_INFINITE = 9999999997.0
M1_FORMAT_ERROR = 0.0
M2_FORMAT_ERROR = 9999999999.0



class SubmissionError(Exception):
    """An error caused by the submission. The message is shown to the student,
    in Spanish and in English."""

    def __init__(self, es, en):
        super().__init__(f"{es}\n{en}")


# --------------------------------------------------------------------------
# Minimal protobuf reader for the parts of ModelProto we need to inspect
# --------------------------------------------------------------------------

def _varint(buf, pos):
    result = shift = 0
    while True:
        if pos >= len(buf):
            raise ValueError("varint truncado")
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7
        if shift > 70:
            raise ValueError("varint demasiado largo")


def _fields(buf):
    """Yield (field_number, wire_type, value) for every field of a message."""
    pos, end = 0, len(buf)
    while pos < end:
        tag, pos = _varint(buf, pos)
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            value, pos = _varint(buf, pos)
        elif wire == 1:
            value, pos = buf[pos:pos + 8], pos + 8
        elif wire == 2:
            length, pos = _varint(buf, pos)
            if pos + length > end:
                raise ValueError("campo truncado")
            value, pos = buf[pos:pos + length], pos + length
        elif wire == 5:
            value, pos = buf[pos:pos + 4], pos + 4
        else:
            raise ValueError(f"tipo de campo protobuf no soportado: {wire}")
        if pos > end:
            raise ValueError("mensaje truncado")
        yield field, wire, value


def _check_tensor(buf, info):
    # TensorProto: external_data = 13, data_location = 14 (EXTERNAL = 1)
    for field, wire, value in _fields(buf):
        if (field == 13 and wire == 2) or (field == 14 and wire == 0 and value == 1):
            info["external_data"] = True


def _walk_attribute(buf, info, depth):
    # AttributeProto: t = 5, g = 6, tensors = 10, graphs = 11
    for field, wire, value in _fields(buf):
        if wire != 2:
            continue
        if field in (5, 10):
            _check_tensor(value, info)
        elif field in (6, 11):
            _walk_graph(value, info, depth + 1)


def _walk_node(buf, info, depth):
    # NodeProto: op_type = 4, attribute = 5, domain = 7
    op_type, domain = "", ""
    for field, wire, value in _fields(buf):
        if wire != 2:
            continue
        if field == 4:
            op_type = bytes(value).decode("utf-8", "replace")
        elif field == 7:
            domain = bytes(value).decode("utf-8", "replace")
        elif field == 5:
            _walk_attribute(value, info, depth)
    info["ops"].add((domain, op_type))


def _walk_graph(buf, info, depth=0):
    if depth > 20:
        raise ValueError("grafos anidados demasiado profundos")
    # GraphProto: node = 1, initializer = 5, sparse_initializer = 15
    for field, wire, value in _fields(buf):
        if wire != 2:
            continue
        if field == 1:
            _walk_node(value, info, depth)
        elif field == 5:
            _check_tensor(value, info)
        elif field == 15:
            for f2, w2, v2 in _fields(value):  # SparseTensorProto: values = 1, indices = 2
                if w2 == 2 and f2 in (1, 2):
                    _check_tensor(v2, info)


def inspect_model(model_bytes):
    """Return {"ops": {(domain, op_type)}, "function_domains": set, "external_data": bool}."""
    info = {"ops": set(), "function_domains": set(), "external_data": False}
    has_graph = False
    # ModelProto: graph = 7, functions = 25
    for field, wire, value in _fields(memoryview(model_bytes)):
        if wire != 2:
            continue
        if field == 7:
            has_graph = True
            _walk_graph(value, info)
        elif field == 25:
            # FunctionProto: node = 7, domain = 10
            for f2, w2, v2 in _fields(value):
                if w2 != 2:
                    continue
                if f2 == 7:
                    _walk_node(v2, info, 0)
                elif f2 == 10:
                    info["function_domains"].add(bytes(v2).decode("utf-8", "replace"))
    if not has_graph:
        raise ValueError("el fichero no contiene un grafo ONNX")
    return info


def static_check(model_bytes):
    """Reject only what cannot be evaluated: oversized, invalid or split models.
    The architecture is never rejected here."""
    if len(model_bytes) > MAX_MODEL_BYTES:
        mb, max_mb = len(model_bytes) / 2**20, MAX_MODEL_BYTES / 2**20
        raise SubmissionError(
            f"El modelo ocupa {mb:.0f} MB; el máximo es {max_mb:.0f} MB.",
            f"The model is {mb:.0f} MB; the maximum is {max_mb:.0f} MB.")
    try:
        info = inspect_model(model_bytes)
    except ValueError as e:
        raise SubmissionError(f"El fichero no es un modelo ONNX válido ({e}).",
                              f"The file is not a valid ONNX model ({e}).")
    if info["external_data"]:
        raise SubmissionError(
            "El modelo guarda sus pesos en un fichero aparte (por ejemplo, modelo.onnx.data). "
            "Exportadlo en un único fichero .onnx pasando external_data=False a "
            "torch.onnx.export (ver exportar_onnx.py del kit).",
            "The model stores its weights in a separate file (for example, modelo.onnx.data). "
            "Export it as a single .onnx file by passing external_data=False to "
            "torch.onnx.export (see exportar_onnx.py in the kit).")
    return info


# --------------------------------------------------------------------------
# Running the model
# --------------------------------------------------------------------------

_ORT_TYPES = {
    "tensor(float)": np.float32,
    "tensor(double)": np.float64,
    "tensor(float16)": np.float16,
}


def run_model(model_bytes, X, ort):
    """Run the ONNX model on X (raw pixels, shape [n, 5600]).

    Returns the predicted probabilities [n, 40] as float64. The output must follow
    the format of the instructions: one column per class, non-negative values and
    rows that sum to 1. Probabilities equal to 0 are allowed.
    """
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    try:
        # Loading from bytes means external weight files can never be resolved.
        sess = ort.InferenceSession(bytes(model_bytes), sess_options=opts,
                                    providers=["CPUExecutionProvider"])
    except Exception as e:
        raise SubmissionError(f"onnxruntime no puede cargar el modelo: {e}",
                              f"onnxruntime cannot load the model: {e}")

    inputs = sess.get_inputs()
    if len(inputs) != 1:
        raise SubmissionError(
            f"El modelo debe tener exactamente 1 entrada y tiene {len(inputs)}.",
            f"The model must have exactly 1 input and it has {len(inputs)}.")
    inp = inputs[0]
    if len(inp.shape) != 2:
        raise SubmissionError(
            f"La entrada debe tener forma [n, {N_FEATURES}] y el modelo espera {inp.shape}.",
            f"The input must have shape [n, {N_FEATURES}] and the model expects {inp.shape}.")
    if isinstance(inp.shape[1], int) and inp.shape[1] != N_FEATURES:
        raise SubmissionError(
            f"La entrada debe tener {N_FEATURES} columnas y el modelo espera {inp.shape[1]}.",
            f"The input must have {N_FEATURES} columns and the model expects {inp.shape[1]}.")
    if inp.type not in _ORT_TYPES:
        raise SubmissionError(
            f"La entrada debe ser float32 y el modelo espera {inp.type}.",
            f"The input must be float32 and the model expects {inp.type}.")
    dtype = _ORT_TYPES[inp.type]

    n = X.shape[0]
    batch = inp.shape[0] if isinstance(inp.shape[0], int) and inp.shape[0] > 0 else n
    Xc = X.astype(dtype)
    outs = []
    try:
        for start in range(0, n, batch):
            chunk = Xc[start:start + batch]
            real = chunk.shape[0]
            if real < batch:  # fixed batch size: pad the last chunk
                chunk = np.concatenate(
                    [chunk, np.zeros((batch - real, X.shape[1]), dtype=dtype)])
            out = sess.run(None, {inp.name: chunk})[0]
            outs.append(np.asarray(out)[:real])
    except SubmissionError:
        raise
    except Exception as e:
        raise SubmissionError(f"Error al ejecutar el modelo: {e}",
                              f"Error while running the model: {e}")

    out = np.concatenate(outs).astype(np.float64)
    if out.ndim != 2 or out.shape != (n, N_CLASSES):
        raise SubmissionError(
            f"La salida debe tener forma [n, {N_CLASSES}] (una columna por clase) "
            f"y el modelo devuelve {list(out.shape)} para n = {n}.",
            f"The output must have shape [n, {N_CLASSES}] (one column per class) "
            f"and the model returns {list(out.shape)} for n = {n}.")
    if not np.all(np.isfinite(out)):
        raise SubmissionError("La salida del modelo contiene NaN o infinitos.",
                              "The model output contains NaN or infinite values.")

    if out.min() < 0 or np.abs(out.sum(axis=1) - 1.0).max() > ROW_SUM_TOL:
        raise SubmissionError(
            "La salida deben ser probabilidades: valores no negativos y cada fila "
            "debe sumar 1 (por ejemplo, aplicando softmax al final del modelo).",
            "The output must be probabilities: non-negative values and each row "
            "must sum to 1 (for example, applying softmax at the end of the model).")
    return out


# --------------------------------------------------------------------------
# Metrics (same definitions as in the competition instructions)
# --------------------------------------------------------------------------

def metrics(probs, y):
    y = np.asarray(y).astype(np.int64).ravel()
    order = np.argsort(-probs, axis=1, kind="stable")
    acc = float(np.mean(order[:, 0] == y))
    top3 = float(np.mean((order[:, :3] == y[:, None]).any(axis=1)))
    m1 = 0.7 * acc + 0.3 * top3
    p_correct = probs[np.arange(len(y)), y]
    if np.any(p_correct == 0):  # -log 0 = inf
        m2 = M2_INFINITE + (1.0 - m1)
    else:
        m2 = float(-np.mean(np.log(p_correct)))
    return {"m1": m1, "m2": m2}
