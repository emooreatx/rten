# rten (Python)

Python bindings for [RTen](https://github.com/robertknight/rten), a machine
learning runtime for models in ONNX format.

## Usage

```python
import numpy as np
import rten

model = rten.Model("model.onnx")  # `.rten` models work too

for input in model.get_inputs():
    print(input.name, input.type, input.shape)

outputs = model.run(None, {"input": np.zeros((1, 3, 224, 224), np.float32)})
```

`Model.run` takes a list of output names, or `None` for all of the model's
outputs, and a dict mapping input names to numpy arrays. It returns a list of
numpy arrays.

Inputs and outputs can also refer to nodes inside the model, which is useful
when debugging:

```python
outputs = model.run(["/encoder/Add_output_0"], feed)
```

## Porting from ONNX Runtime

The API mirrors ONNX Runtime's, so most scripts need only the import and the
class name changed:

```python
session = ort.InferenceSession("model.onnx")  # ONNX Runtime
model = rten.Model("model.onnx")              # RTen
```

`run`, `get_inputs` and `get_outputs` work the same way, and `NodeArg` exposes
the same `name`, `type` and `shape` attributes. `providers` is accepted and
ignored, since RTen runs models on the CPU.

Differences to be aware of:

- `NodeArg.type` names element types the way Rust does, so a float tensor is
  `"tensor(f32)"` rather than ONNX Runtime's `"tensor(float)"`.

- RTen represents `int64` and `bool` tensors as `int32`, and `float64` tensors
  as `float32`. Inputs in those dtypes are converted for you, but **outputs that
  a model declares as `int64` or `bool` come back as `int32`**, and
  `get_inputs()` / `get_outputs()` report them as `tensor(i32)`. An `int64`
  input containing a value too large for `int32` raises `OverflowError`.

- `float16` inputs are not supported. Convert them with
  `array.astype(np.float32)`.

- Models with sequence outputs are not supported yet.

- There is no `SessionOptions`, `RunOptions` or `IOBinding` equivalent yet. The
  thread count can be set for the whole process with the `RTEN_NUM_THREADS`
  environment variable.

Errors that RTen reports when loading or running a model raise `rten.RtenError`.

## Development

The bindings are built with [maturin](https://www.maturin.rs). To build and
install them into the active virtualenv:

```sh
pip install maturin pytest onnx numpy
maturin develop
pytest tests
```

Builds always use Cargo's release profile, configured in `pyproject.toml`. An
unoptimized build of the runtime is too slow to be useful.
