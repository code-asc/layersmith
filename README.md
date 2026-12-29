# layersmith

Look at how Hugging Face language models are built, side by side.

![The MLP of four models next to each other](docs/mlp.png)

layersmith runs each model once on 4 tokens and writes down the steps it takes, including the
ones inside attention and the MLP. The drawing shows what really ran, in the order it ran, so it
also works for models you have changed yourself, such as pruned ones. Your models are not changed.

## Install

Clone this repository, then run this in its folder:

```bash
pip install .
```

You need Python 3.10 or newer.

## Quick start

```python
from layersmith import compare

compare(["distilgpt2", "Qwen/Qwen3-0.6B"])
```

In a notebook the interactive view appears under the cell. In a script it opens in your browser.

## Three ways to look

| What you want | Code |
|---|---|
| Interactive view under the notebook cell | `compare(models)` |
| A still picture | `compare(models, picture=True)` |
| A page in your browser | `compare(models, localhost=True)` |

The browser page opens at `http://127.0.0.1:8765`, or the next free port. It only listens on your
own computer. Stop it with `layersmith.stop()`.

## Examples

### Models you already loaded

```python
from transformers import AutoModelForCausalLM
from layersmith import compare

gpt = AutoModelForCausalLM.from_pretrained("distilgpt2")
qwen = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B")

compare({"DistilGPT2": gpt, "Qwen3 0.6B": qwen})
```

### Before and after pruning

This makes the MLP of block 2 smaller, then compares the two. Changed sizes turn orange.
It keeps the first 2,048 neurons only to have something to show. Real pruning picks them with care.

```python
import copy
import torch
from torch import nn

pruned = copy.deepcopy(qwen)
mlp = pruned.model.layers[2].mlp
keep = 2048

def smaller(layer, rows=None, cols=None):
    weight = layer.weight[:rows, :cols].detach().clone()
    new = nn.Linear(weight.shape[1], weight.shape[0], bias=False, dtype=weight.dtype, device=weight.device)
    new.weight = nn.Parameter(weight)
    return new

mlp.gate_proj = smaller(mlp.gate_proj, rows=keep)
mlp.up_proj = smaller(mlp.up_proj, rows=keep)
mlp.down_proj = smaller(mlp.down_proj, cols=keep)

compare({"Original": qwen, "Pruned": pruned}, part="mlp", block=2)
```

### A picture for your notes

```python
compare([gpt, qwen], picture=True, part="attention", save="attention.png")
```

### In the browser, on your own port

```python
from layersmith import stop

compare([gpt, qwen], localhost=True, port=9000)
stop()          # when you are done
```

### One file to send to someone

```python
compare([gpt, qwen], save="comparison.html")
```

### The numbers, without a drawing

```python
from layersmith import inspect_model

info = inspect_model(qwen)
for name, value, _ in info["facts"]["Sizes"]:
    print(name, value)
```

### From a terminal

```bash
layersmith distilgpt2 Qwen/Qwen3-0.6B
layersmith distilgpt2 Qwen/Qwen3-0.6B --part mlp --save mlp.png
```

## What you can do in the page

![The interactive page with one step selected](docs/page.png)

- Look at the whole model, only attention, or only the MLP.
- Highlight what is built differently from any model you pick, or hide what is the same.
- Read the differences and the stats: sizes, memory, KV cache, where the weights are.
- Click a box to see what the step does, its name in the code and its sizes, for every model.
- Click a square to look at another block. Orange squares are blocks built differently.
- On localhost: add another model by name, save a picture, or save the page as one file.

## Options

| Option | What it does |
|---|---|
| `part="attention"` or `"mlp"` | Start with only that part |
| `block=2` | Start at block 2 |
| `sizes=True` | Show the size of the result after each step |
| `save="mlp.png"` | Also save a file: `.png`, `.svg`, `.pdf` or `.html` |
| `port=9000` | Use your own port with `localhost=True` |
| `height=900` | Height of the notebook view in pixels |

## Good to know

- It is made for text models that `AutoModelForCausalLM` can load.
- Steps that do not depend on each other (Q, K and V, or gate and up) are drawn on one row.
- PyTorch often runs the whole softmax step as one call. Then it is one box here too.
- For a part it does not recognise, it lists the layers in the order they ran.

## Working on the code

```bash
uv sync
uv run pytest
```

- `src/layersmith/view/` reads and draws models. It never changes one.
- New kinds of tools get their own folder next to `view/`.
