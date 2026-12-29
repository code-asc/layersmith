<h1>
  <img src="docs/logo.svg" alt="layersmith" height="100">
</h1>

Look at how Hugging Face language models are built, side by side.

**[Try the live demo](https://code-asc.github.io/layersmith/)**, nothing to install.

![A tour of layersmith: zoom in, click a step, reorder models, dark mode, blocks and memory](docs/tour.gif)

Or as a still picture, here the MLP of the same four models:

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

### Models that need a token

Some models, such as Llama and Gemma, are gated. To load one by name:

1. Open its page on [huggingface.co](https://huggingface.co) and accept the terms.
2. Make a token with read access at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
3. Set it as `HF_TOKEN` before you start Python, Jupyter or `layersmith`:

```bash
export HF_TOKEN="hf_..."          # macOS and Linux
$env:HF_TOKEN = "hf_..."          # Windows PowerShell
```

Forgot to set it? On localhost, click **Settings** and paste the token there. It is **only valid for this session**:
it stays in memory, is used when you add a model, and is gone when layersmith stops. You can set other variables there too.

Running `hf auth login` once works too. Open models, such as `distilgpt2` and `Qwen/Qwen3-0.6B`, need no
token. Keep the token out of your code and notebooks. layersmith does not put it in the files it saves.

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
compare([gpt, qwen], save="stats.csv")      # or .md for a table, .json for everything
```

Or read them in Python. `inspect_model` takes a loaded model or a name:

```python
from layersmith import inspect_model

info = inspect_model(qwen)
for name, value, _ in info["facts"]["Sizes"]:
    print(name, value)
for number, block in enumerate(info["blocks"]):
    print(number, block["attn"], block["mlp"], block["zeros"], block["move"])
```

### Dark pictures

```python
compare([gpt, qwen], picture=True, part="attention", theme="dark", save="attention.png")
```

![The attention of four models in dark colours](docs/attention-dark.png)

### See the progress

Large models can take a while to run and check. This shows a bar for each one:

```python
compare([gpt, qwen], progress=True)
```

```
distilgpt2: 100%|██████████| 00:00, done
Qwen3-0.6B:  61%|██████    | 00:01, checking the weights
```

`inspect_model(qwen, progress=True)` works too. Downloads have their own bar from Hugging Face.

### From a terminal

```bash
layersmith distilgpt2 Qwen/Qwen3-0.6B
layersmith distilgpt2 Qwen/Qwen3-0.6B --part mlp --save mlp.png
layersmith distilgpt2 Qwen/Qwen3-0.6B --save stats.md
layersmith distilgpt2 Qwen/Qwen3-0.6B --progress
layersmith --help
```

## What you can do in the page

![The interactive page with one step selected](docs/page.png)

- Look at the whole model, only attention, or only the MLP.
- Highlight what is built differently from any model you pick, or hide what is the same.
- Click a box to see what the step does, its name in the code and its sizes, for every model.
- Click a square to look at another block. Orange squares are blocks built differently.
- Put the models in the order you want: drag a model's name, or use the arrows next to it.
  In the other views, drag the names at the top.
- On localhost: search Hugging Face and add another model, with its size shown before you download it. Enter a token for gated models under **Settings**, or save the page as one file.
  What you type in the search box is sent to Hugging Face.

### Light and dark

**Auto** follows your system. **Light** and **Dark** stay as you set them. `theme="dark"` picks one from Python.

![The whole model in dark mode](docs/page-dark.png)

### Blocks

One bar for each block, with every model on the same scale. Click a bar to open that block.
Here the MLPs of blocks 8 to 15 were made smaller, and in blocks 18 to 23 half of one MLP layer was set to zero.

![The Blocks view for a model before and after pruning](docs/blocks.png)

| Chart | What it tells you |
|---|---|
| Weights in each block | Where the size is, and which blocks were cut |
| How far each block moves a token | The size of the change a block makes, next to the token coming in |
| Usual size of a weight | Blocks whose weights are much larger or smaller than the rest |
| Weights that are exactly zero | Pruning that zeroes weights but keeps the sizes |

"How far each block moves a token" comes from 4 fixed test tokens, not from real text. Use it to find
blocks to look at, not to decide which ones to remove.

### Stats and memory

Stats lists the design, the sizes, the memory, the work for one new token, and whether any weights are NaN or
infinite. Below that you can pick a length, a batch and a precision to see what a model needs to run.

![Memory for four models at the chosen length and batch](docs/memory.png)

## Options

| Option | What it does |
|---|---|
| `part="attention"` or `"mlp"` | Start with only that part |
| `block=2` | Start at block 2 |
| `sizes=True` | Show the size of the result after each step |
| `theme="dark"` or `"light"` | Colours of the page or picture. The default, `"auto"`, follows your system; pictures are light |
| `save="mlp.png"` | Also save a file: `.png`, `.svg`, `.pdf`, `.html`, `.json`, `.csv` or `.md` |
| `port=9000` | Use your own port with `localhost=True` |
| `height=900` | Height of the notebook view in pixels |
| `progress=True` | Show a progress bar for each model. Off by default |

## Good to know

- It is made for text models that `AutoModelForCausalLM` can load.
- Steps that do not depend on each other (Q, K and V, or gate and up) are drawn on one row.
- PyTorch often runs the whole softmax step as one call. Then it is one box here too.
- The weights have to be in memory, so a model needs about as much free RAM as its files take on disk.
- Multiply-adds count the weight matrices one token passes through. In a mixture of experts only the chosen experts count.
- For compressed attention (MLA), as in DeepSeek, the KV cache counts the compressed vectors. Programs that store
  full K and V, such as older `transformers` versions, need more. Blocks without attention, as in Mamba, hold a small state that is not counted.
- For a part it does not recognise, it lists the layers in the order they ran.

## Working on the code

```bash
uv sync
uv run pytest
```

- `src/layersmith/view/` reads and draws models. It never changes one.
- `python tools/build_demo.py` rebuilds the live demo in `docs/`.
- New kinds of tools get their own folder next to `view/`.

## License

[MIT](LICENSE)
