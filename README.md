<h1>
  <img src="docs/logo.svg" alt="layersmith" height="100">
</h1>

Look at how Hugging Face language models are built, side by side.

**[Try the live demo](https://code-asc.github.io/layersmith/)**, nothing to install.

![A tour of layersmith: search for a model, watch it download, zoom in, click a step, reorder, dark mode, blocks and memory](docs/tour.gif)

Or as a still picture, here the MLP of the same four models:

![The MLP of four models next to each other](docs/mlp.png)

layersmith runs each model once on 4 tokens and writes down the steps it takes, including the
ones inside attention and the MLP. The drawing shows what really ran, in the order it ran, so it
also works for models you have changed yourself, such as pruned ones. Your models are not changed.

## Install

```bash
pip install layersmith
```

With uv, use `uv add layersmith`. You need Python 3.10 or newer.

### Models that need a token

Some models, such as Llama and Gemma, are gated. To load one by name:

1. Open its page on [huggingface.co](https://huggingface.co) and accept the terms.
2. Make a token with read access at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
3. Set it as `HF_TOKEN` before you start Python, Jupyter or `layersmith`:

```bash
export HF_TOKEN="hf_..."          # macOS and Linux
$env:HF_TOKEN = "hf_..."          # Windows PowerShell
```

Forgot to set it? Paste it into the [Settings](#settings-for-this-session) of the localhost page instead.

Running `hf auth login` once works too. Open models, such as `distilgpt2` and `Qwen/Qwen3-0.6B`, need no
token. Keep the token out of your code and notebooks. layersmith does not put it in the files it saves.

## Quick start

```python
from layersmith import compare

compare(["distilgpt2", "Qwen/Qwen3-0.6B"])
```

In a notebook the interactive view appears under the cell. In a script it opens in your browser.

To search for models and add them from the page, open it on localhost:

```python
compare(["distilgpt2"], localhost=True)
```

## Three ways to look

| What you want | Code |
|---|---|
| Interactive view under the notebook cell | `compare(models)` |
| A still picture | `compare(models, picture=True)` |
| A page in your browser, where you can also add models | `compare(models, localhost=True)` |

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
- Under **Options**: highlight what is built differently from any model you pick, hide what is the same, or show the magnitude, L1 and L2 norm of each block.
- Click a box to see what the step does, its name in the code and its sizes, for every model.
- See how many parameters every layer, every part, every block and the whole model has, and how much memory they take. The size is for the
  type the model was loaded in. Pick 32, 16, 8 or 4-bit under **Options**, **Size in memory** to see what it would be. Click a box for the exact numbers
  of each layer in it.
- Hover over a layer, a part or a block to see what share of the model's memory it takes, of its block, and of all blocks like it together.
- See how the heads share keys and values. Every small frame is one K, V head with the Q heads that use it, and the bold line
  counts them, such as **8 groups × 4 Q heads**.
- See where attention changes inside a model. The title says if a block sees all earlier tokens or only the last ones, and a
  block that takes K and V from an earlier block says which one, as in Gemma 3n and Gemma 4.
- Click a square to look at another block. Orange squares are blocks built differently.
- Put the models in the order you want: drag a model's name, or use the arrows next to it.
  In the other views, drag the names at the top.
- Click **Save** to keep the drawing as a picture. On localhost you can also save the whole page as one file.

### Is the drawing right?

layersmith does not look a model up in a list. It runs 4 tokens and follows them through every block, from its input to its output, so it
also works for a model that came out today. A part is recognised by what it does, not by its name. A part that layersmith does not know
is drawn as a box in the place where it runs, with its layers and where its result goes.

Then it checks the drawing against the model, and shows the result under the name. Click it to see why:

- **Checked**: every step and every weight of each block is drawn, the sizes of K and V are those the model stores, and attention that is
  worked out again from the Q, K and V in the drawing gives the model's own result.
- **Partly read**: something did not add up, and it says what and in which blocks.

How far back a block sees is measured too. layersmith sets the window of the model to 2 for a moment, looks at which tokens each block
really uses, and puts the setting back. If that changes nothing, it runs a text longer than the window. When that would take too long,
the page says that the number comes from the model's settings.

Not everything can be checked. If the scores of the attention are made in an unusual way, the extra step is drawn, but not worked out again.
The page says so for each model. Steps between the layers at the very start and end of a model are drawn, but not checked.

### Add models from Hugging Face

*On localhost.* Type part of a name to search Hugging Face, most downloaded first, or paste a link to a model. Each result shows
its download size, and says if it needs a token or is too big for the memory of your computer. Pick one, then click
**Add model**. Nothing is downloaded before that.

![Searching Hugging Face from the page](docs/search.png)

While a model loads, a small window shows the step it is at, the percentage, how much is downloaded, the speed and the time left.
(With `transformers` 4, a download only shows its total size.)
You can keep using the page: **Hide** shrinks the window to a small status bar in the corner, and a click on it opens the window again.
Loading also goes on when you reload the page. Models are added one at a time.
**Cancel** stops it and deletes the unfinished files. It asks once more before it does.
If a model needs a library that you do not have, such as `timm` for Gemma 3n, it says so before the download starts.
Install it and click **Add model** again. With `transformers` 5 you do not have to restart Python or the notebook.

![The progress of a model that is being downloaded](docs/loading.png)

Models that layersmith cannot open are listed below the others when there is room, with the reason: GGUF and MLX files, 4-bit, 8-bit and
other packed versions, add-ons (LoRA), models that neither write text nor turn it into embeddings, embedding models that need
code of their own, models with a part that reads and a part that writes, and kinds that your version of `transformers` does not know.

### Remove a model

*On localhost, with two or more models.* The box next to a name hides a model, and it stays hidden when you
refresh the page. The **×** removes it from the page. If you loaded it by
name, you can tick a box to delete its downloaded files too, and you see how much space that frees. All your projects share those files, so
layersmith never deletes them unless you tick the box.

![Removing a model, with the choice to delete its files](docs/remove.png)

### Settings for this session

*On localhost.* Click **Settings** to enter your `HF_TOKEN` when you did not set it before you started.
Under **Set another variable** you can enter any other one.

![The settings, after a token was set for this session](docs/settings.png)

Once it is set, the panel says so in green and the button reads **Settings: token set**.
What you enter is **only valid for this session**. It stays in memory on your computer, is only used to search and to load
the models you add, and is gone when layersmith stops. It is never shown again, and never written to a file or a saved page.
Some variables, such as `HF_HOME`, are only read when Python starts, so set those before.

### Light and dark

**Auto** follows your system. **Light** and **Dark** stay as you set them. `theme="dark"` picks one from Python.

![The whole model in dark mode](docs/page-dark.png)

### Blocks

One bar for each block, with every model on the same scale. Click a bar to open that block.
The number on top of a bar is its place in that chart, counted from the lowest or the highest. The table at the end can be sorted by any column.
Here the MLPs of blocks 8 to 15 were made smaller, and in blocks 18 to 23 half of one MLP layer was set to zero.

![The Blocks view for a model before and after pruning](docs/blocks.png)

| Chart | What it tells you |
|---|---|
| Weights in each block | Where the size is, and which blocks were cut |
| How far each block moves a token | The size of the change a block makes, next to the token coming in |
| Magnitude of each block | The L2 norm of every weight tensor in the block, added up: `sum(torch.norm(p) for p in block.parameters())` |
| L1 norm of each block | All its weights added up without their sign, and how much comes from attention and the MLP |
| L2 norm of each block | The root of the sum of its squared weights, and which part causes it. Large weights count for more |
| Usual size of a weight | Blocks whose weights are much larger or smaller than the rest |
| Weights that are exactly zero | Pruning that zeroes weights but keeps the sizes |

The norms cover every weight of the block, as `torch.norm` gives them. The three ways can pick different blocks: a few large numbers in a
norm layer lift the magnitude and the L2 norm, and the grey part of a bar shows when that happens. A block with fewer weights has a lower norm, so compare blocks of the
same size. To see them in the drawing too, turn on **Magnitude**, **L1** or **L2** under **Options**. In Python they are `info["blocks"][0]["magnitude"]`, `["l1"]` and
`["l2"]`, and `["magnitude_parts"]`, `["l1_parts"]` and `["l2_parts"]` hold attention, MLP and the rest.

"How far each block moves a token" comes from 4 fixed test tokens, not from real text. Use it to find
blocks to look at, not to decide which ones to remove.

### Code

The real Python code of every part of a block, next to each other: the block, attention, the MLP, the norms, the functions they call and the
PyTorch layers.

**Block** shows one block from input to output: click a box, such as Attention, and its code opens right there, with the layers and functions
it uses below it. **List** sorts the same code by kind. From the drawing, click a box and then **Show code**.

![The code of the attention of two models](docs/code.png)

The code comes from the packages on your computer, so it is the version that your model really uses. If you replaced the `forward` of a
layer, you see yours. Lines that did not run are faded, for example those for a cache or for cross-attention, because layersmith follows
the model while it runs.

On localhost you see all code. Notebooks and saved pages can be sent to other people, so there it leaves out code that is not from
`transformers` or PyTorch, such as your own. `code=True` puts it in.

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
| `params=False` | Hide the number of parameters and their size |
| `bits=4` | Work out that size for 32, 16, 8 or 4-bit weights. The default is the type the model was loaded in |
| `code=True` | Also show code of your own, or code that came with a model, in notebooks and saved pages |
| `theme="dark"` or `"light"` | Colours of the page or picture. The default, `"auto"`, follows your system; pictures are light |
| `save="mlp.png"` | Also save a file: `.png`, `.svg`, `.pdf`, `.html`, `.json`, `.csv` or `.md` |
| `port=9000` | Use your own port with `localhost=True` |
| `height=900` | Height of the notebook view in pixels |
| `progress=True` | Show a progress bar for each model. Off by default |

## Good to know

- It is made for models that write text, and for embedding models that turn text into numbers, such as
  `sentence-transformers/all-MiniLM-L6-v2` or `sentence-transformers/sentence-t5-base`, if `transformers` can load them. Embedding models are drawn without logits, because they do
  not predict a next token. For models that also take pictures, such as Ministral 3 or
  LLaVA, it draws the part that writes the text.
- Models are kept in Hugging Face's own folder, `~/.cache/huggingface/hub`, not in your virtual environment, so all your projects share them.
  `hf cache ls` lists them and `hf cache rm` removes one. To use another folder, set `HF_HOME` before you start Python.
- The page runs on your own computer. What you type in the search box goes to Hugging Face, together with your token if you
  have set one. Loading a model by name contacts Hugging Face too.
- A download can be larger than the model in memory, because some files store shared weights twice. Stats counts them once.
- Sizes in memory are the weights only: parameters times bits. Real 4 and 8-bit models are a little larger, because some layers usually stay
  in 16-bit and the packing needs a few numbers of its own. Running a model also needs room for the KV cache, which Stats shows.
- Weights that two layers share are counted once, in the first box that uses them. The numbers of the boxes add up to the block.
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

Work on a branch and open a pull request. GitHub then builds the package and runs the tests with the newest and the oldest `transformers`
that layersmith supports. Merge it into `main` when both are green.

- `tests/test_families.py` draws small versions of the most used model families, and each one has to pass its own check. To add a family,
  add its name to the list.
- `src/layersmith/view/` reads and draws models. It leaves them as they were.
- To publish a version, raise the number in `pyproject.toml` and `src/layersmith/__init__.py`, merge that, and make a release on GitHub with the
  tag `v` plus the number. If the tests pass, it goes to PyPI.
- `python tools/build_demo.py` rebuilds the live demo in `docs/`. Llama and Gemma need `HF_TOKEN`.
- New kinds of tools get their own folder next to `view/`.

## License

[MIT](LICENSE)
