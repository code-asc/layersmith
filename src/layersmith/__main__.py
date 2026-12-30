import argparse
import sys

from . import __version__
from .view import compare


def main():
    p = argparse.ArgumentParser(prog="layersmith", description="Compare how Hugging Face language models are built.",
                                epilog="Gated models, such as Llama and Gemma, need the HF_TOKEN environment variable.")
    p.add_argument("models", nargs="+", help="Hugging Face names, for example distilgpt2 Qwen/Qwen3-0.6B")
    p.add_argument("--port", type=int, help="port on this computer (default 8765, or the next free one)")
    p.add_argument("--part", choices=["all", "attention", "mlp"], default="all")
    p.add_argument("--block", type=int, default=0, help="which block to show first")
    p.add_argument("--sizes", action="store_true", help="show the size of the result after each step")
    p.add_argument("--no-params", action="store_true", help="hide the number of parameters")
    p.add_argument("--bits", type=int, choices=[32, 16, 8, 4], help="work out the memory for weights of this size (default: as loaded)")
    p.add_argument("--theme", choices=["auto", "light", "dark"], default="auto")
    p.add_argument("--save", help="write a .png, .svg, .pdf, .html, .json, .csv or .md file instead of opening the browser")
    p.add_argument("--code", action="store_true", help="also put code that is not from transformers or PyTorch in a saved page")
    p.add_argument("--progress", action="store_true", help="show a progress bar for each model")
    p.add_argument("--version", action="version", version=__version__)
    a = p.parse_args()
    if a.save and a.port is not None:
        p.error("--port does nothing together with --save")
    try:
        compare(a.models, localhost=not a.save, port=a.port, part=a.part, block=a.block, sizes=a.sizes, params=not a.no_params, bits=a.bits,
                theme=a.theme, save=a.save, progress=a.progress, code=a.code)
    except (OSError, ValueError, RuntimeError) as e:
        sys.exit(f"layersmith: {e}")


if __name__ == "__main__":
    main()
