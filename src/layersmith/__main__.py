import argparse

from .view import compare


def main():
    p = argparse.ArgumentParser(prog="layersmith", description="Compare how Hugging Face language models are built.")
    p.add_argument("models", nargs="+", help="Hugging Face names, for example distilgpt2 Qwen/Qwen3-0.6B")
    p.add_argument("--port", type=int, help="port on this computer (default 8765, or the next free one)")
    p.add_argument("--part", choices=["all", "attention", "mlp"], default="all")
    p.add_argument("--save", help="write a .png, .svg, .pdf or .html file instead of opening the browser")
    a = p.parse_args()
    compare(a.models, localhost=not a.save, port=a.port if not a.save else None, part=a.part, save=a.save)


if __name__ == "__main__":
    main()
