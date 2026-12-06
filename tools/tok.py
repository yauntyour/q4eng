#!/usr/bin/env python3
"""Tokenizer bridge for q4chat: encode/decode via tokenizer-compat/tokenizer.json."""
import sys

from tokenizers import Tokenizer


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit("usage: tok.py encode|decode MODEL_DIR < input")
    mode, model_dir = sys.argv[1], sys.argv[2]
    text = sys.stdin.buffer.read().decode("utf-8")
    tok = Tokenizer.from_file(model_dir + "/tokenizer-compat/tokenizer.json")
    if mode == "encode":
        ids = tok.encode(text, add_special_tokens=False).ids
        sys.stdout.write(",".join(str(i) for i in ids))
    elif mode == "decode":
        ids = [int(x) for x in text.split(",") if x.strip() != ""]
        sys.stdout.write(tok.decode(ids))
    else:
        sys.exit("bad mode")


if __name__ == "__main__":
    main()
