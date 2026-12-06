#!/usr/bin/env python3
"""Persistent tokenizer daemon for q4serve (JSON-lines over stdio)."""
import json
import sys

from tokenizers import Tokenizer


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("usage: tokd.py MODEL_DIR")
    tok = Tokenizer.from_file(sys.argv[1] + "/tokenizer-compat/tokenizer.json")
    stdin = sys.stdin
    stdout = sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            op = req.get("op")
            if op == "encode":
                ids = tok.encode(req["text"], add_special_tokens=False).ids
                out = {"ids": ids}
            elif op == "decode":
                out = {"text": tok.decode([int(i) for i in req["ids"]], skip_special_tokens=False)}
            elif op == "ping":
                out = {"pong": True}
            else:
                out = {"error": "bad op"}
        except Exception as e:  # noqa: BLE001
            out = {"error": str(e)}
        stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
        stdout.flush()


if __name__ == "__main__":
    main()
