"""Compile scripts/conv.wat and embed it in demo/c4.js. Only needed after editing conv.wat:
    uv run --with wasmtime python scripts/embed_wasm.py"""
import base64, pathlib, re
import wasmtime
root = pathlib.Path(__file__).resolve().parent.parent
b = base64.b64encode(bytes(wasmtime.wat2wasm((root / "scripts/conv.wat").read_text()))).decode()
f = root / "demo/c4.js"
s, n = re.subn(r'const CONV_WASM = "[^"]*";', f'const CONV_WASM = "{b}";', f.read_text())
assert n == 1
f.write_text(s)
print(len(b), "characters")
