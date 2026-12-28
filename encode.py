"""Extract frozen activations using Tiro's native CPU runtime, one text at a time."""

import argparse
import ctypes as c
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("GGML_METAL_DEVICES", "0")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
import llama_cpp as lc
import llama_cpp.llama_cpp as core
import numpy as np

from checkpoint import BASE, NORM, ROOT, Checkpoint, fingerprint

# The three tensors reconstruct the input to the last layer normalization.
DIMS = {b"ffn_gelu-23": 4096, b"ffn_inp-23": 1024, b"ffn_out-23": 1024}


class Encoder:
    def __init__(self, path=BASE, capture=False):
        self.capture = capture
        self.values = {}
        default = core.llama_context_default_params

        def params():
            p = default()
            if capture:
                p.cb_eval = self.hook
            return p

        if capture:
            self.setup()
        with patch.object(core, "llama_context_default_params", params):
            self.model = lc.Llama(
                model_path=str(path),
                embedding=True,
                pooling_type=-1,
                n_ctx=512,
                n_batch=512,
                n_threads=8,
                n_gpu_layers=0,
                op_offload=False,
                offload_kqv=False,
                verbose=False,
            )
        if self.model._ctx.memory is None:
            self.model._ctx.kv_cache_clear = lambda: None
        if self.model.metadata.get("bert.pooling_type") != "2":
            raise ValueError("BGE-M3 requires CLS pooling")

    def setup(self):
        lib = c.CDLL(str(Path(lc.__file__).parent / "lib/libggml-base.dylib"))
        lib.ggml_get_name.argtypes = [c.c_void_p]
        lib.ggml_get_name.restype = c.c_char_p
        lib.ggml_nbytes.argtypes = [c.c_void_p]
        lib.ggml_nbytes.restype = c.c_size_t
        lib.ggml_backend_tensor_get.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t, c.c_size_t]
        lib.ggml_backend_tensor_get.restype = None

        @core.ggml_backend_sched_eval_callback
        def callback(t, ask, _):
            name = lib.ggml_get_name(t)
            if ask:
                return name in DIMS
            if name in DIMS:
                vector = np.empty(DIMS[name], dtype="f4")
                if lib.ggml_nbytes(t) < vector.nbytes:
                    return False
                lib.ggml_backend_tensor_get(t, vector.ctypes.data, 0, vector.nbytes)
                self.values[name] = vector
            return True

        self.hook = callback

    def encode(self, text):
        self.values.clear()
        tokens = self.model.tokenize(text.encode(), add_bos=False, special=False)
        if len(tokens) > 504:
            raise ValueError("Overlong passage, split before encoding")
        start = time.perf_counter()
        v = np.asarray(self.model.create_embedding(text)["data"][0]["embedding"], dtype="f4")
        duration = time.perf_counter() - start
        if v.shape != (1024,) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-6:
            raise ValueError("Invalid embedding")
        result = {"vec": v / np.linalg.norm(v), "tokens": len(tokens), "duration": duration}
        if self.capture:
            x = self.values[b"ffn_gelu-23"]
            z = self.values[b"ffn_inp-23"] + self.values[b"ffn_out-23"]
            result.update(x=x, z=z)
        return result

    def close(self):
        self.model.close()


def texts(cases):
    # The same query wording can occur in several cases within one split.
    return list(
        dict.fromkeys(
            t
            for case in cases
            for t in [p["text"] for p in case["passages"]] + [q["query"] for q in case["queries"]]
        )
    )


def validate(cp, row):
    z = row["z"]
    y = (z - z.mean()) / np.sqrt(z.var() + 1e-5) * cp.get(NORM + "weight") + cp.get(NORM + "bias")
    cosine = float(np.dot(y / np.linalg.norm(y), row["vec"]))
    if cosine < 0.99999:
        raise ValueError(f"CLS reconstruction error: cosine {cosine}")
    return cosine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=BASE)
    ap.add_argument("--output", type=Path, default=ROOT / "base.npz")
    ap.add_argument("--capture", action="store_true")
    ap.add_argument("--test-only", action="store_true")
    args = ap.parse_args()
    src = ROOT / "cases.jsonl"
    cases = [json.loads(l) for l in src.read_text().splitlines()]
    if args.test_only:
        cases = [r for r in cases if r["split"] == "test"]
    samples = texts(cases)
    enc = Encoder(args.model, args.capture)
    cp = Checkpoint(args.model) if args.capture else None
    start = time.perf_counter()
    rows = []
    try:
        for i, t in enumerate(samples):
            row = enc.encode(t)
            if cp and i == 0:
                print("Reconstructed CLS cosine", validate(cp, row))
            rows.append(row)
            if i % 50 == 0:
                print(
                    f"{i + 1}/{len(samples)} texts in {time.perf_counter() - start:.1f} s", flush=True
                )
    finally:
        enc.close()
    arrays = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    np.savez(
        args.output,
        **arrays,
        texts=samples,
        data_sha=fingerprint(src),
        model_sha=fingerprint(args.model),
    )
    print("Wrote", args.output, "max tokens", arrays["tokens"].max())


if __name__ == "__main__":
    main()
