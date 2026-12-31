"""Read the target tensors and merge a last-layer update into a new BGE-M3 Q8 GGUF."""

import hashlib
import os
import shutil
import struct
from pathlib import Path

import numpy as np

BASE = Path(
    os.getenv(
        "TIRO_BGE",
        str(Path.home() / "Library/Application Support/Tiro/models/embedding/bge-m3-Q8_0.gguf"),
    )
)
ROOT = Path(os.getenv("TIRO_EMBED_DIR", "local"))
EXPECTED = "950f4a8e5e19477a6d3c26d2f162233c20002c601f75e4b002e3239997821167"
TARGET = "blk.23.ffn_down.weight"
NORM = "blk.23.layer_output_norm."


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Checkpoint:
    def __init__(self, path=BASE):
        self.path = path
        if fingerprint(path) != EXPECTED:
            raise ValueError("This experiment expects the original Tiro BGE-M3 Q8_0 file")
        tensors = {}
        with path.open("rb") as f:

            def read(fmt):
                return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

            def string():
                return f.read(read("Q")).decode()

            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

            def skip(kind, n=1):
                if kind in sizes:
                    f.seek(sizes[kind] * n, 1)
                elif kind == 8:
                    for _ in range(n):
                        f.seek(read("Q"), 1)
                elif kind == 9:
                    for _ in range(n):
                        skip(read("I"), read("Q"))
                else:
                    raise ValueError("Unsupported GGUF metadata type")

            if f.read(4) != b"GGUF" or read("I") != 3:
                raise ValueError("Expected GGUF v3")
            num, meta = read("Q"), read("Q")
            alignment = 32
            for _ in range(meta):
                key, kind = string(), read("I")
                if key == "general.alignment" and kind == 4:
                    alignment = read("I")
                else:
                    skip(kind)
            for _ in range(num):
                key = string()
                shape = tuple(read("Q") for _ in range(read("I")))[::-1]
                tensors[key] = (shape, read("I"), read("Q"))
            self.start = (f.tell() + alignment - 1) // alignment * alignment
        self.tensors = tensors
        if tensors[TARGET][:2] != ((1024, 4096), 8):
            raise ValueError("Expected BGE-M3 Q8_0 down projection")

    def get(self, key):
        shape, kind, pos = self.tensors[key]
        with self.path.open("rb") as f:
            f.seek(self.start + pos)
            if kind == 0:
                return np.fromfile(f, dtype="<f4", count=np.prod(shape)).reshape(shape)
            if kind != 8:
                raise ValueError("Only float32 and Q8_0 are supported")
            blocks = np.fromfile(f, dtype="u1", count=np.prod(shape) // 32 * 34).reshape(-1, 34)
        scales = blocks[:, :2].view("<f2").astype("f4")
        return (blocks[:, 2:].view("i1") * scales).reshape(shape)

    def export(self, path, delta):
        if path.resolve() == self.path.resolve() or path.is_symlink():
            raise ValueError("Choose a separate, versioned output path")
        weights = self.get(TARGET)
        if weights.shape != delta.shape or not np.isfinite(delta).all():
            raise ValueError("Invalid down projection delta")
        matrix = (weights + delta).reshape(-1, 32)
        scale = np.max(np.abs(matrix), axis=1, keepdims=True) / 127
        codes = np.rint(matrix / np.where(scale, scale, 1)).clip(-127, 127).astype("i1")
        packed = np.empty((len(scale), 34), dtype="u1")
        packed[:, :2] = scale.astype("<f2").view("u1")
        packed[:, 2:] = codes.view("u1")
        temp = path.with_suffix(".partial")
        with self.path.open("rb") as src, temp.open("xb") as out:
            shutil.copyfileobj(src, out)
            out.seek(self.start + self.tensors[TARGET][2])
            packed.tofile(out)
        temp.replace(path)
