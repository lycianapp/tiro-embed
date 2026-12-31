"""Answer a question using only passages from the presentation's fictional case."""

import base64
import os
import re
from pathlib import Path

import numpy as np
from llama_cpp import Llama

CHAT_MODEL = Path(os.getenv(
    "TIRO_DEMO_LLM",
    str(Path.home() / "Library/Application Support/Tiro/models/llm/gemma-4-12b-it-Q4_K_M.gguf"),
))
DOCUMENTS = {
    "01": "İddianame",
    "02": "Olay yeri inceleme tutanağı",
    "03": "Otopsi raporu",
    "04": "Mehmet Yıldız'ın ifadesi",
    "05": "Meryem Demirci'nin ifadesi",
    "06": "Hülya Hatun'un ifadesi",
    "07": "Müfettiş raporu",
}


class CaseChat:
    def __init__(self, dataset, encoder):
        self.encoder = encoder
        self.passages = dataset["passages"]
        packed = dataset["models"][1]["passages"]
        self.vectors = np.frombuffer(base64.b64decode(packed), dtype="<f4").reshape(len(self.passages), 1024)
        self.llm = None
        self.gpu_layers = -1

    def close(self):
        if self.llm is not None:
            self.llm.close()
            self.llm = None

    def retrieve(self, question):
        vector = self.encoder.encode(question)["vec"]
        order = np.argsort(-(self.vectors @ vector), kind="stable")[:4]
        return [self.passages[i] for i in order]

    def answer(self, question, passages):
        sources = [p["pid"] for p in passages]
        context = "\n\n".join(
            f"[{p['pid']}] {DOCUMENTS[p['pid'][:2]]}\n{p['text']}" for p in passages
        )
        prompt = (
            "Doğu Ekspresi adlı kurgusal dosyadaki soruyu aşağıdaki belge parçalarına göre yanıtla. "
            "İfade tutanaklarında konuşanın adı başlıkta yazıyor. "
            "Yalnızca belgelerdeki bilgileri kullan. Kısa ve doğrudan Türkçe yanıt ver. "
            "Cevabın sonuna kullandığın belge parçasının köşeli parantez içindeki numarasını ekle. "
            "İstenen bilgiyi belgelerde bulamazsan sadece 'Bu parçalarda yanıtı bulamadım.' yaz.\n\n"
            f"{context}\n\nSoru: {question}"
        )
        if not CHAT_MODEL.is_file():
            return None
        try:
            reply = self.complete(prompt)
        except (RuntimeError, ValueError):
            if not self.gpu_layers:
                raise
            self.close()
            self.gpu_layers = 0
            reply = self.complete(prompt)
        text = reply["message"]["content"] or ""
        citations = re.findall(r"\[(\d+\.\d+)\]", text)
        if reply["finish_reason"] == "stop" and text.strip() and set(citations) <= set(sources):
            return text.strip().replace(chr(8212), ",")
        return None

    def complete(self, prompt):
        if self.llm is None:
            self.llm = Llama(
                model_path=str(CHAT_MODEL), n_ctx=3072, n_batch=128, n_ubatch=128,
                n_threads=4, n_threads_batch=4, n_gpu_layers=self.gpu_layers,
                offload_kqv=bool(self.gpu_layers), op_offload=bool(self.gpu_layers), verbose=False,
            )
        return self.llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}], temperature=0, max_tokens=120,
        )["choices"][0]
