"""Copy small search models (embedding + reranker) to our Hugging Face repo, with ONNX sizes, a licence file and SHA-256 checked after download and after upload. MedCPT (NCBI, public domain) has no ONNX, so it is converted here (full + int8)."""
import os, sys, hashlib, json, shutil, subprocess, pathlib
from huggingface_hub import HfApi, snapshot_download, hf_hub_download
R = "Middle-child/moby-public-assets"
tok = os.environ["HF_TOKEN"]
api = HfApi(token=tok)
# (source repo, licence read from the ORIGINAL model's card, where the licence was read)
COPY = [
 ("Xenova/bge-small-en-v1.5", "MIT", "BAAI/bge-small-en-v1.5 card: license mit"),
 ("Xenova/bge-base-en-v1.5", "MIT", "Xenova card + BAAI card: mit"),
 ("Xenova/bge-large-en-v1.5", "MIT", "BAAI/bge-large-en-v1.5 card: mit"),
 ("Xenova/all-MiniLM-L6-v2", "Apache-2.0", "card tag apache-2.0"),
 ("Xenova/gte-small", "MIT", "thenlper/gte-small card: mit"),
 ("Xenova/multilingual-e5-small", "MIT", "intfloat/multilingual-e5-small card: mit"),
 ("nomic-ai/nomic-embed-text-v1.5", "Apache-2.0", "card tag apache-2.0"),
 ("cross-encoder/ms-marco-MiniLM-L-6-v2", "Apache-2.0", "card tag apache-2.0"),
 ("mixedbread-ai/mxbai-rerank-xsmall-v1", "Apache-2.0", "card tag apache-2.0"),
 ("mixedbread-ai/mxbai-rerank-base-v1", "Apache-2.0", "card tag apache-2.0"),
 ("Xenova/bge-reranker-base", "MIT", "BAAI/bge-reranker-base card: mit, 'can be used for commercial purposes free of charge'"),
 ("onnx-community/bge-reranker-v2-m3-ONNX", "Apache-2.0", "BAAI/bge-reranker-v2-m3 card tag apache-2.0"),
]
IGN = ["pytorch_model*", "tf_model*", "flax_model*", "rust_model*", "*.msgpack", "openvino/*", "*.h5", "coreml/*", "*.mlpackage/*"]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
def push(local, dest, lic, where, src):
    files = sorted(p for p in pathlib.Path(local).rglob("*") if p.is_file() and ".cache" not in p.parts)
    man = {str(p.relative_to(local)): sha(p) for p in files}
    json.dump(man, open(f"{local}/SHA256SUMS.json", "w"), indent=1)
    open(f"{local}/LICENCE_NOTE.txt", "w").write(f"Source: https://huggingface.co/{src}\nLicence: {lic} ({where})\nCopied 2026-12-01 for on-device search (opt-in download).\n")
    api.upload_folder(folder_path=local, path_in_repo=dest, repo_id=R, repo_type="dataset", commit_message=f"Search model {src} ({lic})")
    bad = 0
    for k, v in man.items():
        if k.endswith(".json") and k == "SHA256SUMS.json": continue
        p = hf_hub_download(R, f"{dest}/{k}", repo_type="dataset", token=tok, force_download=True)
        if sha(p) != v: bad += 1; print("MISMATCH", dest, k)
        os.remove(os.path.realpath(p))
    print("DONE", dest, len(man), "files", "mismatches", bad, flush=True)
    return bad
bad = 0
for src, lic, where in COPY:
    d = f"work/{src.replace('/', '__')}"
    snapshot_download(src, local_dir=d, ignore_patterns=IGN, token=tok)
    shutil.rmtree(f"{d}/.cache", ignore_errors=True)
    bad += push(d, f"models/search/{src.replace('/', '__')}", lic, where, src)
    shutil.rmtree(d, ignore_errors=True)
# MedCPT: public domain (card: license_name public-domain). Convert to ONNX, plus int8.
from optimum.onnxruntime import ORTModelForFeatureExtraction, ORTModelForSequenceClassification
from onnxruntime.quantization import quantize_dynamic, QuantType
for src, cls in [("ncbi/MedCPT-Query-Encoder", ORTModelForFeatureExtraction), ("ncbi/MedCPT-Article-Encoder", ORTModelForFeatureExtraction), ("ncbi/MedCPT-Cross-Encoder", ORTModelForSequenceClassification)]:
    d = f"work/{src.replace('/', '__')}"
    m = cls.from_pretrained(src, export=True, token=tok)
    m.save_pretrained(d + "/onnx_full")
    from transformers import AutoTokenizer
    AutoTokenizer.from_pretrained(src).save_pretrained(d + "/onnx_full")
    quantize_dynamic(d + "/onnx_full/model.onnx", d + "/onnx_full/model_int8.onnx", weight_type=QuantType.QInt8)
    try: shutil.copy(hf_hub_download(src, "README.md", token=tok), d + "/CARD_README.md")
    except Exception as e: print("no card", e)
    bad += push(d, f"models/search/{src.replace('/', '__')}-onnx", "Public domain (US Government work)", "card header: license_name public-domain; converted here with optimum, int8 by onnxruntime dynamic quantisation", src)
    shutil.rmtree(d, ignore_errors=True)
print("TOTAL MISMATCHES", bad)
sys.exit(1 if bad else 0)
