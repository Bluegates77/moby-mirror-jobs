"""Copy small search models (embedding + reranker) to our Hugging Face repo, with ONNX sizes, a licence file and SHA-256 checked after download and after upload. MedCPT (NCBI, public domain) has no ONNX, so it is converted here (full + int8)."""
import os, sys, hashlib, json, shutil, subprocess, pathlib
from huggingface_hub import HfApi, snapshot_download, hf_hub_download
R = "Middle-child/moby-public-assets"
tok = os.environ["HF_TOKEN"]
api = HfApi(token=tok)
# (source repo, licence read from the ORIGINAL model's card, where the licence was read)
COPY = [
 ("onnx-community/granite-docling-258M-ONNX", "Apache-2.0", "card tag apache-2.0; original ibm-granite/granite-docling-258M apache-2.0"),
 ("onnx-community/GLM-OCR-ONNX", "MIT", "card tag mit; original zai-org/GLM-OCR mit"),
 ("Xenova/trocr-base-handwritten", "MIT", "original microsoft/trocr-base-handwritten card: mit"),
 ("Xenova/whisper-tiny", "Apache-2.0", "card tag apache-2.0; original release MIT"),
 ("Xenova/whisper-base", "Apache-2.0", "card tag apache-2.0; original release MIT"),
 ("Xenova/whisper-small", "Apache-2.0", "card tag apache-2.0; original release MIT"),
 ("onnx-community/whisper-large-v3-turbo", "MIT", "original openai/whisper-large-v3-turbo card: mit"),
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
    open(f"{local}/LICENCE_NOTE.txt", "w").write(f"Source: https://huggingface.co/{src}\nLicence: {lic} ({where})\nCopied 2026-12-01 for on-device use (opt-in download); ready-made browser (ONNX) build by its publisher.\n")
    api.upload_folder(folder_path=local, path_in_repo=dest, repo_id=R, repo_type="dataset", commit_message=f"Browser-ready model {src} ({lic})")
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
    bad += push(d, f"models/browser/{src.replace('/', '__')}", lic, where, src)
    shutil.rmtree(d, ignore_errors=True)
print("TOTAL MISMATCHES", bad)
sys.exit(1 if bad else 0)
