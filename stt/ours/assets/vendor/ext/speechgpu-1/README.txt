Speech to text on the graphics chip (our own copies; nothing here is fetched from another site at run time).

Engine   *.js except worker.js: from rjwittams/earshot (https://github.com/rjwittams/earshot), commit
         1bbe47eaa50618d6bcc0599a164a4c35a00ba17f, Apache-2.0 (LICENSE-earshot-engine.txt). Compiled from its
         TypeScript with these CHANGES (scripts/speechgpu/ours.patch, modelstore.ts, build.sh):
         - asr.ts: the ONNX Runtime files are no longer taken from a public CDN; the caller may pass the model
           manifest; the calls that asked for persistent storage and deleted other cached models are removed.
         - ort.ts: uses the copy of ONNX Runtime Web beside it.
         - modelstore.ts: replaced by our own (reads the model files the site already downloaded and checked).
worker.js  ours: runs the engine off the page.
assets/    from the same engine repository (mel filters, tokenizers), Apache-2.0.
ort*       ONNX Runtime Web 1.31.1, MIT (LICENSE-onnxruntime.txt). The .wasm is cut in two (part1, part2; joined
           in worker.js) because one file may not exceed 25 MB on our host; its bytes are unchanged.

Model files are NOT here: they are downloaded once by the person who asks for them, checked against the SHA-256
values in src/parts/speechgpu.js, and kept in their browser.
