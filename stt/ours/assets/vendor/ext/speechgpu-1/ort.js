// ONNX Runtime Web 1.31.1 (MIT), our own copy beside this file (changed from a CDN address).
export * from "./ort.webgpu.min.mjs";
// Keep ONNX Runtime's kernels in shared compute passes (see pass_merge.ts). Patches this realm's WebGPU prototypes.
import { installPassMerge } from "./pass_merge.js";
installPassMerge();
