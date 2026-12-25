export const CACHE_NAME = "transformers-cache";
export function pickFiles(_manifest, webgpu, _decoderDevice, _encoder) {
    const encoderFile = webgpu?.features?.has("shader-f16") ? "encoder-fp16.onnx" : "encoder.onnx";
    return { decoderDevice: "custom", encoderFile, files: [encoderFile, `${encoderFile}.data`, "decoder.bin", "decoder.json"] };
}
export async function fetchCached(url, _hash, onProgress) {
    const hit = await (await caches.open(CACHE_NAME)).match(url);
    if (!hit)
        throw new Error(`model file not on this device: ${url.split("/").pop()}`);
    const buf = new Uint8Array(await hit.arrayBuffer());
    onProgress?.(buf.length, buf.length);
    return { buf, source: "cache" };
}
