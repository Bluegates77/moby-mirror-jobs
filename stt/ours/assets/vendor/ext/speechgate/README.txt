speechgate.wasm: says whether each 16 ms of sound (256 samples at 16 kHz) is speech.

Built from pykeio/earshot (https://github.com/pykeio/earshot), crate "earshot" 1.2.2, licensed MIT OR Apache-2.0
(LICENSE-MIT.txt, LICENSE-APACHE.txt). The detector and its model are unchanged; our wrapper (scripts/speechgate/)
only exports frame(), predict() and reset() to the page. Rebuild:
  cd scripts/speechgate && RUSTFLAGS="-C target-feature=+simd128" cargo build --release --target wasm32-unknown-unknown
