# Helium Ocean WASM

A zero-compiler, hand-written **4,933-byte** WebAssembly SIMD128 ocean wave engine paired with a photorealistic WebGPU renderer. Zero external dependencies, zero build step, authored with Gemini Helium (High).

## Highlights

- **4,933 B raw WebAssembly SIMD128** (`public/ocean.wasm`) emitted byte-for-byte directly from `build-wasm.mjs` (raw LEB128 + `0xFD` SIMD128 opcodes; no Rust, C, `wat2wasm`, `wabt`, or `binaryen`).
- **3-cascade 128x128 FFT wave spectrum** (`240 m` macro swell, `47 m` wind sea, `11.3 m` sharp chop) with directional JONSWAP/Phillips spectrum, deep-water dispersion, SIMD128 2D IFFT, discrete Jacobian foam folding with temporal accumulation/decay, and branchless SIMD128 `f32x4 -> rgba16float` packing.
- **~1.4 ms/frame** WASM simulation step (measured across 200 frames in Node.js and live Chrome WebGPU).
- **Photorealistic WebGPU renderer** (`public/ocean.wgsl`): 256x200 camera-centered polar radial mesh (`0.35 m` to `14,000 m`), Jacobian displaced tangent normals, 8 analytic gravity-capillary wavelets with Toksvig slope-variance roughness filtering, dielectric Fresnel (`F0 = 0.0204`), wave-trough self-occlusion, crest-only backlit subsurface scattering, 3-layer wind-streaked foam, spherical-shell Rayleigh/Mie sky, Beer-Powder two-layer clouds, true ~0.53° sun disc, and AgX filmic tone mapping.
- **Interactive studio controls**: 5 presets (**Pacific Golden Hour**, **North Pacific Mist**, **North Atlantic Gale**, **Caribbean Glass**, **Midnight Bioluminescence**), 5 live physics/lighting sliders, **Free Orbit** vs **Boat Deck** (coupled to real FFT waves via `sample_surface`), expandable live telemetry pill, and built-in **WASM Binary Inspector**.

## Local Commands

```bash
# Regenerate public/ocean.wasm from raw opcodes
node build-wasm.mjs

# Validate binary, section breakdown, physics stats, and benchmark speed
node verify-wasm.mjs

# Serve locally on http://localhost:4173
node serve.mjs
```

## Controls

- Drag to orbit, scroll to adjust altitude, `WASD` to move, `Space` to pause.
- Click the bottom-left telemetry pill to expand live metrics and open the WASM Binary Inspector.
- Click **Controls** (top-right) for presets, wind/choppiness/sun/speed sliders, and Boat Deck mode.

Requires a browser with WebGPU and WebAssembly SIMD128 enabled (recent Chrome, Edge, or Safari).
