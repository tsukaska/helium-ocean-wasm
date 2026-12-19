// Zero-dependency WebGPU (+ automatic WebGL2 fallback) + hand-written WASM SIMD128 Ocean Simulator
import { createWebGL2Renderer, mat4PerspectiveGL } from './ocean-webgl2.js';

const SECTION_NAMES = {
  0: 'Custom', 1: 'Type', 2: 'Import', 3: 'Function', 4: 'Table',
  5: 'Memory', 6: 'Global', 7: 'Export', 8: 'Start', 9: 'Element',
  10: 'Code', 11: 'Data', 12: 'DataCount',
};

const PRESETS = {
  golden: {
    name: 'Pacific Golden Hour',
    windSpeed: 11.5, windDir: 0.55, choppiness: 1.38, swell: 0.72, seed: 42,
    sunElev: 8.5, sunAzim: 22, exposure: 1.08, cloudCover: 0.48, storm: 0.05, mist: 0.14,
    sssScale: 0.85, cloudContrast: 0.65,
    foamDecay: 0.34, foamBoost: 1.32, bioBoost: 0.0,
    waterColor: [0.002, 0.011, 0.022], sssColor: [0.014, 0.095, 0.078],
  },
  mist: {
    name: 'North Pacific Mist',
    windSpeed: 14.5, windDir: 0.68, choppiness: 1.45, swell: 0.78, seed: 314,
    sunElev: 14, sunAzim: 32, exposure: 1.05, cloudCover: 0.74, storm: 0.34, mist: 0.62,
    sssScale: 0.70, cloudContrast: 0.55,
    foamDecay: 0.30, foamBoost: 1.38, bioBoost: 0.0,
    waterColor: [0.004, 0.013, 0.020], sssColor: [0.015, 0.075, 0.070],
  },
  gale: {
    name: 'North Atlantic Gale',
    windSpeed: 24.5, windDir: 0.85, choppiness: 1.78, swell: 0.92, seed: 108,
    sunElev: 18, sunAzim: 52, exposure: 1.02, cloudCover: 0.86, storm: 0.84, mist: 0.42,
    sssScale: 0.65, cloudContrast: 0.82,
    foamDecay: 0.24, foamBoost: 1.55, bioBoost: 0.0,
    waterColor: [0.003, 0.010, 0.016], sssColor: [0.014, 0.062, 0.058],
  },
  caribbean: {
    name: 'Caribbean Glass',
    windSpeed: 5.0, windDir: 0.3, choppiness: 0.55, swell: 0.35, seed: 211,
    sunElev: 44, sunAzim: 115, exposure: 1.00, cloudCover: 0.28, storm: 0.0, mist: 0.06,
    sssScale: 0.95, cloudContrast: 0.50,
    foamDecay: 0.65, foamBoost: 0.75, bioBoost: 0.0,
    waterColor: [0.004, 0.042, 0.066], sssColor: [0.022, 0.20, 0.18],
  },
  midnight: {
    name: 'Midnight Bioluminescence',
    windSpeed: 13.5, windDir: 0.45, choppiness: 1.5, swell: 0.72, seed: 777,
    sunElev: -9, sunAzim: 25, exposure: 1.15, cloudCover: 0.36, storm: 0.12, mist: 0.15,
    sssScale: 0.60, cloudContrast: 0.55,
    foamDecay: 0.28, foamBoost: 1.35, bioBoost: 1.0,
    waterColor: [0.001, 0.006, 0.014], sssColor: [0.008, 0.06, 0.09],
  },
};

function readUleb(bytes, pos) {
  let result = 0, shift = 0, b;
  do {
    b = bytes[pos++];
    result |= (b & 0x7f) << shift;
    shift += 7;
  } while (b & 0x80);
  return [result >>> 0, pos];
}

function parseWasmSections(bytes) {
  let pos = 8;
  const sections = [];
  while (pos < bytes.length) {
    const id = bytes[pos++];
    const [size, next] = readUleb(bytes, pos);
    sections.push({ id, name: SECTION_NAMES[id] || `Sec${id}`, size, offset: next });
    pos = next + size;
  }
  return sections;
}

function formatHexDump(bytes, maxLen = 512) {
  const n = Math.min(bytes.length, maxLen);
  const lines = [];
  for (let i = 0; i < n; i += 16) {
    const addr = i.toString(16).padStart(4, '0');
    let hex = '';
    let ascii = '';
    for (let j = 0; j < 16; j++) {
      if (i + j < n) {
        const b = bytes[i + j];
        hex += b.toString(16).padStart(2, '0') + ' ';
        ascii += b >= 32 && b < 127 ? String.fromCharCode(b) : '.';
      } else {
        hex += '   ';
      }
      if (j === 7) hex += ' ';
    }
    lines.push(`${addr}  ${hex} ${ascii}`);
  }
  return lines.join('\n');
}

// Pre-allocated matrix math helpers (zero per-frame heap allocations)
function mat4Perspective(out, fovy, aspect, near, far) {
  const f = 1.0 / Math.tan(fovy * 0.5);
  const nf = 1.0 / (near - far);
  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = far * nf;
  out[11] = -1;
  out[14] = far * near * nf;
}

function mat4LookAt(out, ex, ey, ez, tx, ty, tz) {
  let fx = ex - tx, fy = ey - ty, fz = ez - tz;
  let fl = Math.hypot(fx, fy, fz) || 1;
  fx /= fl; fy /= fl; fz /= fl;
  let sx = fz, sy = 0, sz = -fx;
  let sl = Math.hypot(sx, sy, sz) || 1;
  sx /= sl; sy /= sl; sz /= sl;
  const ux = fy * sz - fz * sy;
  const uy = fz * sx - fx * sz;
  const uz = fx * sy - fy * sx;
  out[0] = sx;  out[1] = ux;  out[2] = fx;  out[3] = 0;
  out[4] = sy;  out[5] = uy;  out[6] = fy;  out[7] = 0;
  out[8] = sz;  out[9] = uz;  out[10] = fz; out[11] = 0;
  out[12] = -(sx * ex + sy * ey + sz * ez);
  out[13] = -(ux * ex + uy * ey + uz * ez);
  out[14] = -(fx * ex + fy * ey + fz * ez);
  out[15] = 1;
}

function mat4Mul(out, a, b) {
  for (let c = 0; c < 4; c++) {
    const b0 = b[c * 4 + 0], b1 = b[c * 4 + 1], b2 = b[c * 4 + 2], b3 = b[c * 4 + 3];
    out[c * 4 + 0] = a[0] * b0 + a[4] * b1 + a[8]  * b2 + a[12] * b3;
    out[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9]  * b2 + a[13] * b3;
    out[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
}

function mat4Invert(out, m) {
  const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
  const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
  const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];
  const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10, b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30, b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (!det) return;
  det = 1.0 / det;
  out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
  out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
  out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
  out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
  out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
  out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
  out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
  out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
  out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
  out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
  out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
  out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
  out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
  out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
  out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
  out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
}

function showFallback(msg) {
  document.getElementById('fallback-msg').textContent = msg;
  document.getElementById('fallback').classList.add('show');
}

async function createWebGPURenderer(canvas, N, verts, indices, cascadeViews) {
  if (!navigator.gpu) {
    throw new Error('WebGPU API unavailable.');
  }
  const wgslRes = await fetch('./ocean.wgsl');
  if (!wgslRes.ok) {
    throw new Error(`Failed to fetch ocean.wgsl (HTTP ${wgslRes.status}).`);
  }
  const wgslCode = await wgslRes.text();
  const adapterPrefs = [
    { powerPreference: 'high-performance' },
    undefined,
    { powerPreference: 'low-power' },
  ];
  let adapter = null;
  for (const opts of adapterPrefs) {
    try {
      adapter = opts ? await navigator.gpu.requestAdapter(opts) : await navigator.gpu.requestAdapter();
    } catch {
      adapter = null;
    }
    if (adapter) break;
  }
  if (!adapter) {
    throw new Error('No compatible WebGPU adapter was found on this device.');
  }
  const adapterName = (adapter.info && (adapter.info.description || adapter.info.architecture || adapter.info.vendor)) || 'WebGPU GPU';
  const device = await adapter.requestDevice();
  const context = canvas.getContext('webgpu');
  if (!context) {
    throw new Error('WebGPU canvas context unavailable.');
  }
  const format = navigator.gpu.getPreferredCanvasFormat();

  const bytesPerRow = N * 8;
  const cascadeTex = [0, 1, 2].map(() => device.createTexture({
    size: [N, N],
    format: 'rgba16float',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  }));
  const sampler = device.createSampler({
    addressModeU: 'repeat',
    addressModeV: 'repeat',
    magFilter: 'linear',
    minFilter: 'linear',
  });

  const vertBuf = device.createBuffer({
    size: verts.byteLength,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(vertBuf, 0, verts);

  const idxBuf = device.createBuffer({
    size: indices.byteLength,
    usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(idxBuf, 0, indices);

  const uniformBuf = device.createBuffer({
    size: 256,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  const shaderMod = device.createShaderModule({ code: wgslCode });
  const bgl = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      { binding: 2, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 3, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
      { binding: 4, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
    ],
  });
  const bindGroup = device.createBindGroup({
    layout: bgl,
    entries: [
      { binding: 0, resource: { buffer: uniformBuf } },
      { binding: 1, resource: sampler },
      { binding: 2, resource: cascadeTex[0].createView() },
      { binding: 3, resource: cascadeTex[1].createView() },
      { binding: 4, resource: cascadeTex[2].createView() },
    ],
  });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });

  const [skyPipeline, oceanPipeline] = await Promise.all([
    device.createRenderPipelineAsync({
      layout: pipelineLayout,
      vertex: { module: shaderMod, entryPoint: 'vs_sky' },
      fragment: { module: shaderMod, entryPoint: 'fs_sky', targets: [{ format }] },
      primitive: { topology: 'triangle-list' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'always' },
    }),
    device.createRenderPipelineAsync({
      layout: pipelineLayout,
      vertex: {
        module: shaderMod,
        entryPoint: 'vs_ocean',
        buffers: [{ arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }] }],
      },
      fragment: { module: shaderMod, entryPoint: 'fs_ocean', targets: [{ format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
    }),
  ]);

  let depthTex = null;
  const texDsts = cascadeTex.map((t) => ({ texture: t }));
  const dataLayouts = [{ bytesPerRow, rowsPerImage: N }, { bytesPerRow, rowsPerImage: N }, { bytesPerRow, rowsPerImage: N }];
  const copySize = [N, N, 1];
  const colorAttach = [{ view: null, clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }];
  const depthAttach = { view: null, depthClearValue: 1.0, depthLoadOp: 'clear', depthStoreOp: 'store' };
  const passDesc = { colorAttachments: colorAttach, depthStencilAttachment: depthAttach };
  const indexCount = indices.length;

  return {
    backend: 'WebGPU',
    adapterName,
    resize(w, h) {
      context.configure({ device, format, alphaMode: 'opaque' });
      if (depthTex) depthTex.destroy();
      depthTex = device.createTexture({
        size: [w, h],
        format: 'depth24plus',
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
    },
    render(uniformData) {
      for (let c = 0; c < 3; c++) {
        device.queue.writeTexture(texDsts[c], cascadeViews[c], dataLayouts[c], copySize);
      }
      device.queue.writeBuffer(uniformBuf, 0, uniformData);
      colorAttach[0].view = context.getCurrentTexture().createView();
      depthAttach.view = depthTex.createView();
      const enc = device.createCommandEncoder();
      const pass = enc.beginRenderPass(passDesc);
      pass.setBindGroup(0, bindGroup);
      pass.setPipeline(skyPipeline);
      pass.draw(3);
      pass.setPipeline(oceanPipeline);
      pass.setVertexBuffer(0, vertBuf);
      pass.setIndexBuffer(idxBuf, 'uint32');
      pass.drawIndexed(indexCount);
      pass.end();
      device.queue.submit([enc.finish()]);
    },
  };
}

async function main() {
  const params = new URLSearchParams(window.location.search);
  const forceWebGL2 = params.get('backend') === 'webgl2';
  const canvas = document.getElementById('ocean');

  const wasmRes = await fetch('./ocean.wasm');
  if (!wasmRes.ok) {
    throw new Error(`Failed to fetch ocean.wasm (HTTP ${wasmRes.status}).`);
  }
  const wasmBytes = new Uint8Array(await wasmRes.arrayBuffer());

  const wasmModule = await WebAssembly.compile(wasmBytes);
  const wasmInst = await WebAssembly.instantiate(wasmModule);
  const { memory, init_spectrum, step, get_cascade_ptr, get_cascade_size, sample_surface } = wasmInst.exports;
  const N = get_cascade_size();
  const bytesPerRow = N * 8;
  const surfOutPtr = 0x2a0000; // safe free offset past MEM_SURF_H (ends 0x290000)
  const memF32 = new Float32Array(memory.buffer);
  const cascadePtrs = [get_cascade_ptr(0), get_cascade_ptr(1), get_cascade_ptr(2)];
  const cascadeViews = cascadePtrs.map((ptr) => new Uint8Array(memory.buffer, ptr, bytesPerRow * N));

  // Populate Inspector Modal
  const sections = parseWasmSections(wasmBytes);
  document.getElementById('inspector-meta').textContent =
    `${wasmBytes.length.toLocaleString()} bytes | 0 compiler | SIMD128 f32x4 | 3 cascades @ ${N}x${N} rgba16float`;
  const tbody = document.getElementById('inspector-sections');
  for (const s of sections) {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td>${s.id}</td><td>${s.name}</td><td>${s.size} B</td><td>${s.offset}</td>`;
    tbody.appendChild(tr);
  }
  document.getElementById('inspector-hex').textContent = formatHexDump(wasmBytes, 512);
  document.getElementById('tele-wasm').textContent = `${(wasmBytes.length / 1024).toFixed(1)} KB wasm`;

  // High-density polar radial ocean mesh (256 angular x 200 radial rings, duplicate seam column)
  const ANG = 256;
  const RAD = 200;
  const verts = new Float32Array((ANG + 1) * RAD * 2);
  let vp = 0;
  for (let r = 0; r < RAD; r++) {
    const rn = r / (RAD - 1);
    for (let a = 0; a <= ANG; a++) {
      const theta = (a / ANG) * Math.PI * 2.0;
      verts[vp++] = theta;
      verts[vp++] = rn;
    }
  }
  const indices = new Uint32Array(ANG * (RAD - 1) * 6);
  let ip = 0;
  const stride = ANG + 1;
  for (let r = 0; r < RAD - 1; r++) {
    for (let a = 0; a < ANG; a++) {
      const i0 = r * stride + a;
      const i1 = i0 + 1;
      const i2 = i0 + stride;
      const i3 = i2 + 1;
      indices[ip++] = i0; indices[ip++] = i2; indices[ip++] = i1;
      indices[ip++] = i1; indices[ip++] = i2; indices[ip++] = i3;
    }
  }

  let activeCanvas = canvas;
  let renderer = null;
  let webgpuErr = null;
  if (!forceWebGL2) {
    try {
      renderer = await createWebGPURenderer(activeCanvas, N, verts, indices, cascadeViews);
    } catch (err) {
      webgpuErr = err;
      console.warn('WebGPU unavailable, falling back to WebGL2:', err);
      // Replace canvas so a locked 'webgpu' context cannot block getContext('webgl2')
      const fresh = activeCanvas.cloneNode(false);
      activeCanvas.replaceWith(fresh);
      activeCanvas = fresh;
    }
  }
  if (!renderer) {
    try {
      renderer = createWebGL2Renderer(activeCanvas, N, ANG, RAD, verts, indices, memory.buffer, cascadePtrs);
    } catch (glErr) {
      const reason = webgpuErr ? `${webgpuErr.message} WebGL2 fallback failed: ${glErr.message}` : glErr.message;
      showFallback(`Neither WebGPU nor WebGL2 could initialize on this device. ${reason}`);
      return;
    }
  }
  const isGL = renderer.backend === 'WebGL2';
  const uniformData = new Float32Array(64);

  // Resize handling (target 100% capped native DPR)
  let canvasW = 0, canvasH = 0;
  function resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2.0);
    const w = Math.max(1, Math.floor(window.innerWidth * dpr));
    const h = Math.max(1, Math.floor(window.innerHeight * dpr));
    if (w === canvasW && h === canvasH) return;
    canvasW = w; canvasH = h;
    activeCanvas.width = w; activeCanvas.height = h;
    renderer.resize(w, h);
  }
  window.addEventListener('resize', resize);
  resize();

  // Simulation & UI state (hero low eye-level view across Pacific Golden Hour swells)
  const state = {
    presetKey: 'golden',
    ...PRESETS.golden,
    timeScale: 1.0,
    paused: false,
    camMode: 'orbit',
    yaw: PRESETS.golden.sunAzim * Math.PI / 180,
    pitch: -0.09,
    camX: 0, camY: 4.8, camZ: 0,
    boatPitch: 0, boatRoll: 0, boatY: 3.2,
  };

  function applySpectrum() {
    init_spectrum(state.windSpeed, state.windDir, state.choppiness, state.swell, state.seed);
  }
  applySpectrum();

  // Warmup so foam trails and Langmuir streaks are live on frame 0
  let simTime = 12.0;
  for (let i = 0; i < 18; i++) {
    simTime += 1 / 60;
    step(simTime, 1 / 60, state.foamDecay);
  }

  // Controls wiring
  const controlsWrap = document.getElementById('controls-wrap');
  const teleEl = document.getElementById('telemetry');
  const modalEl = document.getElementById('inspector-modal');

  document.getElementById('controls-toggle').addEventListener('click', () => {
    controlsWrap.classList.toggle('open');
  });
  teleEl.addEventListener('click', (e) => {
    if (e.target.id === 'open-inspector') return;
    teleEl.classList.toggle('open');
  });
  document.getElementById('open-inspector').addEventListener('click', (e) => {
    e.stopPropagation();
    modalEl.classList.add('open');
  });
  document.getElementById('close-inspector').addEventListener('click', () => modalEl.classList.remove('open'));
  modalEl.addEventListener('click', (e) => { if (e.target === modalEl) modalEl.classList.remove('open'); });

  const slWind = document.getElementById('sl-wind');
  const slChop = document.getElementById('sl-chop');
  const slElev = document.getElementById('sl-elev');
  const slAzim = document.getElementById('sl-azim');
  const slSpeed = document.getElementById('sl-speed');
  const valWind = document.getElementById('val-wind');
  const valChop = document.getElementById('val-chop');
  const valElev = document.getElementById('val-elev');
  const valAzim = document.getElementById('val-azim');
  const valSpeed = document.getElementById('val-speed');

  function syncSliders() {
    slWind.value = state.windSpeed; valWind.textContent = `${state.windSpeed.toFixed(1)} m/s`;
    slChop.value = state.choppiness; valChop.textContent = state.choppiness.toFixed(2);
    slElev.value = state.sunElev; valElev.textContent = `${state.sunElev.toFixed(1)} deg`;
    slAzim.value = state.sunAzim; valAzim.textContent = `${Math.round(state.sunAzim)} deg`;
    slSpeed.value = state.timeScale; valSpeed.textContent = `${state.timeScale.toFixed(2)}x`;
  }
  syncSliders();

  let specDirty = false;
  slWind.addEventListener('input', () => { state.windSpeed = parseFloat(slWind.value); valWind.textContent = `${state.windSpeed.toFixed(1)} m/s`; specDirty = true; });
  slChop.addEventListener('input', () => { state.choppiness = parseFloat(slChop.value); valChop.textContent = state.choppiness.toFixed(2); specDirty = true; });
  slElev.addEventListener('input', () => { state.sunElev = parseFloat(slElev.value); valElev.textContent = `${state.sunElev.toFixed(1)} deg`; });
  slAzim.addEventListener('input', () => { state.sunAzim = parseFloat(slAzim.value); valAzim.textContent = `${Math.round(state.sunAzim)} deg`; });
  slSpeed.addEventListener('input', () => { state.timeScale = parseFloat(slSpeed.value); valSpeed.textContent = `${state.timeScale.toFixed(2)}x`; });

  document.querySelectorAll('.preset-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const k = btn.dataset.preset;
      const p = PRESETS[k];
      if (!p) return;
      document.querySelectorAll('.preset-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      Object.assign(state, p, { presetKey: k });
      state.yaw = p.sunAzim * Math.PI / 180;
      state.pitch = -0.09;
      syncSliders();
      applySpectrum();
    });
  });

  const btnOrbit = document.getElementById('cam-orbit');
  const btnBoat = document.getElementById('cam-boat');
  btnOrbit.addEventListener('click', () => {
    state.camMode = 'orbit';
    btnOrbit.classList.add('active'); btnBoat.classList.remove('active');
    state.camY = Math.max(state.camY, 4.8);
  });
  btnBoat.addEventListener('click', () => {
    state.camMode = 'boat';
    btnBoat.classList.add('active'); btnOrbit.classList.remove('active');
  });

  let dragging = false, lastX = 0, lastY = 0;
  activeCanvas.addEventListener('pointerdown', (e) => { dragging = true; lastX = e.clientX; lastY = e.clientY; activeCanvas.setPointerCapture(e.pointerId); });
  activeCanvas.addEventListener('pointerup', () => { dragging = false; });
  activeCanvas.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const dx = e.clientX - lastX, dy = e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    state.yaw -= dx * 0.0045;
    state.pitch = Math.max(-1.1, Math.min(0.75, state.pitch - dy * 0.004));
  });
  activeCanvas.addEventListener('wheel', (e) => {
    if (state.camMode === 'orbit') {
      state.camY = Math.max(1.8, Math.min(240.0, state.camY * (e.deltaY > 0 ? 1.1 : 0.91)));
    }
  }, { passive: true });

  const keys = Object.create(null);
  window.addEventListener('keydown', (e) => {
    if (e.code === 'Space' && e.target === document.body) { e.preventDefault(); state.paused = !state.paused; }
    keys[e.code] = true;
  });
  window.addEventListener('keyup', (e) => { keys[e.code] = false; });
  window.addEventListener('blur', () => { for (const k in keys) keys[k] = false; });

  let idleTimer = null;
  function pokeActivity() {
    teleEl.classList.remove('idle');
    if (idleTimer) clearTimeout(idleTimer);
    idleTimer = setTimeout(() => {
      if (!teleEl.classList.contains('open')) teleEl.classList.add('idle');
    }, 3200);
  }
  window.addEventListener('pointermove', pokeActivity, { passive: true });
  pokeActivity();

  // Pre-allocated matrices (zero per-frame heap allocations)
  const projMat = new Float32Array(16);
  const viewMat = new Float32Array(16);
  const vpMat = new Float32Array(16);
  const invVpMat = new Float32Array(16);
  const teleFpsEl = document.getElementById('tele-fps');
  const teleDetailEl = document.getElementById('tele-detail');

  let lastFrame = 0;
  let fpsCount = 0, wasmMsAccum = 0, lastHudUpdate = 0;

  function frame(now) {
    if (lastFrame === 0) {
      lastFrame = now;
      lastHudUpdate = now;
      requestAnimationFrame(frame);
      return;
    }
    const frameDt = Math.max(0.0005, (now - lastFrame) * 0.001);
    const dtRaw = Math.min(0.05, frameDt);
    lastFrame = now;

    if (specDirty) {
      specDirty = false;
      applySpectrum();
    }

    const dt = state.paused ? 0 : dtRaw * state.timeScale;
    simTime += dt;

    const tW0 = performance.now();
    step(simTime, dt, state.foamDecay);
    const wasmMs = performance.now() - tW0;

    const fwdX = Math.sin(state.yaw), fwdZ = Math.cos(state.yaw);
    const rgtX = -fwdZ, rgtZ = fwdX;
    const moveSpd = (state.camMode === 'boat' ? 8.0 : Math.max(12.0, state.camY * 1.4)) * dtRaw;
    if (keys.KeyW) { state.camX += fwdX * moveSpd; state.camZ += fwdZ * moveSpd; }
    if (keys.KeyS) { state.camX -= fwdX * moveSpd; state.camZ -= fwdZ * moveSpd; }
    if (keys.KeyD) { state.camX += rgtX * moveSpd; state.camZ += rgtZ * moveSpd; }
    if (keys.KeyA) { state.camX -= rgtX * moveSpd; state.camZ -= rgtZ * moveSpd; }

    let pitch = state.pitch;
    let ey = state.camY;
    sample_surface(state.camX, state.camZ, surfOutPtr);
    const surfH = memF32[(surfOutPtr >> 2) + 0];
    if (state.camMode === 'boat') {
      const nx = memF32[(surfOutPtr >> 2) + 1];
      const nz = memF32[(surfOutPtr >> 2) + 2];
      const targetY = surfH + 2.4;
      state.boatY += (targetY - state.boatY) * Math.min(1, dtRaw * 7.5);
      const slopeFwd = -(nx * fwdX + nz * fwdZ);
      state.boatPitch += (slopeFwd * 0.48 - state.boatPitch) * Math.min(1, dtRaw * 5.0);
      ey = state.boatY;
      pitch = state.pitch + state.boatPitch;
    } else {
      // Keep free-orbit camera safely above steep Gale/Mist crests
      const targetY = Math.max(state.camY, surfH + 2.2);
      state.boatY += (targetY - state.boatY) * Math.min(1, dtRaw * 8.0);
      ey = Math.max(state.boatY, surfH + 1.5);
    }

    const cp = Math.cos(pitch);
    const lookX = state.camX + Math.sin(state.yaw) * cp * 20.0;
    const lookY = ey + Math.sin(pitch) * 20.0;
    const lookZ = state.camZ + Math.cos(state.yaw) * cp * 20.0;

    if (isGL) {
      mat4PerspectiveGL(projMat, 0.90, canvasW / canvasH, 0.25, 24000.0);
    } else {
      mat4Perspective(projMat, 0.90, canvasW / canvasH, 0.25, 24000.0);
    }
    mat4LookAt(viewMat, state.camX, ey, state.camZ, lookX, lookY, lookZ);
    mat4Mul(vpMat, projMat, viewMat);
    mat4Invert(invVpMat, vpMat);

    const elRad = state.sunElev * Math.PI / 180;
    const azRad = state.sunAzim * Math.PI / 180;
    const sunX = Math.sin(azRad) * Math.cos(elRad);
    const sunY = Math.sin(elRad);
    const sunZ = Math.cos(azRad) * Math.cos(elRad);

    uniformData.set(vpMat, 0);
    uniformData.set(invVpMat, 16);
    uniformData[32] = state.camX;
    uniformData[33] = ey;
    uniformData[34] = state.camZ;
    uniformData[35] = simTime;
    uniformData[36] = sunX;
    uniformData[37] = sunY;
    uniformData[38] = sunZ;
    uniformData[39] = elRad;
    // Negate wind vector so ripples, foam trails, and clouds drift with the FFT swell propagation direction
    uniformData[40] = -Math.cos(state.windDir);
    uniformData[41] = -Math.sin(state.windDir);
    uniformData[42] = state.windSpeed;
    uniformData[43] = state.choppiness;
    uniformData[44] = state.waterColor[0];
    uniformData[45] = state.waterColor[1];
    uniformData[46] = state.waterColor[2];
    uniformData[47] = state.bioBoost;
    uniformData[48] = state.sssColor[0];
    uniformData[49] = state.sssColor[1];
    uniformData[50] = state.sssColor[2];
    uniformData[51] = state.storm;
    uniformData[52] = 240.0;
    uniformData[53] = 47.0;
    uniformData[54] = 11.3;
    uniformData[55] = state.foamBoost;
    uniformData[56] = canvasW;
    uniformData[57] = canvasH;
    uniformData[58] = state.exposure;
    uniformData[59] = state.cloudCover;
    uniformData[60] = state.mist;
    uniformData[61] = state.sssScale;
    uniformData[62] = state.cloudContrast;
    uniformData[63] = 0.0;
    renderer.render(uniformData, vpMat, invVpMat);

    wasmMsAccum += wasmMs;
    fpsCount++;
    const hudElapsed = now - lastHudUpdate;
    if (hudElapsed > 250) {
      const fps = Math.round((fpsCount * 1000) / Math.max(1, hudElapsed));
      const wMs = (wasmMsAccum / fpsCount).toFixed(2);
      const scalePct = Math.round((canvasW / Math.max(1, window.innerWidth * Math.min(window.devicePixelRatio || 1, 2.0))) * 100);
      teleFpsEl.textContent = `${fps} fps`;
      teleDetailEl.innerHTML =
        `<strong>${wasmBytes.length.toLocaleString()} B</strong> · 0 compiler · <strong>${fps} fps</strong><br>` +
        `${canvasW}x${canvasH} (${scalePct}%) · wasm <strong>${wMs} ms</strong><br>` +
        `${renderer.backend} · ${renderer.adapterName}`;
      wasmMsAccum = 0; fpsCount = 0; lastHudUpdate = now;
    }

    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}

main().catch((err) => {
  console.error(err);
  showFallback(String(err && err.message ? err.message : err));
});
