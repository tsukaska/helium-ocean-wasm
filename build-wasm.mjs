// Zero-compiler, zero-dependency raw WebAssembly SIMD128 binary emitter
// Produces public/ocean.wasm: 3-cascade 128x128 spectral FFT ocean simulator

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const OUT_PATH = path.join(__dirname, 'public', 'ocean.wasm');

// ---- LEB128 & Binary Emitter ----
function uleb(n) {
  const out = [];
  let v = n >>> 0;
  do {
    let b = v & 0x7f;
    v >>>= 7;
    if (v !== 0) b |= 0x80;
    out.push(b);
  } while (v !== 0);
  return out;
}

function sleb(n) {
  const out = [];
  let v = n | 0;
  while (true) {
    let b = v & 0x7f;
    v >>= 7;
    if ((v === 0 && (b & 0x40) === 0) || (v === -1 && (b & 0x40) !== 0)) {
      out.push(b);
      break;
    }
    out.push(b | 0x80);
  }
  return out;
}

const f32Buf = new ArrayBuffer(4);
const f32View = new DataView(f32Buf);
function f32Bytes(x) {
  f32View.setFloat32(0, x, true);
  return [
    f32View.getUint8(0),
    f32View.getUint8(1),
    f32View.getUint8(2),
    f32View.getUint8(3),
  ];
}

function strBytes(s) {
  const b = Buffer.from(s, 'utf8');
  return [...uleb(b.length), ...b];
}

function section(id, content) {
  return [id, ...uleb(content.length), ...content];
}

// ---- Value types ----
const I32 = 0x7f;
const F32 = 0x7d;
const V128 = 0x7b;
const VOID = 0x40;

// ---- Opcode helpers ----
const OP = {
  block: (bt = VOID) => [0x02, bt],
  loop: (bt = VOID) => [0x03, bt],
  if_: (bt = VOID) => [0x04, bt],
  else_: () => [0x05],
  end: () => [0x0b],
  br: (d) => [0x0c, ...uleb(d)],
  br_if: (d) => [0x0d, ...uleb(d)],
  ret: () => [0x0f],
  call: (idx) => [0x10, ...uleb(idx)],
  drop: () => [0x1a],
  select: () => [0x1b],

  localGet: (i) => [0x20, ...uleb(i)],
  localSet: (i) => [0x21, ...uleb(i)],
  localTee: (i) => [0x22, ...uleb(i)],
  globalGet: (i) => [0x23, ...uleb(i)],
  globalSet: (i) => [0x24, ...uleb(i)],

  i32Load: (align = 2, off = 0) => [0x28, ...uleb(align), ...uleb(off)],
  f32Load: (align = 2, off = 0) => [0x2a, ...uleb(align), ...uleb(off)],
  i32Store: (align = 2, off = 0) => [0x36, ...uleb(align), ...uleb(off)],
  f32Store: (align = 2, off = 0) => [0x38, ...uleb(align), ...uleb(off)],

  i32Const: (v) => [0x41, ...sleb(v)],
  f32Const: (v) => [0x43, ...f32Bytes(v)],

  i32Eqz: () => [0x45],
  i32Eq: () => [0x46],
  i32Ne: () => [0x47],
  i32LtS: () => [0x48],
  i32LtU: () => [0x49],
  i32GtS: () => [0x4a],
  i32GtU: () => [0x4b],
  i32LeS: () => [0x4c],
  i32GeS: () => [0x4e],
  i32GeU: () => [0x4f],

  f32Eq: () => [0x5b],
  f32Lt: () => [0x5d],
  f32Gt: () => [0x5e],
  f32Le: () => [0x5f],
  f32Ge: () => [0x60],

  i32Add: () => [0x6a],
  i32Sub: () => [0x6b],
  i32Mul: () => [0x6c],
  i32DivS: () => [0x6d],
  i32And: () => [0x71],
  i32Or: () => [0x72],
  i32Xor: () => [0x73],
  i32Shl: () => [0x74],
  i32ShrS: () => [0x75],
  i32ShrU: () => [0x76],

  f32Abs: () => [0x8b],
  f32Neg: () => [0x8c],
  f32Floor: () => [0x8e],
  f32Nearest: () => [0x90],
  f32Sqrt: () => [0x91],
  f32Add: () => [0x92],
  f32Sub: () => [0x93],
  f32Mul: () => [0x94],
  f32Div: () => [0x95],
  f32Min: () => [0x96],
  f32Max: () => [0x97],

  i32TruncF32S: () => [0xa8],
  f32ConvertI32S: () => [0xb2],
  i32ReinterpretF32: () => [0xbc],
  f32ReinterpretI32: () => [0xbe],

  // SIMD128 (0xFD prefix with unsigned LEB128 sub-opcode)
  v128Load: (align = 4, off = 0) => [0xfd, ...uleb(0), ...uleb(align), ...uleb(off)],
  v128Store: (align = 4, off = 0) => [0xfd, ...uleb(11), ...uleb(align), ...uleb(off)],
  i8x16Shuffle: (lanes) => [0xfd, ...uleb(13), ...lanes],
  i32x4Splat: () => [0xfd, ...uleb(17)],
  f32x4Splat: () => [0xfd, ...uleb(19)],
  i32x4LtU: () => [0xfd, ...uleb(58)],      // 0x3A
  i32x4LeS: () => [0xfd, ...uleb(61)],      // 0x3D
  i32x4GeS: () => [0xfd, ...uleb(63)],      // 0x3F
  i32x4GeU: () => [0xfd, ...uleb(64)],      // 0x40
  v128And: () => [0xfd, ...uleb(78)],       // 0x4E
  v128AndNot: () => [0xfd, ...uleb(79)],    // 0x4F
  v128Or: () => [0xfd, ...uleb(80)],        // 0x50
  v128Bitselect: () => [0xfd, ...uleb(82)], // 0x52
  f32x4Nearest: () => [0xfd, ...uleb(106)], // 0x6A (NOT 0x75 which is f64x2.floor!)
  i32x4Shl: () => [0xfd, ...uleb(171)],     // 0xAB
  i32x4ShrU: () => [0xfd, ...uleb(173)],    // 0xAD
  i32x4Add: () => [0xfd, ...uleb(174)],     // 0xAE
  i32x4Sub: () => [0xfd, ...uleb(177)],     // 0xB1
  f32x4ReplaceLane: (lane) => [0xfd, ...uleb(32), lane], // 0x20
  f32x4Abs: () => [0xfd, ...uleb(224)],
  f32x4Neg: () => [0xfd, ...uleb(225)],
  f32x4Sqrt: () => [0xfd, ...uleb(227)],
  f32x4Add: () => [0xfd, ...uleb(228)],
  f32x4Sub: () => [0xfd, ...uleb(229)],
  f32x4Mul: () => [0xfd, ...uleb(230)],
  f32x4Div: () => [0xfd, ...uleb(231)],
  f32x4Min: () => [0xfd, ...uleb(232)],
  f32x4Max: () => [0xfd, ...uleb(233)],
};

// Convenience: shuffle by 4-byte f32/i32 lane indices (0..7)
function f32x4Shuffle(l0, l1, l2, l3) {
  const bytes = [];
  for (const idx of [l0, l1, l2, l3]) {
    const base = idx * 4;
    bytes.push(base, base + 1, base + 2, base + 3);
  }
  return OP.i8x16Shuffle(bytes);
}

// ---- Function Builder ----
function encodeFunc(localsList, bodyOps) {
  // localsList: array of [count, type]
  const body = [...uleb(localsList.length)];
  for (const [count, type] of localsList) {
    body.push(...uleb(count), type);
  }
  for (const op of bodyOps) {
    for (let i = 0; i < op.length; i++) body.push(op[i]);
  }
  body.push(0x0b); // function end
  return [...uleb(body.length), ...body];
}

// ---- Memory Layout (48 pages = 3,145,728 bytes) ----
const N = 128;
const N2 = N * N; // 16384
const ROW_BYTES = N * 4; // 512
const PLANE_BYTES = N2 * 4; // 65536 (0x10000)
const OUT_BYTES = N2 * 8; // 131072 (0x20000)

const MEM_BITREV = 0x000000;     // 512 B (128 * i32)
const MEM_TW_RE = 0x000200;      // 512 B
const MEM_TW_IM = 0x000400;      // 512 B
const MEM_TILE_LEN = 0x000600;   // 12 B (3 * f32)
const MEM_KMIN = 0x000620;       // 12 B (3 * f32)
const MEM_KMAX = 0x000640;       // 12 B (3 * f32)
const MEM_RNG = 0x000680;        // 4 B
const MEM_READY = 0x000684;      // 4 B
const MEM_CHOP = 0x000688;       // 4 B
const MEM_WIND = 0x00068c;       // 4 B

const MEM_OUT_BASE = 0x010000;   // 3 * 0x20000 = 0x60000 (end 0x070000)
const MEM_FOAM_BASE = 0x070000;  // 3 * 0x10000 = 0x30000 (end 0x0A0000)
const MEM_FFT1_RE = 0x0a0000;    // 0x10000 (end 0x0B0000) - staggered +0x100 to avoid 64KB L1D aliasing
const MEM_FFT1_IM = 0x0b0100;    // 0x10000 (end 0x0C0100)
const MEM_FFT2_RE = 0x0c0200;    // 0x10000 (end 0x0D0200)
const MEM_FFT2_IM = 0x0d0300;    // 0x10000 (end 0x0E0300)
const MEM_TMP_RE = 0x0e0400;     // 0x10000 (end 0x0F0400)
const MEM_TMP_IM = 0x0f0500;     // 0x10000 (end 0x100500)
const MEM_SPEC_BASE = 0x110000;  // 3 * 0x70000 = 0x150000 (end 0x260000)
const SPEC_STRIDE = 0x070000;
const SPEC_H0_RE = 0x00000;
const SPEC_H0_IM = 0x10000;
const SPEC_OMEGA = 0x20000;
const SPEC_KX_N = 0x30000;
const SPEC_KZ_N = 0x40000;
const SPEC_H0N_RE = 0x50000;
const SPEC_H0N_IM = 0x60000;
const MEM_SURF_H = 0x260000;     // 3 * 0x10000 = 0x30000 (end 0x290000)
// Free scratch past MEM_SURF_H starts at 0x290000 (app/verify use 0x2A0000, memory ends 0x300000)

// Constants
const PI = 3.14159265359;
const TWO_PI = 6.28318530718;
const INV_TWO_PI = 0.15915494309;
const HALF_PI = 1.57079632679;
const LN2 = 0.69314718056;
const LOG2E = 1.44269504089;
const G = 9.81;

// ---- Type Signatures ----
const types = [
  /* 0 */ [[], []],                               // () -> ()
  /* 1 */ [[F32], [F32]],                         // (f32) -> f32
  /* 2 */ [[], [F32]],                            // () -> f32
  /* 3 */ [[V128], [V128]],                       // (v128) -> v128 (f32x4_to_f16x4)
  /* 4 */ [[I32, I32], []],                       // (i32, i32) -> ()
  /* 5 */ [[I32, F32, F32], [F32]],               // (i32, f32, f32) -> f32
  /* 6 */ [[F32, F32, F32, F32, I32], []],        // init_spectrum
  /* 7 */ [[F32, F32, F32], []],                  // step
  /* 8 */ [[I32], [I32]],                         // get_cascade_ptr
  /* 9 */ [[], [I32]],                            // get_cascade_size
  /* 10 */ [[F32, F32, I32], []],                 // sample_surface
];

// Function indices
const F_INIT_TABLES = 0;   // type 0
const F_SIN = 1;           // type 1
const F_COS = 2;           // type 1
const F_EXP = 3;           // type 1
const F_LOG = 4;           // type 1
const F_RAND_F = 5;        // type 2
const F_GAUSS = 6;         // type 2
const F_F32X4_TO_F16X4 = 7; // type 3 (SIMD branchless f32x4 -> f16x4)
const F_FFT_COLS = 8;      // type 4 (rePtr, imPtr)
const F_TRANSPOSE = 9;     // type 4 (srcPtr, dstPtr)
const F_SAMPLE_PLANE = 10; // type 5 (basePtr, u, v) -> f32
const F_INIT_SPEC = 11;    // type 6 (export init_spectrum)
const F_STEP = 12;         // type 7 (export step)
const F_GET_PTR = 13;      // type 8 (export get_cascade_ptr)
const F_GET_SIZE = 14;     // type 9 (export get_cascade_size)
const F_SAMPLE_SURF = 15;  // type 10 (export sample_surface)

const funcTypeIndices = [0, 1, 1, 1, 1, 2, 2, 3, 4, 4, 5, 6, 7, 8, 9, 10];

// ---- Function Bodies ----
const funcs = [];

// 0: init_tables()
{
  // locals: 0=i, 1=r, 2=j, 3=half, 4=base, 5=ang
  funcs.push(encodeFunc([[5, I32], [1, F32]], [
    OP.i32Const(MEM_READY), OP.i32Load(),
    OP.if_(), OP.ret(), OP.end(),
    OP.i32Const(MEM_READY), OP.i32Const(1), OP.i32Store(),

    // Store tile lengths: 240.0, 47.0, 11.3
    OP.i32Const(MEM_TILE_LEN), OP.f32Const(240.0), OP.f32Store(2, 0),
    OP.i32Const(MEM_TILE_LEN), OP.f32Const(47.0), OP.f32Store(2, 4),
    OP.i32Const(MEM_TILE_LEN), OP.f32Const(11.3), OP.f32Store(2, 8),

    // Store kMin/kMax band cuts for zero double-counting across cascades
    OP.i32Const(MEM_KMIN), OP.f32Const(0.0), OP.f32Store(2, 0),
    OP.i32Const(MEM_KMIN), OP.f32Const(0.55), OP.f32Store(2, 4),
    OP.i32Const(MEM_KMIN), OP.f32Const(2.6), OP.f32Store(2, 8),

    OP.i32Const(MEM_KMAX), OP.f32Const(0.55), OP.f32Store(2, 0),
    OP.i32Const(MEM_KMAX), OP.f32Const(2.6), OP.f32Store(2, 4),
    OP.i32Const(MEM_KMAX), OP.f32Const(999.0), OP.f32Store(2, 8),

    // Bit-reversal table for 7 bits (N = 128)
    OP.i32Const(0), OP.localSet(0),
    OP.loop(),
      OP.i32Const(0), OP.localSet(1),
      OP.i32Const(0), OP.localSet(2),
      OP.loop(),
        OP.localGet(1), OP.i32Const(1), OP.i32Shl(),
        OP.localGet(0), OP.localGet(2), OP.i32ShrU(), OP.i32Const(1), OP.i32And(),
        OP.i32Or(), OP.localSet(1),
        OP.localGet(2), OP.i32Const(1), OP.i32Add(), OP.localTee(2),
        OP.i32Const(7), OP.i32LtS(), OP.br_if(0),
      OP.end(),
      OP.i32Const(MEM_BITREV), OP.localGet(0), OP.i32Const(2), OP.i32Shl(), OP.i32Add(),
      OP.localGet(1), OP.i32Store(),
      OP.localGet(0), OP.i32Const(1), OP.i32Add(), OP.localTee(0),
      OP.i32Const(N), OP.i32LtS(), OP.br_if(0),
    OP.end(),

    // Twiddle factors for radix-2 inverse FFT (half = 1,2,4,8,16,32,64)
    OP.i32Const(1), OP.localSet(3),
    OP.loop(),
      OP.localGet(3), OP.i32Const(1), OP.i32Sub(), OP.localSet(4),
      OP.i32Const(0), OP.localSet(2),
      OP.loop(),
        OP.f32Const(PI), OP.localGet(2), OP.f32ConvertI32S(), OP.f32Mul(),
        OP.localGet(3), OP.f32ConvertI32S(), OP.f32Div(), OP.localTee(5),
        OP.call(F_COS),
        OP.localSet(5), // wait, need ang for sin; save ang differently
        // Redo cleanly: store cos first, recompute ang for sin
        OP.i32Const(MEM_TW_RE), OP.localGet(4), OP.localGet(2), OP.i32Add(), OP.i32Const(2), OP.i32Shl(), OP.i32Add(),
        OP.localGet(5), OP.f32Store(),
        OP.f32Const(PI), OP.localGet(2), OP.f32ConvertI32S(), OP.f32Mul(),
        OP.localGet(3), OP.f32ConvertI32S(), OP.f32Div(), OP.call(F_SIN),
        OP.localSet(5),
        OP.i32Const(MEM_TW_IM), OP.localGet(4), OP.localGet(2), OP.i32Add(), OP.i32Const(2), OP.i32Shl(), OP.i32Add(),
        OP.localGet(5), OP.f32Store(),
        OP.localGet(2), OP.i32Const(1), OP.i32Add(), OP.localTee(2),
        OP.localGet(3), OP.i32LtS(), OP.br_if(0),
      OP.end(),
      OP.localGet(3), OP.i32Const(1), OP.i32Shl(), OP.localTee(3),
      OP.i32Const(N), OP.i32LtS(), OP.br_if(0),
    OP.end(),
  ]));
}

// 1: sin_f32(x) -> f32
// Range-reduce to [-PI, PI], fold to [-PI/2, PI/2], degree-7 Taylor
{
  // param 0 = x, local 1 = x2
  funcs.push(encodeFunc([[1, F32]], [
    // x = x - nearest(x * INV_TWO_PI) * TWO_PI
    OP.localGet(0),
    OP.localGet(0), OP.f32Const(INV_TWO_PI), OP.f32Mul(), OP.f32Nearest(),
    OP.f32Const(TWO_PI), OP.f32Mul(),
    OP.f32Sub(),
    OP.localTee(0),
    // Fold into [-PI/2, PI/2]
    OP.f32Const(HALF_PI), OP.f32Gt(),
    OP.if_(),
      OP.f32Const(PI), OP.localGet(0), OP.f32Sub(), OP.localSet(0),
    OP.else_(),
      OP.localGet(0), OP.f32Const(-HALF_PI), OP.f32Lt(),
      OP.if_(),
        OP.f32Const(-PI), OP.localGet(0), OP.f32Sub(), OP.localSet(0),
      OP.end(),
    OP.end(),
    // x2 = x * x
    OP.localGet(0), OP.localGet(0), OP.f32Mul(), OP.localTee(1),
    // Horner: 1 + x2 * (-1/6 + x2 * (1/120 + x2 * (-1/5040)))
    OP.f32Const(-0.0001984127), OP.f32Mul(), OP.f32Const(0.0083333333), OP.f32Add(),
    OP.localGet(1), OP.f32Mul(), OP.f32Const(-0.1666666667), OP.f32Add(),
    OP.localGet(1), OP.f32Mul(), OP.f32Const(1.0), OP.f32Add(),
    OP.localGet(0), OP.f32Mul(),
  ]));
}

// 2: cos_f32(x) -> f32
{
  funcs.push(encodeFunc([], [
    OP.localGet(0), OP.f32Const(HALF_PI), OP.f32Add(), OP.call(F_SIN),
  ]));
}

// 3: exp_f32(x) -> f32
{
  // param 0 = x, local 1 = k (f32), local 2 = r (f32)
  funcs.push(encodeFunc([[2, F32]], [
    // clamp x to [-20, 20]
    OP.localGet(0), OP.f32Const(-20.0), OP.f32Max(), OP.f32Const(20.0), OP.f32Min(), OP.localSet(0),
    OP.localGet(0), OP.f32Const(LOG2E), OP.f32Mul(), OP.f32Nearest(), OP.localTee(1),
    OP.f32Const(LN2), OP.f32Mul(),
    OP.localGet(0), OP.f32Sub(), OP.f32Neg(), // r = x - k * LN2
    OP.localTee(2),
    // e^r ≈ 1 + r*(1 + r*(0.5 + r*(0.1666667 + r*0.0416667)))
    OP.f32Const(0.0416667), OP.f32Mul(), OP.f32Const(0.1666667), OP.f32Add(),
    OP.localGet(2), OP.f32Mul(), OP.f32Const(0.5), OP.f32Add(),
    OP.localGet(2), OP.f32Mul(), OP.f32Const(1.0), OP.f32Add(),
    OP.localGet(2), OP.f32Mul(), OP.f32Const(1.0), OP.f32Add(),
    // * 2^k
    OP.localGet(1), OP.i32TruncF32S(), OP.i32Const(127), OP.i32Add(), OP.i32Const(23), OP.i32Shl(),
    OP.f32ReinterpretI32(), OP.f32Mul(),
  ]));
}

// 4: log_f32(x) -> f32
{
  // param 0 = x, local 1 = bits (i32), local 2 = e (i32), local 3 = y (f32), local 4 = y2 (f32)
  funcs.push(encodeFunc([[2, I32], [2, F32]], [
    OP.localGet(0), OP.f32Const(1e-7), OP.f32Max(), OP.i32ReinterpretF32(), OP.localTee(1),
    OP.i32Const(23), OP.i32ShrU(), OP.i32Const(255), OP.i32And(), OP.i32Const(127), OP.i32Sub(), OP.localSet(2),
    // mantissa m in [1, 2)
    OP.localGet(1), OP.i32Const(0x007fffff), OP.i32And(), OP.i32Const(0x3f800000), OP.i32Or(),
    OP.f32ReinterpretI32(), OP.localTee(3),
    OP.f32Const(1.0), OP.f32Sub(),
    OP.localGet(3), OP.f32Const(1.0), OP.f32Add(),
    OP.f32Div(), OP.localTee(3),
    OP.localGet(3), OP.f32Mul(), OP.localTee(4),
    // ln(m) ≈ 2*y*(1 + y2*(1/3 + y2*(1/5 + y2/7)))
    OP.f32Const(0.1428571), OP.f32Mul(), OP.f32Const(0.2), OP.f32Add(),
    OP.localGet(4), OP.f32Mul(), OP.f32Const(0.3333333), OP.f32Add(),
    OP.localGet(4), OP.f32Mul(), OP.f32Const(1.0), OP.f32Add(),
    OP.localGet(3), OP.f32Mul(), OP.f32Const(2.0), OP.f32Mul(),
    OP.localGet(2), OP.f32ConvertI32S(), OP.f32Const(LN2), OP.f32Mul(),
    OP.f32Add(),
  ]));
}

// 5: rand_f32() -> f32 in [0, 1)
{
  // local 0 = x (i32)
  funcs.push(encodeFunc([[1, I32]], [
    OP.i32Const(MEM_RNG), OP.i32Load(), OP.localSet(0),
    OP.localGet(0), OP.localGet(0), OP.i32Const(13), OP.i32Shl(), OP.i32Xor(), OP.localSet(0),
    OP.localGet(0), OP.localGet(0), OP.i32Const(17), OP.i32ShrU(), OP.i32Xor(), OP.localSet(0),
    OP.localGet(0), OP.localGet(0), OP.i32Const(5), OP.i32Shl(), OP.i32Xor(), OP.localSet(0),
    OP.i32Const(MEM_RNG), OP.localGet(0), OP.i32Store(),
    OP.localGet(0), OP.i32Const(0x00ffffff), OP.i32And(), OP.f32ConvertI32S(),
    OP.f32Const(16777216.0), OP.f32Div(),
  ]));
}

// 6: gauss_f32() -> f32 (Box-Muller)
{
  // local 0 = u1, local 1 = u2
  funcs.push(encodeFunc([[2, F32]], [
    OP.call(F_RAND_F), OP.f32Const(1e-6), OP.f32Max(), OP.localSet(0),
    OP.call(F_RAND_F), OP.localSet(1),
    OP.f32Const(-2.0), OP.localGet(0), OP.call(F_LOG), OP.f32Mul(), OP.f32Sqrt(),
    OP.f32Const(TWO_PI), OP.localGet(1), OP.f32Mul(), OP.call(F_COS),
    OP.f32Mul(),
  ]));
}

// 7: f32x4_to_f16x4(v: v128) -> v128 (i32x4 with f16 in low 16 bits, zero NaN/Inf, subnormal->0, clamp overflow->0x7BFF)
{
  // param 0 = bits, locals: 1=sign, 2=abs, 3=val, 4=exp, 5=norm, 6=isOvf, 7=zeroMask
  funcs.push(encodeFunc([[7, V128]], [
    // sign = (bits >>u 16) & 0x8000
    OP.localGet(0), OP.i32Const(16), OP.i32x4ShrU(),
    OP.i32Const(0x8000), OP.i32x4Splat(), OP.v128And(), OP.localSet(1),

    // abs = bits & 0x7FFFFFFF
    OP.localGet(0), OP.i32Const(0x7fffffff), OP.i32x4Splat(), OP.v128And(), OP.localTee(2),

    // zeroMask = (abs >=u 0x7F800000) | (abs <u 0x38800000)
    OP.i32Const(0x7f800000), OP.i32x4Splat(), OP.i32x4GeU(),
    OP.localGet(2), OP.i32Const(0x38800000), OP.i32x4Splat(), OP.i32x4LtU(),
    OP.v128Or(), OP.localSet(7),

    // val = abs + 0x00001000 (carry-safe rounding)
    OP.localGet(2), OP.i32Const(0x00001000), OP.i32x4Splat(), OP.i32x4Add(), OP.localTee(3),

    // exp = (val >>u 23) - 112
    OP.i32Const(23), OP.i32x4ShrU(),
    OP.i32Const(112), OP.i32x4Splat(), OP.i32x4Sub(), OP.localTee(4),

    // isOvf = (abs >=u 0x477FE000) | (exp >=s 31)
    OP.i32Const(31), OP.i32x4Splat(), OP.i32x4GeS(),
    OP.localGet(2), OP.i32Const(0x477fe000), OP.i32x4Splat(), OP.i32x4GeU(),
    OP.v128Or(), OP.localSet(6),

    // norm = sign | (exp << 10) | ((val >>u 13) & 0x03FF)
    OP.localGet(1),
    OP.localGet(4), OP.i32Const(10), OP.i32x4Shl(), OP.v128Or(),
    OP.localGet(3), OP.i32Const(13), OP.i32x4ShrU(),
    OP.i32Const(0x03ff), OP.i32x4Splat(), OP.v128And(), OP.v128Or(),
    OP.localSet(5),

    // res = bitselect(sign | 0x7BFF, norm, isOvf)
    OP.localGet(1), OP.i32Const(0x7bff), OP.i32x4Splat(), OP.v128Or(),
    OP.localGet(5),
    OP.localGet(6),
    OP.v128Bitselect(),

    // flush NaN/Inf & subnormal/underflow to 0: res & ~zeroMask
    OP.localGet(7),
    OP.v128AndNot(),
  ]));
}

// 8: ifft_cols_simd(rePtr: i32, imPtr: i32)
// Processes 4 adjacent columns at once in SIMD128 f32x4 across all 128 rows (L1-resident!)
{
  // params: 0=rePtr, 1=imPtr
  // i32 locals: 2=colOff, 3=r, 4=br, 5=pA, 6=pB, 7=half, 8=m, 9=j, 10=k, 11=twBase, 12=pAI, 13=pBI
  // v128 locals: 14=ar, 15=ai, 16=b_r, 17=b_i, 18=wr, 19=wi, 20=tr, 21=ti
  funcs.push(encodeFunc([[12, I32], [8, V128]], [
    OP.i32Const(0), OP.localSet(2), // colOff = 0, 16, 32, ..., 496 (step 16 bytes = 4 f32s)
    OP.loop(), // col loop
      // 1) In-place bit-reversal row permutation for this 4-column stripe
      OP.i32Const(0), OP.localSet(3),
      OP.loop(),
        OP.i32Const(MEM_BITREV), OP.localGet(3), OP.i32Const(2), OP.i32Shl(), OP.i32Add(),
        OP.i32Load(), OP.localTee(4),
        OP.localGet(3), OP.i32GtS(),
        OP.if_(),
          // pA = rePtr + r*512 + colOff, pB = rePtr + br*512 + colOff
          OP.localGet(0), OP.localGet(3), OP.i32Const(9), OP.i32Shl(), OP.i32Add(), OP.localGet(2), OP.i32Add(), OP.localSet(5),
          OP.localGet(0), OP.localGet(4), OP.i32Const(9), OP.i32Shl(), OP.i32Add(), OP.localGet(2), OP.i32Add(), OP.localTee(6),
          OP.v128Load(), OP.localSet(16),
          OP.localGet(5), OP.v128Load(), OP.localSet(14),
          OP.localGet(5), OP.localGet(16), OP.v128Store(),
          OP.localGet(6), OP.localGet(14), OP.v128Store(),

          // Swap im stripe
          OP.localGet(1), OP.localGet(3), OP.i32Const(9), OP.i32Shl(), OP.i32Add(), OP.localGet(2), OP.i32Add(), OP.localSet(5),
          OP.localGet(1), OP.localGet(4), OP.i32Const(9), OP.i32Shl(), OP.i32Add(), OP.localGet(2), OP.i32Add(), OP.localTee(6),
          OP.v128Load(), OP.localSet(16),
          OP.localGet(5), OP.v128Load(), OP.localSet(14),
          OP.localGet(5), OP.localGet(16), OP.v128Store(),
          OP.localGet(6), OP.localGet(14), OP.v128Store(),
        OP.end(),
        OP.localGet(3), OP.i32Const(1), OP.i32Add(), OP.localTee(3),
        OP.i32Const(N), OP.i32LtS(), OP.br_if(0),
      OP.end(),

      // 2) Radix-2 Cooley-Tukey butterfly stages: half = 1,2,4,8,16,32,64
      OP.i32Const(1), OP.localSet(7),
      OP.loop(), // stage loop
        OP.localGet(7), OP.i32Const(1), OP.i32Shl(), OP.localSet(8), // m = half * 2
        OP.localGet(7), OP.i32Const(1), OP.i32Sub(), OP.localSet(11), // twBase = half - 1
        OP.i32Const(0), OP.localSet(9),
        OP.loop(), // j loop
          OP.i32Const(MEM_TW_RE), OP.localGet(11), OP.localGet(9), OP.i32Add(), OP.i32Const(2), OP.i32Shl(), OP.i32Add(),
          OP.f32Load(), OP.f32x4Splat(), OP.localSet(18),
          OP.i32Const(MEM_TW_IM), OP.localGet(11), OP.localGet(9), OP.i32Add(), OP.i32Const(2), OP.i32Shl(), OP.i32Add(),
          OP.f32Load(), OP.f32x4Splat(), OP.localSet(19),

          OP.localGet(9), OP.localSet(10), // k = j
          OP.loop(), // butterfly group loop (step m)
            OP.localGet(0), OP.localGet(10), OP.i32Const(9), OP.i32Shl(), OP.i32Add(), OP.localGet(2), OP.i32Add(), OP.localTee(5),
            OP.localGet(7), OP.i32Const(9), OP.i32Shl(), OP.i32Add(), OP.localSet(6),
            OP.localGet(1), OP.localGet(10), OP.i32Const(9), OP.i32Shl(), OP.i32Add(), OP.localGet(2), OP.i32Add(), OP.localTee(12),
            OP.localGet(7), OP.i32Const(9), OP.i32Shl(), OP.i32Add(), OP.localSet(13),

            OP.localGet(5), OP.v128Load(), OP.localSet(14),
            OP.localGet(12), OP.v128Load(), OP.localSet(15),
            OP.localGet(6), OP.v128Load(), OP.localSet(16),
            OP.localGet(13), OP.v128Load(), OP.localSet(17),

            // tr = br*wr - bi*wi
            OP.localGet(16), OP.localGet(18), OP.f32x4Mul(),
            OP.localGet(17), OP.localGet(19), OP.f32x4Mul(),
            OP.f32x4Sub(), OP.localSet(20),
            // ti = br*wi + bi*wr
            OP.localGet(16), OP.localGet(19), OP.f32x4Mul(),
            OP.localGet(17), OP.localGet(18), OP.f32x4Mul(),
            OP.f32x4Add(), OP.localSet(21),

            OP.localGet(5), OP.localGet(14), OP.localGet(20), OP.f32x4Add(), OP.v128Store(),
            OP.localGet(12), OP.localGet(15), OP.localGet(21), OP.f32x4Add(), OP.v128Store(),
            OP.localGet(6), OP.localGet(14), OP.localGet(20), OP.f32x4Sub(), OP.v128Store(),
            OP.localGet(13), OP.localGet(15), OP.localGet(21), OP.f32x4Sub(), OP.v128Store(),

            OP.localGet(10), OP.localGet(8), OP.i32Add(), OP.localTee(10),
            OP.i32Const(N), OP.i32LtS(), OP.br_if(0),
          OP.end(),

          OP.localGet(9), OP.i32Const(1), OP.i32Add(), OP.localTee(9),
          OP.localGet(7), OP.i32LtS(), OP.br_if(0),
        OP.end(),

        OP.localGet(7), OP.i32Const(1), OP.i32Shl(), OP.localTee(7),
        OP.i32Const(N), OP.i32LtS(), OP.br_if(0),
      OP.end(),

      OP.localGet(2), OP.i32Const(16), OP.i32Add(), OP.localTee(2),
      OP.i32Const(ROW_BYTES), OP.i32LtS(), OP.br_if(0),
    OP.end(),
  ]));
}

// 9: transpose_128(srcPtr: i32, dstPtr: i32)
// SIMD128 4x4 block transpose using i8x16.shuffle
{
  // params: 0=src, 1=dst
  // i32 locals: 2=z, 3=x, 4=sp, 5=dp
  // v128 locals: 6=r0, 7=r1, 8=r2, 9=r3, 10=t0, 11=t1, 12=t2, 13=t3
  funcs.push(encodeFunc([[4, I32], [8, V128]], [
    OP.i32Const(0), OP.localSet(2),
    OP.loop(),
      OP.i32Const(0), OP.localSet(3),
      OP.loop(),
        OP.localGet(0), OP.localGet(2), OP.i32Const(9), OP.i32Shl(), OP.i32Add(),
        OP.localGet(3), OP.i32Const(2), OP.i32Shl(), OP.i32Add(), OP.localTee(4),
        OP.v128Load(4, 0), OP.localSet(6),
        OP.localGet(4), OP.v128Load(4, 512), OP.localSet(7),
        OP.localGet(4), OP.v128Load(4, 1024), OP.localSet(8),
        OP.localGet(4), OP.v128Load(4, 1536), OP.localSet(9),

        // t0 = [r0.0, r1.0, r0.1, r1.1]
        OP.localGet(6), OP.localGet(7), f32x4Shuffle(0, 4, 1, 5), OP.localSet(10),
        // t1 = [r2.0, r3.0, r2.1, r3.1]
        OP.localGet(8), OP.localGet(9), f32x4Shuffle(0, 4, 1, 5), OP.localSet(11),
        // t2 = [r0.2, r1.2, r0.3, r1.3]
        OP.localGet(6), OP.localGet(7), f32x4Shuffle(2, 6, 3, 7), OP.localSet(12),
        // t3 = [r2.2, r3.2, r2.3, r3.3]
        OP.localGet(8), OP.localGet(9), f32x4Shuffle(2, 6, 3, 7), OP.localSet(13),

        // dp = dst + x*512 + z*4
        OP.localGet(1), OP.localGet(3), OP.i32Const(9), OP.i32Shl(), OP.i32Add(),
        OP.localGet(2), OP.i32Const(2), OP.i32Shl(), OP.i32Add(), OP.localTee(5),
        OP.localGet(10), OP.localGet(11), f32x4Shuffle(0, 1, 4, 5), OP.v128Store(4, 0),
        OP.localGet(5), OP.localGet(10), OP.localGet(11), f32x4Shuffle(2, 3, 6, 7), OP.v128Store(4, 512),
        OP.localGet(5), OP.localGet(12), OP.localGet(13), f32x4Shuffle(0, 1, 4, 5), OP.v128Store(4, 1024),
        OP.localGet(5), OP.localGet(12), OP.localGet(13), f32x4Shuffle(2, 3, 6, 7), OP.v128Store(4, 1536),

        OP.localGet(3), OP.i32Const(4), OP.i32Add(), OP.localTee(3),
        OP.i32Const(N), OP.i32LtS(), OP.br_if(0),
      OP.end(),
      OP.localGet(2), OP.i32Const(4), OP.i32Add(), OP.localTee(2),
      OP.i32Const(N), OP.i32LtS(), OP.br_if(0),
    OP.end(),
  ]));
}

// 10: sample_plane(basePtr: i32, u: f32, v: f32) -> f32 (bilinear periodic)
{
  // params: 0=base, 1=u, 2=v
  // locals: i32: 3=x0, 4=z0, 5=x1, 6=z1; f32: 7=fx, 8=fz, 9=tx, 10=tz, 11=v00, 12=v10, 13=v01, 14=v11
  funcs.push(encodeFunc([[4, I32], [8, F32]], [
    // Half-texel center offset matching WebGPU bilinear texel centers
    OP.localGet(1), OP.localGet(1), OP.f32Floor(), OP.f32Sub(), OP.f32Const(128.0), OP.f32Mul(), OP.f32Const(0.5), OP.f32Sub(), OP.localTee(7),
    OP.f32Floor(), OP.i32TruncF32S(), OP.i32Const(127), OP.i32And(), OP.localTee(3),
    OP.i32Const(1), OP.i32Add(), OP.i32Const(127), OP.i32And(), OP.localSet(5),
    OP.localGet(7), OP.localGet(7), OP.f32Floor(), OP.f32Sub(), OP.localSet(9),

    OP.localGet(2), OP.localGet(2), OP.f32Floor(), OP.f32Sub(), OP.f32Const(128.0), OP.f32Mul(), OP.f32Const(0.5), OP.f32Sub(), OP.localTee(8),
    OP.f32Floor(), OP.i32TruncF32S(), OP.i32Const(127), OP.i32And(), OP.localTee(4),
    OP.i32Const(1), OP.i32Add(), OP.i32Const(127), OP.i32And(), OP.localSet(6),
    OP.localGet(8), OP.localGet(8), OP.f32Floor(), OP.f32Sub(), OP.localSet(10),

    OP.localGet(0), OP.localGet(4), OP.i32Const(9), OP.i32Shl(), OP.i32Add(), OP.localGet(3), OP.i32Const(2), OP.i32Shl(), OP.i32Add(), OP.f32Load(), OP.localSet(11),
    OP.localGet(0), OP.localGet(4), OP.i32Const(9), OP.i32Shl(), OP.i32Add(), OP.localGet(5), OP.i32Const(2), OP.i32Shl(), OP.i32Add(), OP.f32Load(), OP.localSet(12),
    OP.localGet(0), OP.localGet(6), OP.i32Const(9), OP.i32Shl(), OP.i32Add(), OP.localGet(3), OP.i32Const(2), OP.i32Shl(), OP.i32Add(), OP.f32Load(), OP.localSet(13),
    OP.localGet(0), OP.localGet(6), OP.i32Const(9), OP.i32Shl(), OP.i32Add(), OP.localGet(5), OP.i32Const(2), OP.i32Shl(), OP.i32Add(), OP.f32Load(), OP.localSet(14),

    // lerp(lerp(v00, v10, tx), lerp(v01, v11, tx), tz)
    OP.localGet(11), OP.localGet(12), OP.localGet(11), OP.f32Sub(), OP.localGet(9), OP.f32Mul(), OP.f32Add(),
    OP.localSet(11),
    OP.localGet(13), OP.localGet(14), OP.localGet(13), OP.f32Sub(), OP.localGet(9), OP.f32Mul(), OP.f32Add(),
    OP.localGet(11), OP.f32Sub(), OP.localGet(10), OP.f32Mul(), OP.localGet(11), OP.f32Add(),
  ]));
}

// 11: init_spectrum(windSpeed, windDir, choppiness, swell, seed)
{
  // params: 0=windSpeed, 1=windDir, 2=choppiness, 3=swell, 4=seed
  // i32 locals: 5=c, 6=z, 7=x, 8=specBase, 9=idxOff, 10=nx, 11=nz, 12=foamPtr
  // f32 locals: 13=wCos, 14=wSin, 15=L, 16=dk, 17=kMin, 18=kMax, 19=kx, 20=kz, 21=kLen, 22=Lp, 23=amp, 24=dot, 25=omega, 26=band, 27=tmp, 28=kL
  funcs.push(encodeFunc([[8, I32], [16, F32]], [
    OP.call(F_INIT_TABLES),

    // Clamp windSpeed to [1.0, 40.0]
    OP.localGet(0), OP.f32Const(1.0), OP.f32Max(), OP.f32Const(40.0), OP.f32Min(), OP.localSet(0),
    OP.i32Const(MEM_WIND), OP.localGet(0), OP.f32Store(),
    OP.i32Const(MEM_CHOP), OP.localGet(2), OP.f32Const(0.0), OP.f32Max(), OP.f32Const(2.5), OP.f32Min(), OP.f32Store(),

    // wCos, wSin
    OP.localGet(1), OP.call(F_COS), OP.localSet(13),
    OP.localGet(1), OP.call(F_SIN), OP.localSet(14),

    // Lp = V^2 / g (softly capped so 32 m/s gale is dramatic yet physically well-behaved)
    OP.localGet(0), OP.localGet(0), OP.f32Mul(), OP.f32Const(G), OP.f32Div(),
    OP.f32Const(42.0), OP.f32Min(), OP.localSet(22),

    // Loop c = 0..2
    OP.i32Const(0), OP.localSet(5),
    OP.loop(),
      // Seed PRNG per cascade (avoid 0)
      OP.i32Const(MEM_RNG),
      OP.localGet(4), OP.localGet(5), OP.i32Const(7919), OP.i32Mul(), OP.i32Add(), OP.i32Const(0x9e3779b9), OP.i32Xor(),
      OP.localTee(9), OP.i32Eqz(), OP.if_(I32), OP.i32Const(1337), OP.else_(), OP.localGet(9), OP.end(),
      OP.i32Store(),

      OP.i32Const(MEM_TILE_LEN), OP.localGet(5), OP.i32Const(2), OP.i32Shl(), OP.i32Add(), OP.f32Load(), OP.localSet(15),
      OP.f32Const(TWO_PI), OP.localGet(15), OP.f32Div(), OP.localSet(16), // dk
      OP.i32Const(MEM_KMIN), OP.localGet(5), OP.i32Const(2), OP.i32Shl(), OP.i32Add(), OP.f32Load(), OP.localSet(17),
      OP.i32Const(MEM_KMAX), OP.localGet(5), OP.i32Const(2), OP.i32Shl(), OP.i32Add(), OP.f32Load(), OP.localSet(18),
      OP.i32Const(MEM_SPEC_BASE), OP.localGet(5), OP.i32Const(SPEC_STRIDE), OP.i32Mul(), OP.i32Add(), OP.localSet(8),
      OP.i32Const(MEM_FOAM_BASE), OP.localGet(5), OP.i32Const(PLANE_BYTES), OP.i32Mul(), OP.i32Add(), OP.localSet(12),

      OP.i32Const(0), OP.localSet(6), // z = 0..127
      OP.loop(),
        OP.localGet(6), OP.i32Const(64), OP.i32LtS(),
        OP.if_(I32), OP.localGet(6), OP.else_(), OP.localGet(6), OP.i32Const(N), OP.i32Sub(), OP.end(),
        OP.localSet(11),
        OP.localGet(11), OP.f32ConvertI32S(), OP.localGet(16), OP.f32Mul(), OP.localSet(20), // kz

        OP.i32Const(0), OP.localSet(7), // x = 0..127
        OP.loop(),
          OP.localGet(7), OP.i32Const(64), OP.i32LtS(),
          OP.if_(I32), OP.localGet(7), OP.else_(), OP.localGet(7), OP.i32Const(N), OP.i32Sub(), OP.end(),
          OP.localSet(10),
          OP.localGet(10), OP.f32ConvertI32S(), OP.localGet(16), OP.f32Mul(), OP.localSet(19), // kx

          OP.localGet(6), OP.i32Const(9), OP.i32Shl(), OP.localGet(7), OP.i32Const(2), OP.i32Shl(), OP.i32Add(), OP.localSet(9),

          // kLen = sqrt(kx*kx + kz*kz)
          OP.localGet(19), OP.localGet(19), OP.f32Mul(),
          OP.localGet(20), OP.localGet(20), OP.f32Mul(),
          OP.f32Add(), OP.f32Sqrt(), OP.localTee(21),

          // omega = sqrt(G * kLen)
          OP.f32Const(G), OP.f32Mul(), OP.f32Sqrt(), OP.localSet(25),
          OP.localGet(8), OP.localGet(9), OP.i32Add(), OP.i32Const(SPEC_OMEGA), OP.i32Add(), OP.localGet(25), OP.f32Store(),

          // Reset foam on spectrum re-init
          OP.localGet(12), OP.localGet(9), OP.i32Add(), OP.f32Const(0.0), OP.f32Store(),

          // Zero DC and out-of-band frequencies
          OP.localGet(21), OP.f32Const(1e-4), OP.f32Lt(),
          OP.localGet(21), OP.localGet(17), OP.f32Lt(), OP.i32Or(),
          OP.localGet(21), OP.localGet(18), OP.f32Ge(), OP.i32Or(),
          OP.if_(),
            OP.localGet(8), OP.localGet(9), OP.i32Add(), OP.i32Const(SPEC_H0_RE), OP.i32Add(), OP.f32Const(0.0), OP.f32Store(),
            OP.localGet(8), OP.localGet(9), OP.i32Add(), OP.i32Const(SPEC_H0_IM), OP.i32Add(), OP.f32Const(0.0), OP.f32Store(),
            OP.localGet(8), OP.localGet(9), OP.i32Add(), OP.i32Const(SPEC_KX_N), OP.i32Add(), OP.f32Const(0.0), OP.f32Store(),
            OP.localGet(8), OP.localGet(9), OP.i32Add(), OP.i32Const(SPEC_KZ_N), OP.i32Add(), OP.f32Const(0.0), OP.f32Store(),
          OP.else_(),
            // Store normalized kx, kz
            OP.localGet(8), OP.localGet(9), OP.i32Add(), OP.i32Const(SPEC_KX_N), OP.i32Add(),
            OP.localGet(19), OP.localGet(21), OP.f32Div(), OP.f32Store(),
            OP.localGet(8), OP.localGet(9), OP.i32Add(), OP.i32Const(SPEC_KZ_N), OP.i32Add(),
            OP.localGet(20), OP.localGet(21), OP.f32Div(), OP.f32Store(),

            // Phillips + JONSWAP peak sharpening:
            // kL = kLen * Lp
            OP.localGet(21), OP.localGet(22), OP.f32Mul(), OP.localSet(28),
            // exp(-1 / (kL*kL)) / kLen^4 * exp(-(kLen * 0.012)^2)
            OP.f32Const(-1.0), OP.localGet(28), OP.localGet(28), OP.f32Mul(), OP.f32Const(1e-6), OP.f32Max(), OP.f32Div(),
            OP.localGet(21), OP.f32Const(0.012), OP.f32Mul(), OP.localTee(27), OP.localGet(27), OP.f32Mul(), OP.f32Sub(),
            OP.call(F_EXP),
            OP.localGet(21), OP.localGet(21), OP.f32Mul(), OP.localTee(27), OP.localGet(27), OP.f32Mul(),
            OP.f32Div(), OP.localSet(23),

            // JONSWAP peak enhancement near kp = 1 / Lp
            OP.localGet(21), OP.localGet(22), OP.f32Mul(), OP.f32Const(1.0), OP.f32Sub(),
            OP.f32Const(0.55), OP.f32Div(), OP.localTee(27), OP.localGet(27), OP.f32Mul(), OP.f32Neg(),
            OP.call(F_EXP),
            OP.f32Const(0.8), OP.localGet(3), OP.f32Const(1.2), OP.f32Mul(), OP.f32Add(),
            OP.f32Mul(), OP.f32Const(1.0), OP.f32Add(),
            OP.localGet(23), OP.f32Mul(), OP.localSet(23),

            // Directional spreading with windDir + swell narrowing
            OP.localGet(19), OP.localGet(13), OP.f32Mul(),
            OP.localGet(20), OP.localGet(14), OP.f32Mul(),
            OP.f32Add(), OP.localGet(21), OP.f32Div(), OP.localTee(24),
            OP.f32Const(0.0), OP.f32Gt(),
            OP.if_(F32),
              OP.localGet(24), OP.localGet(24), OP.f32Mul(),
              // blend stronger directional focus with swell
              OP.f32Const(1.0), OP.localGet(3), OP.f32Const(0.4), OP.f32Mul(), OP.f32Sub(),
              OP.localGet(24), OP.localGet(24), OP.f32Mul(), OP.localGet(3), OP.f32Const(0.4), OP.f32Mul(), OP.f32Mul(),
              OP.f32Add(), OP.f32Mul(),
            OP.else_(),
              OP.f32Const(0.08),
              OP.localGet(24), OP.localGet(24), OP.f32Mul(), OP.f32Mul(),
            OP.end(),
            OP.localGet(23), OP.f32Mul(),

            // Cascade amplitude tuning & dk^2 discrete normalization
            // ampScale = 0.0028 * (windSpeed/12)^0.35 -> natural wave height across 2..32 m/s
            OP.f32Const(0.0032), OP.f32Mul(),
            // Boost cascade 0 gently with swell
            OP.localGet(5), OP.i32Eqz(),
            OP.if_(F32), OP.f32Const(0.85), OP.localGet(3), OP.f32Const(1.1), OP.f32Mul(), OP.f32Add(),
            OP.else_(), OP.f32Const(1.0), OP.end(),
            OP.f32Mul(),
            // Multiply by dk^2 (since unnormalized FFT sums energy directly)
            OP.localGet(16), OP.localGet(16), OP.f32Mul(), OP.f32Mul(),
            // sqrt(0.5 * S * dk^2)
            OP.f32Const(0.5), OP.f32Mul(), OP.f32Sqrt(),
            // Clamp extreme low-k spike
            OP.f32Const(0.65), OP.f32Min(),
            OP.localSet(23),

            // h0 = gauss * amp + i * gauss * amp
            OP.localGet(8), OP.localGet(9), OP.i32Add(), OP.i32Const(SPEC_H0_RE), OP.i32Add(),
            OP.call(F_GAUSS), OP.localGet(23), OP.f32Mul(), OP.f32Store(),
            OP.localGet(8), OP.localGet(9), OP.i32Add(), OP.i32Const(SPEC_H0_IM), OP.i32Add(),
            OP.call(F_GAUSS), OP.localGet(23), OP.f32Mul(), OP.f32Store(),
          OP.end(),

          OP.localGet(7), OP.i32Const(1), OP.i32Add(), OP.localTee(7),
          OP.i32Const(N), OP.i32LtS(), OP.br_if(0),
        OP.end(),

        OP.localGet(6), OP.i32Const(1), OP.i32Add(), OP.localTee(6),
        OP.i32Const(N), OP.i32LtS(), OP.br_if(0),
      OP.end(),

      OP.localGet(5), OP.i32Const(1), OP.i32Add(), OP.localTee(5),
      OP.i32Const(3), OP.i32LtS(), OP.br_if(0),
    OP.end(),

    // Pre-bake h0*(-k) into contiguous arrays (SPEC_H0N_RE, SPEC_H0N_IM) for aligned SIMD step()
    OP.i32Const(0), OP.localSet(5),
    OP.loop(),
      OP.i32Const(MEM_SPEC_BASE), OP.localGet(5), OP.i32Const(SPEC_STRIDE), OP.i32Mul(), OP.i32Add(), OP.localSet(8),
      OP.i32Const(0), OP.localSet(6),
      OP.loop(),
        OP.i32Const(0), OP.localSet(7),
        OP.loop(),
          OP.localGet(6), OP.i32Const(9), OP.i32Shl(), OP.localGet(7), OP.i32Const(2), OP.i32Shl(), OP.i32Add(), OP.localSet(9),
          // negOff = ((-z & 127) << 9) + ((-x & 127) << 2)
          OP.i32Const(0), OP.localGet(6), OP.i32Sub(), OP.i32Const(127), OP.i32And(), OP.i32Const(9), OP.i32Shl(),
          OP.i32Const(0), OP.localGet(7), OP.i32Sub(), OP.i32Const(127), OP.i32And(), OP.i32Const(2), OP.i32Shl(),
          OP.i32Add(), OP.localSet(10),
          OP.localGet(8), OP.localGet(9), OP.i32Add(), OP.i32Const(SPEC_H0N_RE), OP.i32Add(),
          OP.localGet(8), OP.localGet(10), OP.i32Add(), OP.i32Const(SPEC_H0_RE), OP.i32Add(), OP.f32Load(), OP.f32Store(),
          OP.localGet(8), OP.localGet(9), OP.i32Add(), OP.i32Const(SPEC_H0N_IM), OP.i32Add(),
          OP.localGet(8), OP.localGet(10), OP.i32Add(), OP.i32Const(SPEC_H0_IM), OP.i32Add(), OP.f32Load(), OP.f32Neg(), OP.f32Store(),
          OP.localGet(7), OP.i32Const(1), OP.i32Add(), OP.localTee(7),
          OP.i32Const(N), OP.i32LtS(), OP.br_if(0),
        OP.end(),
        OP.localGet(6), OP.i32Const(1), OP.i32Add(), OP.localTee(6),
        OP.i32Const(N), OP.i32LtS(), OP.br_if(0),
      OP.end(),
      OP.localGet(5), OP.i32Const(1), OP.i32Add(), OP.localTee(5),
      OP.i32Const(3), OP.i32LtS(), OP.br_if(0),
    OP.end(),
  ]));
}

// 12: step(time: f32, dt: f32, foamDecay: f32)
{
  // params: 0=time, 1=dt, 2=foamDecay
  // i32 locals: 3=c, 4=z, 5=x, 6=specBase, 7=off, 8=unused, 9=outPtr, 10=foamPtr, 11=surfPtr, 12=xm, 13=xp, 14=zm, 15=zp, 16=pk0, 17=pk1
  // f32 locals: 18..28 unused/misc, 29=chop, 30=inv2Cell, 31=h, 32=dx, 33=dz, 34=jxx, 35=jzz, 36=jxz, 37=jac, 38=foamVal, 39=decayMul, 40=windNorm
  // v128 locals: 41=vTime, 42=vAng, 43=vR, 44=vR2, 45=vSin, 46=vCos, 47=vH0r, 48=vH0i, 49=vH0nr, 50=vH0ni, 51=vHtr, 52=vHti, 53=vOne, 54=vPi, 55=vNegPi, 56=vInv2Pi, 57=v2Pi, 58=vHalfPi, 59=vTmp
  funcs.push(encodeFunc([[15, I32], [23, F32], [19, V128]], [
    // chop = curChoppiness, decayMul = exp(-foamDecay * max(dt, 0))
    OP.i32Const(MEM_CHOP), OP.f32Load(), OP.localSet(29),
    OP.localGet(2), OP.f32Const(0.0), OP.f32Max(), OP.f32Neg(),
    OP.localGet(1), OP.f32Const(0.0), OP.f32Max(), OP.f32Const(0.2), OP.f32Min(), OP.f32Mul(),
    OP.call(F_EXP), OP.localSet(39),
    // windNorm = clamp((windSpeed - 3.0) / 14.0, 0.0, 1.0)
    OP.i32Const(MEM_WIND), OP.f32Load(), OP.f32Const(3.0), OP.f32Sub(), OP.f32Const(14.0), OP.f32Div(),
    OP.f32Const(0.0), OP.f32Max(), OP.f32Const(1.0), OP.f32Min(), OP.localSet(40),

    OP.i32Const(0), OP.localSet(3), // cascade loop
    OP.loop(),
      OP.i32Const(MEM_SPEC_BASE), OP.localGet(3), OP.i32Const(SPEC_STRIDE), OP.i32Mul(), OP.i32Add(), OP.localSet(6),
      OP.i32Const(MEM_OUT_BASE), OP.localGet(3), OP.i32Const(OUT_BYTES), OP.i32Mul(), OP.i32Add(), OP.localSet(9),
      OP.i32Const(MEM_FOAM_BASE), OP.localGet(3), OP.i32Const(PLANE_BYTES), OP.i32Mul(), OP.i32Add(), OP.localSet(10),
      OP.i32Const(MEM_SURF_H), OP.localGet(3), OP.i32Const(PLANE_BYTES), OP.i32Mul(), OP.i32Add(), OP.localSet(11),

      // inv2Cell = N / (2 * L)
      OP.f32Const(64.0),
      OP.i32Const(MEM_TILE_LEN), OP.localGet(3), OP.i32Const(2), OP.i32Shl(), OP.i32Add(), OP.f32Load(),
      OP.f32Div(), OP.localSet(30),

      // 1) SIMD128 4-wide spectrum evaluation (re-splat trig constants since Pass 3 reuses v128 locals 41..59)
      OP.localGet(0), OP.f32x4Splat(), OP.localSet(41),
      OP.f32Const(1.0), OP.f32x4Splat(), OP.localSet(53),
      OP.f32Const(PI), OP.f32x4Splat(), OP.localSet(54),
      OP.f32Const(-PI), OP.f32x4Splat(), OP.localSet(55),
      OP.f32Const(INV_TWO_PI), OP.f32x4Splat(), OP.localSet(56),
      OP.f32Const(TWO_PI), OP.f32x4Splat(), OP.localSet(57),
      OP.f32Const(HALF_PI), OP.f32x4Splat(), OP.localSet(58),

      OP.i32Const(0), OP.localSet(7),
      OP.loop(),
        // vAng = omega * time
        OP.localGet(6), OP.localGet(7), OP.i32Add(), OP.v128Load(4, SPEC_OMEGA),
        OP.localGet(41), OP.f32x4Mul(), OP.localSet(42),
        // sin(vAng): wrap to [-PI, PI], branchless fold to [-PI/2, PI/2], deg-7 Horner
        OP.localGet(42),
        OP.localGet(42), OP.localGet(56), OP.f32x4Mul(), OP.f32x4Nearest(),
        OP.localGet(57), OP.f32x4Mul(), OP.f32x4Sub(), OP.localTee(43),
        OP.localGet(54), OP.localGet(43), OP.f32x4Sub(), OP.f32x4Min(),
        OP.localGet(55), OP.localGet(43), OP.f32x4Sub(), OP.f32x4Max(), OP.localTee(43),
        OP.localGet(43), OP.f32x4Mul(), OP.localSet(44),
        OP.localGet(44), OP.f32Const(-0.0001984127), OP.f32x4Splat(), OP.f32x4Mul(),
        OP.f32Const(0.0083333333), OP.f32x4Splat(), OP.f32x4Add(),
        OP.localGet(44), OP.f32x4Mul(), OP.f32Const(-0.1666666667), OP.f32x4Splat(), OP.f32x4Add(),
        OP.localGet(44), OP.f32x4Mul(), OP.localGet(53), OP.f32x4Add(),
        OP.localGet(43), OP.f32x4Mul(), OP.localSet(45), // vSin

        // cos(vAng) = sin(vAng + HALF_PI)
        OP.localGet(42), OP.localGet(58), OP.f32x4Add(), OP.localTee(43),
        OP.localGet(43), OP.localGet(56), OP.f32x4Mul(), OP.f32x4Nearest(),
        OP.localGet(57), OP.f32x4Mul(), OP.f32x4Sub(), OP.localTee(43),
        OP.localGet(54), OP.localGet(43), OP.f32x4Sub(), OP.f32x4Min(),
        OP.localGet(55), OP.localGet(43), OP.f32x4Sub(), OP.f32x4Max(), OP.localTee(43),
        OP.localGet(43), OP.f32x4Mul(), OP.localSet(44),
        OP.localGet(44), OP.f32Const(-0.0001984127), OP.f32x4Splat(), OP.f32x4Mul(),
        OP.f32Const(0.0083333333), OP.f32x4Splat(), OP.f32x4Add(),
        OP.localGet(44), OP.f32x4Mul(), OP.f32Const(-0.1666666667), OP.f32x4Splat(), OP.f32x4Add(),
        OP.localGet(44), OP.f32x4Mul(), OP.localGet(53), OP.f32x4Add(),
        OP.localGet(43), OP.f32x4Mul(), OP.localSet(46), // vCos

        // Load h0 and pre-baked h0*(-k)
        OP.localGet(6), OP.localGet(7), OP.i32Add(), OP.v128Load(4, SPEC_H0_RE), OP.localSet(47),
        OP.localGet(6), OP.localGet(7), OP.i32Add(), OP.v128Load(4, SPEC_H0_IM), OP.localSet(48),
        OP.localGet(6), OP.localGet(7), OP.i32Add(), OP.v128Load(4, SPEC_H0N_RE), OP.localSet(49),
        OP.localGet(6), OP.localGet(7), OP.i32Add(), OP.v128Load(4, SPEC_H0N_IM), OP.localSet(50),

        // htr = (h0r + h0nr)*cos + (h0ni - h0i)*sin
        OP.localGet(47), OP.localGet(49), OP.f32x4Add(), OP.localGet(46), OP.f32x4Mul(),
        OP.localGet(50), OP.localGet(48), OP.f32x4Sub(), OP.localGet(45), OP.f32x4Mul(),
        OP.f32x4Add(), OP.localSet(51),

        // hti = (h0r - h0nr)*sin + (h0i + h0ni)*cos
        OP.localGet(47), OP.localGet(49), OP.f32x4Sub(), OP.localGet(45), OP.f32x4Mul(),
        OP.localGet(48), OP.localGet(50), OP.f32x4Add(), OP.localGet(46), OP.f32x4Mul(),
        OP.f32x4Add(), OP.localSet(52),

        // FFT1 = (1 - kx_n) * h_tilde -> spatial (h, dx)
        OP.localGet(53),
        OP.localGet(6), OP.localGet(7), OP.i32Add(), OP.v128Load(4, SPEC_KX_N),
        OP.f32x4Sub(), OP.localSet(59),
        OP.localGet(7), OP.localGet(59), OP.localGet(51), OP.f32x4Mul(), OP.v128Store(4, MEM_FFT1_RE),
        OP.localGet(7), OP.localGet(59), OP.localGet(52), OP.f32x4Mul(), OP.v128Store(4, MEM_FFT1_IM),

        // FFT2 = i * kz_n * h_tilde -> spatial (dz, ...)
        OP.localGet(6), OP.localGet(7), OP.i32Add(), OP.v128Load(4, SPEC_KZ_N), OP.localSet(59),
        OP.localGet(7), OP.localGet(59), OP.f32x4Neg(), OP.localGet(52), OP.f32x4Mul(), OP.v128Store(4, MEM_FFT2_RE),
        OP.localGet(7), OP.localGet(59), OP.localGet(51), OP.f32x4Mul(), OP.v128Store(4, MEM_FFT2_IM),

        OP.localGet(7), OP.i32Const(16), OP.i32Add(), OP.localTee(7),
        OP.i32Const(PLANE_BYTES), OP.i32LtS(), OP.br_if(0),
      OP.end(),

      // 2) Run 2 SIMD128 2D IFFTs per cascade
      // FFT1 -> (h in FFT1_RE, dx in FFT1_IM)
      OP.i32Const(MEM_FFT1_RE), OP.i32Const(MEM_FFT1_IM), OP.call(F_FFT_COLS),
      OP.i32Const(MEM_FFT1_RE), OP.i32Const(MEM_TMP_RE), OP.call(F_TRANSPOSE),
      OP.i32Const(MEM_FFT1_IM), OP.i32Const(MEM_TMP_IM), OP.call(F_TRANSPOSE),
      OP.i32Const(MEM_TMP_RE), OP.i32Const(MEM_TMP_IM), OP.call(F_FFT_COLS),
      OP.i32Const(MEM_TMP_RE), OP.i32Const(MEM_FFT1_RE), OP.call(F_TRANSPOSE),
      OP.i32Const(MEM_TMP_IM), OP.i32Const(MEM_FFT1_IM), OP.call(F_TRANSPOSE),

      // FFT2 -> (dz in FFT2_RE)
      OP.i32Const(MEM_FFT2_RE), OP.i32Const(MEM_FFT2_IM), OP.call(F_FFT_COLS),
      OP.i32Const(MEM_FFT2_RE), OP.i32Const(MEM_TMP_RE), OP.call(F_TRANSPOSE),
      OP.i32Const(MEM_FFT2_IM), OP.i32Const(MEM_TMP_IM), OP.call(F_TRANSPOSE),
      OP.i32Const(MEM_TMP_RE), OP.i32Const(MEM_TMP_IM), OP.call(F_FFT_COLS),
      OP.i32Const(MEM_TMP_RE), OP.i32Const(MEM_FFT2_RE), OP.call(F_TRANSPOSE),

      // 3) SIMD128 (4 texels/iter): Jacobian folding, temporal foam, save surfH, branchless f32x4->rgba16float
      // Reuse v128 locals: 41=vZero, 42=vOne, 43=vChop, 44=vChopInv2, 45=vDecay, 46=vFoamScale, 47=vH, 48=vDx, 49=vDz, 50=vDxM, 51=vDxP, 52=vJxx, 53=vJzz, 54=vJxz, 55=vFoam, 56=vH16/vHD, 57=vD16/vZF, 58=vTmp, 59=vFoamThr
      OP.f32Const(0.0), OP.f32x4Splat(), OP.localSet(41),
      OP.f32Const(1.0), OP.f32x4Splat(), OP.localSet(42),
      OP.localGet(29), OP.f32x4Splat(), OP.localSet(43),
      OP.localGet(29), OP.localGet(30), OP.f32Mul(), OP.f32x4Splat(), OP.localSet(44), // chop * inv2Cell
      OP.localGet(39), OP.f32x4Splat(), OP.localSet(45), // decayMul
      OP.f32Const(1.85), OP.f32Const(0.25), OP.localGet(40), OP.f32Const(0.75), OP.f32Mul(), OP.f32Add(), OP.f32Mul(),
      OP.f32x4Splat(), OP.localSet(46), // foamScale
      OP.f32Const(0.68), OP.f32x4Splat(), OP.localSet(59), // foamThresh

      OP.i32Const(0), OP.localSet(4), // z = 0..127
      OP.loop(),
        OP.localGet(4), OP.i32Const(9), OP.i32Shl(), OP.localSet(8), // rowOff = z << 9
        OP.localGet(4), OP.i32Const(1), OP.i32Sub(), OP.i32Const(127), OP.i32And(), OP.i32Const(9), OP.i32Shl(), OP.localSet(14), // zmRowOff
        OP.localGet(4), OP.i32Const(1), OP.i32Add(), OP.i32Const(127), OP.i32And(), OP.i32Const(9), OP.i32Shl(), OP.localSet(15), // zpRowOff

        OP.i32Const(0), OP.localSet(5), // colOff = 0, 16, ..., 496
        OP.loop(),
          OP.localGet(8), OP.localGet(5), OP.i32Add(), OP.localSet(7), // off = rowOff + colOff

          // Load h, dx, dz (4 lanes)
          OP.localGet(7), OP.v128Load(4, MEM_FFT1_RE), OP.localSet(47),
          OP.localGet(7), OP.v128Load(4, MEM_FFT1_IM), OP.localSet(58), // raw dx
          OP.localGet(7), OP.v128Load(4, MEM_FFT2_RE), OP.localSet(54), // raw dz (temp in 54)

          // Save h for sample_surface
          OP.localGet(11), OP.localGet(7), OP.i32Add(), OP.localGet(47), OP.v128Store(4, 0),

          // Periodic dx[z, x+-1] and dz[z, x+-1] across 4 lanes (dxM/P in 50/51, dzM/P in 56/57)
          OP.localGet(5), OP.i32Eqz(),
          OP.if_(),
            // x=0: m = [val(127), val(0), val(1), val(2)], p = load(rowOff + 4)
            OP.localGet(58), OP.localGet(58), f32x4Shuffle(0, 0, 1, 2),
            OP.localGet(8), OP.f32Load(2, MEM_FFT1_IM + 508), OP.f32x4ReplaceLane(0), OP.localSet(50),
            OP.localGet(8), OP.v128Load(2, MEM_FFT1_IM + 4), OP.localSet(51),
            OP.localGet(54), OP.localGet(54), f32x4Shuffle(0, 0, 1, 2),
            OP.localGet(8), OP.f32Load(2, MEM_FFT2_RE + 508), OP.f32x4ReplaceLane(0), OP.localSet(56),
            OP.localGet(8), OP.v128Load(2, MEM_FFT2_RE + 4), OP.localSet(57),
          OP.else_(),
            OP.localGet(5), OP.i32Const(496), OP.i32Eq(),
            OP.if_(),
              // x=124: m = load(rowOff + 492), p = [val(125), val(126), val(127), val(0)]
              OP.localGet(8), OP.v128Load(2, MEM_FFT1_IM + 492), OP.localSet(50),
              OP.localGet(58), OP.localGet(58), f32x4Shuffle(1, 2, 3, 3),
              OP.localGet(8), OP.f32Load(2, MEM_FFT1_IM), OP.f32x4ReplaceLane(3), OP.localSet(51),
              OP.localGet(8), OP.v128Load(2, MEM_FFT2_RE + 492), OP.localSet(56),
              OP.localGet(54), OP.localGet(54), f32x4Shuffle(1, 2, 3, 3),
              OP.localGet(8), OP.f32Load(2, MEM_FFT2_RE), OP.f32x4ReplaceLane(3), OP.localSet(57),
            OP.else_(),
              OP.localGet(7), OP.v128Load(2, MEM_FFT1_IM - 4), OP.localSet(50),
              OP.localGet(7), OP.v128Load(2, MEM_FFT1_IM + 4), OP.localSet(51),
              OP.localGet(7), OP.v128Load(2, MEM_FFT2_RE - 4), OP.localSet(56),
              OP.localGet(7), OP.v128Load(2, MEM_FFT2_RE + 4), OP.localSet(57),
            OP.end(),
          OP.end(),

          // jxx = 1 + (dxP - dxM) * (chop * inv2Cell)
          OP.localGet(42),
          OP.localGet(51), OP.localGet(50), OP.f32x4Sub(),
          OP.localGet(44), OP.f32x4Mul(), OP.f32x4Add(), OP.localSet(52),

          // jzx = (dzP - dzM) * (chop * inv2Cell) -> saved in 56
          OP.localGet(57), OP.localGet(56), OP.f32x4Sub(),
          OP.localGet(44), OP.f32x4Mul(), OP.localSet(56),

          // Scaled dx, dz for rgba16float output
          OP.localGet(58), OP.localGet(43), OP.f32x4Mul(), OP.localSet(48),
          OP.localGet(54), OP.localGet(43), OP.f32x4Mul(), OP.localSet(49),

          // jzz = 1 + (dz[zp,x] - dz[zm,x]) * (chop * inv2Cell)
          OP.localGet(42),
          OP.localGet(15), OP.localGet(5), OP.i32Add(), OP.v128Load(4, MEM_FFT2_RE),
          OP.localGet(14), OP.localGet(5), OP.i32Add(), OP.v128Load(4, MEM_FFT2_RE),
          OP.f32x4Sub(), OP.localGet(44), OP.f32x4Mul(), OP.f32x4Add(), OP.localSet(53),

          // jxz = (dx[zp,x] - dx[zm,x]) * (chop * inv2Cell)
          OP.localGet(15), OP.localGet(5), OP.i32Add(), OP.v128Load(4, MEM_FFT1_IM),
          OP.localGet(14), OP.localGet(5), OP.i32Add(), OP.v128Load(4, MEM_FFT1_IM),
          OP.f32x4Sub(), OP.localGet(44), OP.f32x4Mul(), OP.localSet(54),

          // J = jxx * jzz - jxz * jzx
          OP.localGet(52), OP.localGet(53), OP.f32x4Mul(),
          OP.localGet(54), OP.localGet(56), OP.f32x4Mul(),
          OP.f32x4Sub(), OP.localSet(58),

          // newFoam = clamp((0.68 - J) * foamScale, 0, 1)
          OP.localGet(59), OP.localGet(58), OP.f32x4Sub(),
          OP.localGet(46), OP.f32x4Mul(),
          OP.localGet(41), OP.f32x4Max(), OP.localGet(42), OP.f32x4Min(),

          // foam = clamp(max(prevFoam * decayMul, newFoam), 0, 1)
          OP.localGet(10), OP.localGet(7), OP.i32Add(), OP.v128Load(4, 0),
          OP.localGet(45), OP.f32x4Mul(),
          OP.f32x4Max(), OP.localGet(41), OP.f32x4Max(), OP.localGet(42), OP.f32x4Min(),
          OP.localTee(55),
          OP.localGet(10), OP.localGet(7), OP.i32Add(), OP.localGet(55), OP.v128Store(4, 0),
          OP.drop(),

          // Branchless SIMD128 f32x4 -> f16x4 packing for 4 rgba16float texels (32 bytes = 2 v128 stores)
          OP.localGet(47), OP.call(F_F32X4_TO_F16X4),
          OP.localGet(48), OP.call(F_F32X4_TO_F16X4), OP.i32Const(16), OP.i32x4Shl(), OP.v128Or(),
          OP.localSet(56), // vHD = [h0|dx0, h1|dx1, h2|dx2, h3|dx3]

          OP.localGet(49), OP.call(F_F32X4_TO_F16X4),
          OP.localGet(55), OP.call(F_F32X4_TO_F16X4), OP.i32Const(16), OP.i32x4Shl(), OP.v128Or(),
          OP.localSet(57), // vZF = [dz0|fm0, dz1|fm1, dz2|fm2, dz3|fm3]

          OP.localGet(9), OP.localGet(7), OP.i32Const(1), OP.i32Shl(), OP.i32Add(), OP.localTee(16),
          OP.localGet(56), OP.localGet(57), f32x4Shuffle(0, 4, 1, 5), OP.v128Store(4, 0),
          OP.localGet(16),
          OP.localGet(56), OP.localGet(57), f32x4Shuffle(2, 6, 3, 7), OP.v128Store(4, 16),

          OP.localGet(5), OP.i32Const(16), OP.i32Add(), OP.localTee(5),
          OP.i32Const(ROW_BYTES), OP.i32LtS(), OP.br_if(0),
        OP.end(),
        OP.localGet(4), OP.i32Const(1), OP.i32Add(), OP.localTee(4),
        OP.i32Const(N), OP.i32LtS(), OP.br_if(0),
      OP.end(),

      OP.localGet(3), OP.i32Const(1), OP.i32Add(), OP.localTee(3),
      OP.i32Const(3), OP.i32LtS(), OP.br_if(0),
    OP.end(),
  ]));
}

// 13: get_cascade_ptr(cascadeIdx: i32) -> i32
{
  funcs.push(encodeFunc([], [
    OP.i32Const(MEM_OUT_BASE),
    OP.localGet(0), OP.i32Const(0), OP.i32LtS(),
    OP.if_(I32), OP.i32Const(0), OP.else_(),
      OP.localGet(0), OP.i32Const(2), OP.i32GtS(),
      OP.if_(I32), OP.i32Const(2), OP.else_(), OP.localGet(0), OP.end(),
    OP.end(),
    OP.i32Const(OUT_BYTES), OP.i32Mul(), OP.i32Add(),
  ]));
}

// 14: get_cascade_size() -> i32
{
  funcs.push(encodeFunc([], [OP.i32Const(N)]));
}

// 15: sample_surface(x: f32, z: f32, outPtr: i32)
// Writes [height, normalX, normalZ, foam] as 4 f32 values at outPtr
{
  // params: 0=x, 1=z, 2=outPtr
  // i32 locals: 3=c, 4=hBase, 5=fBase
  // f32 locals: 6=totalH, 7=dhdx, 8=dhdz, 9=totalFoam, 10=L, 11=u, 12=v, 13=eps, 14=wgt, 15=invLen
  funcs.push(encodeFunc([[3, I32], [10, F32]], [
    OP.f32Const(0.0), OP.localSet(6),
    OP.f32Const(0.0), OP.localSet(7),
    OP.f32Const(0.0), OP.localSet(8),
    OP.f32Const(0.0), OP.localSet(9),

    OP.i32Const(0), OP.localSet(3),
    OP.loop(),
      OP.i32Const(MEM_TILE_LEN), OP.localGet(3), OP.i32Const(2), OP.i32Shl(), OP.i32Add(), OP.f32Load(), OP.localTee(10),
      OP.localGet(0), OP.localGet(10), OP.f32Div(), OP.localSet(11),
      OP.localGet(1), OP.localGet(10), OP.f32Div(), OP.localSet(12),
      // inv2Cell = 1 / (2*L/128) = 64 / L
      OP.drop(),
      OP.f32Const(64.0), OP.localGet(10), OP.f32Div(), OP.localSet(13),

      OP.i32Const(MEM_SURF_H), OP.localGet(3), OP.i32Const(PLANE_BYTES), OP.i32Mul(), OP.i32Add(), OP.localSet(4),
      OP.i32Const(MEM_FOAM_BASE), OP.localGet(3), OP.i32Const(PLANE_BYTES), OP.i32Mul(), OP.i32Add(), OP.localSet(5),

      // weight = 1.0 (c0), 0.75 (c1), 0.35 (c2) for smooth hull normal
      OP.localGet(3), OP.i32Eqz(),
      OP.if_(F32), OP.f32Const(1.0), OP.else_(),
        OP.localGet(3), OP.i32Const(1), OP.i32Eq(),
        OP.if_(F32), OP.f32Const(0.75), OP.else_(), OP.f32Const(0.35), OP.end(),
      OP.end(),
      OP.localSet(14),

      OP.localGet(6),
      OP.localGet(4), OP.localGet(11), OP.localGet(12), OP.call(F_SAMPLE_PLANE),
      OP.f32Add(), OP.localSet(6),

      OP.localGet(9),
      OP.localGet(5), OP.localGet(11), OP.localGet(12), OP.call(F_SAMPLE_PLANE),
      OP.f32Max(), OP.localSet(9),

      // dhdx += wgt * (h(u+du,v) - h(u-du,v)) * inv2Cell
      OP.localGet(7),
      OP.localGet(4), OP.localGet(11), OP.f32Const(1.0 / 128.0), OP.f32Add(), OP.localGet(12), OP.call(F_SAMPLE_PLANE),
      OP.localGet(4), OP.localGet(11), OP.f32Const(1.0 / 128.0), OP.f32Sub(), OP.localGet(12), OP.call(F_SAMPLE_PLANE),
      OP.f32Sub(), OP.localGet(13), OP.f32Mul(), OP.localGet(14), OP.f32Mul(),
      OP.f32Add(), OP.localSet(7),

      // dhdz += wgt * (h(u,v+dv) - h(u,v-dv)) * inv2Cell
      OP.localGet(8),
      OP.localGet(4), OP.localGet(11), OP.localGet(12), OP.f32Const(1.0 / 128.0), OP.f32Add(), OP.call(F_SAMPLE_PLANE),
      OP.localGet(4), OP.localGet(11), OP.localGet(12), OP.f32Const(1.0 / 128.0), OP.f32Sub(), OP.call(F_SAMPLE_PLANE),
      OP.f32Sub(), OP.localGet(13), OP.f32Mul(), OP.localGet(14), OP.f32Mul(),
      OP.f32Add(), OP.localSet(8),

      OP.localGet(3), OP.i32Const(1), OP.i32Add(), OP.localTee(3),
      OP.i32Const(3), OP.i32LtS(), OP.br_if(0),
    OP.end(),

    // invLen = 1 / sqrt(dhdx^2 + 1 + dhdz^2)
    OP.f32Const(1.0),
    OP.localGet(7), OP.localGet(7), OP.f32Mul(),
    OP.f32Const(1.0), OP.f32Add(),
    OP.localGet(8), OP.localGet(8), OP.f32Mul(),
    OP.f32Add(), OP.f32Sqrt(), OP.f32Div(), OP.localSet(15),

    OP.localGet(2), OP.localGet(6), OP.f32Store(2, 0),
    OP.localGet(2), OP.localGet(7), OP.f32Neg(), OP.localGet(15), OP.f32Mul(), OP.f32Store(2, 4),
    OP.localGet(2), OP.localGet(8), OP.f32Neg(), OP.localGet(15), OP.f32Mul(), OP.f32Store(2, 8),
    OP.localGet(2), OP.localGet(9), OP.f32Const(0.0), OP.f32Max(), OP.f32Const(1.0), OP.f32Min(), OP.f32Store(2, 12),
  ]));
}

// ---- Assemble Sections ----
const typeSec = [
  ...uleb(types.length),
  ...types.flatMap(([params, results]) => [
    0x60,
    ...uleb(params.length), ...params,
    ...uleb(results.length), ...results,
  ]),
];

const funcSec = [
  ...uleb(funcTypeIndices.length),
  ...funcTypeIndices.flatMap(uleb),
];

const memSec = [
  ...uleb(1), // 1 memory
  0x00,       // min only
  ...uleb(48), // 48 pages = 3 MB
];

const exportsList = [
  ['memory', 0x02, 0],
  ['init_spectrum', 0x00, F_INIT_SPEC],
  ['step', 0x00, F_STEP],
  ['get_cascade_ptr', 0x00, F_GET_PTR],
  ['get_cascade_size', 0x00, F_GET_SIZE],
  ['sample_surface', 0x00, F_SAMPLE_SURF],
];
const exportSec = [
  ...uleb(exportsList.length),
  ...exportsList.flatMap(([name, kind, idx]) => [
    ...strBytes(name),
    kind,
    ...uleb(idx),
  ]),
];

const codeSec = [
  ...uleb(funcs.length),
  ...funcs.flat(),
];

const wasmBytes = Uint8Array.from([
  0x00, 0x61, 0x73, 0x6d, // \0asm
  0x01, 0x00, 0x00, 0x00, // version 1
  ...section(1, typeSec),
  ...section(3, funcSec),
  ...section(5, memSec),
  ...section(7, exportSec),
  ...section(10, codeSec),
]);

fs.mkdirSync(path.dirname(OUT_PATH), { recursive: true });
fs.writeFileSync(OUT_PATH, wasmBytes);

console.log(`Emitted ${OUT_PATH}: ${wasmBytes.length} bytes (valid=${WebAssembly.validate(wasmBytes)})`);
