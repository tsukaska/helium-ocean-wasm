// Helium Ocean WebGPU Shader (Photorealistic Feature-Film Edition)
// 256x200 polar radial mesh, Jacobian geometric normals, analytic capillary wavelets,
// Toksvig/Ross slope-variance roughness, spherical Rayleigh+Mie sky, Beer-Powder clouds,
// 3-layer domain-warped foam, Cook-Torrance GGX, crest SSS, AgX tone mapping.

struct Uniforms {
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  camPos: vec4<f32>,      // xyz = camera world pos, w = time
  sunDir: vec4<f32>,      // xyz = normalized toward sun, w = sunElevationRad
  windParams: vec4<f32>,  // x = windDirCos, y = windDirSin, z = windSpeed, w = choppiness
  waterColor: vec4<f32>,  // rgb = deep body tint, w = bioBoost
  sssColor: vec4<f32>,    // rgb = subsurface jade/emerald tint, w = stormFactor
  tileLens: vec4<f32>,    // x = 240.0, y = 47.0, z = 11.3, w = foamBoost
  screen: vec4<f32>,      // x = width, y = height, z = exposure, w = cloudCover
  extra: vec4<f32>,       // x = mistFactor, y = sssScale, z = cloudContrast, w = unused
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var sampRepeat: sampler;
@group(0) @binding(2) var texC0: texture_2d<f32>;
@group(0) @binding(3) var texC1: texture_2d<f32>;
@group(0) @binding(4) var texC2: texture_2d<f32>;

const PI: f32 = 3.14159265359;
const TEXEL: f32 = 1.0 / 128.0;

// ---- Hash & Procedural Noise Helpers ----
fn hash21(p: vec2<f32>) -> f32 {
  var q = fract(p * vec2<f32>(123.34, 456.21));
  q += dot(q, q + 45.32);
  return fract(q.x * q.y);
}

fn valueNoise(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let w = f * f * (3.0 - 2.0 * f);
  let a = hash21(i);
  let b = hash21(i + vec2<f32>(1.0, 0.0));
  let c = hash21(i + vec2<f32>(0.0, 1.0));
  let d = hash21(i + vec2<f32>(1.0, 1.0));
  return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}

fn fbm3(p_in: vec2<f32>) -> f32 {
  var p = p_in;
  var acc = 0.0;
  var amp = 0.5;
  let m = mat2x2<f32>(0.80, 0.60, -0.60, 0.80);
  for (var i = 0; i < 3; i++) {
    acc += amp * valueNoise(p);
    p = m * p * 2.07 + vec2<f32>(13.7, 29.3);
    amp *= 0.5;
  }
  return acc;
}

fn fbm5(p_in: vec2<f32>) -> f32 {
  var p = p_in;
  var acc = 0.0;
  var amp = 0.5;
  let m = mat2x2<f32>(0.80, 0.60, -0.60, 0.80);
  for (var i = 0; i < 5; i++) {
    acc += amp * valueNoise(p);
    p = m * p * 2.03 + vec2<f32>(17.1, 31.7);
    amp *= 0.5;
  }
  return acc;
}

// ---- Analytic Directional Capillary Wavelets (8 rotated wind-fanned gravity-capillary trains) ----
fn capillarySlope(xz: vec2<f32>, t: f32, windDir: vec2<f32>, windNorm: f32) -> vec2<f32> {
  let wPerp = vec2<f32>(-windDir.y, windDir.x);
  // Gentle cross-wind phase warp eliminates any periodic grid pattern
  let warp = sin(dot(xz, wPerp) * 0.31 + t * 0.27) * 0.55
           + cos(dot(xz, windDir) * 0.19 - t * 0.21) * 0.35;

  let angles = array<f32, 8>(-0.82, -0.52, -0.28, -0.08, 0.14, 0.36, 0.62, 0.94);
  let freqs  = array<f32, 8>( 1.85,  2.71,  3.89,  5.47, 7.63, 10.9, 15.2, 21.7);
  let amps   = array<f32, 8>( 0.0148, 0.0110, 0.0081, 0.0059, 0.0042, 0.0028, 0.0019, 0.0012);
  let phases = array<f32, 8>( 0.4, 1.9, 3.1, 4.7, 0.8, 2.5, 5.2, 1.3);

  let gain = 0.42 + 0.95 * windNorm;
  var slope = vec2<f32>(0.0);

  for (var i = 0; i < 8; i++) {
    let ang = angles[i];
    let ca = cos(ang);
    let sa = sin(ang);
    let d = windDir * ca + wPerp * sa;
    let k = freqs[i];
    // Real deep-water gravity + surface tension capillary dispersion omega = sqrt(g*k + sigma*k^3)
    let omega = sqrt(9.81 * k + 0.000074 * k * k * k);
    let arg = dot(d, xz) * k - omega * t + phases[i] + warp * (0.35 + 0.04 * k);
    let c = cos(arg);
    let s = sin(arg);
    // Subtle trochoidal steepening makes capillary ripples catch razor-sharp sunlight sparkles
    let steep = 1.0 - 0.32 * s;
    slope += d * (amps[i] * gain * k * c * steep);
  }
  return slope;
}

// ---- Physically-Based Spherical-Shell Rayleigh + Mie Atmosphere & Two-Layer Beer-Powder Clouds ----
fn sunLightColor(sunY: f32, storm: f32, mist: f32) -> vec3<f32> {
  // Optical air mass (Kasten-Young approximation) for natural color temperature shift
  let elevDeg = max(sunY * 90.0, -2.0);
  let airMass = 1.0 / (max(sunY, 0.015) + 0.15 * pow(max(elevDeg + 3.885, 0.2), -1.253));
  let betaR = vec3<f32>(0.052, 0.118, 0.265);
  let betaM = vec3<f32>(0.036, 0.042, 0.050) * (1.0 + mist * 1.4);
  let trans = exp(-(betaR + betaM) * min(airMass, 14.0));
  let dayCol = trans * 4.2;
  let overcast = mix(dayCol, vec3<f32>(1.15, 1.22, 1.30), clamp(storm * 0.65 + mist * 0.42, 0.0, 0.85));
  return max(overcast, vec3<f32>(0.0));
}

fn hgPhase(cosTheta: f32, g: f32) -> f32 {
  let g2 = g * g;
  return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * cosTheta, 0.001), 1.5));
}

fn sampleAtmosphereBase(dir: vec3<f32>) -> vec3<f32> {
  let sunD = normalize(u.sunDir.xyz);
  let sunY = sunD.y;
  let storm = u.sssColor.w;
  let mist = u.extra.x;

  let dayFactor = smoothstep(-0.08, 0.22, sunY);
  let nightFactor = 1.0 - smoothstep(-0.15, 0.05, sunY);
  let up = max(dir.y, 0.0);

  // Spherical-shell path optical depth approximation
  let optDepth = exp(-up * 3.4) / (up + 0.145);
  let horizonBand = clamp(1.0 - exp(-optDepth * 0.42), 0.0, 1.0);

  let elevDeg = max(sunY * 90.0, -2.0);
  let sunAir = 1.0 / (max(sunY, 0.02) + 0.15 * pow(max(elevDeg + 3.885, 0.2), -1.253));
  let sunTrans = exp(-vec3<f32>(0.052, 0.118, 0.265) * min(sunAir, 12.0));

  // Rayleigh scattering phase & natural zenith-to-horizon radiance
  let cosTheta = dot(dir, sunD);
  let rayleighPhase = 0.75 * (1.0 + cosTheta * cosTheta);
  let zenithRad = vec3<f32>(0.065, 0.20, 0.56) * (0.28 + 0.72 * dayFactor) * (0.55 + 0.45 * rayleighPhase);
  let horizScatter = mix(vec3<f32>(0.92, 0.58, 0.34), vec3<f32>(0.62, 0.76, 0.90), smoothstep(0.02, 0.32, sunY));
  let horizRad = horizScatter * (0.48 + 0.52 * sunTrans) * (0.22 + 0.95 * dayFactor);

  var sky = mix(zenithRad, horizRad, horizonBand);

  // Golden-hour twilight belt glow around the horizon near sun azimuth
  let tw = (sunY - 0.06) / 0.13;
  let twilight = exp(-(tw * tw));
  let antiHorizon = exp(-up * 5.2);
  let azGlow = pow(max(cosTheta, 0.0), 3.0);
  sky += vec3<f32>(1.15, 0.48, 0.18) * twilight * antiHorizon * (0.20 + 0.62 * azGlow);

  // Night base (deep natural indigo + faint horizon airglow)
  let nightZenith = vec3<f32>(0.005, 0.011, 0.028);
  let nightHorizon = vec3<f32>(0.020, 0.036, 0.068);
  let nightSky = mix(nightZenith, nightHorizon, horizonBand);
  sky = mix(sky, nightSky, nightFactor);

  // Maritime mist / storm overcast sky modulation
  let mistZenith = mix(vec3<f32>(0.24, 0.31, 0.39), vec3<f32>(0.016, 0.026, 0.045), nightFactor);
  let mistHorizon = mix(vec3<f32>(0.58, 0.65, 0.71), vec3<f32>(0.032, 0.048, 0.078), nightFactor);
  let mistSky = mix(mistZenith, mistHorizon, pow(1.0 - up, 2.1));
  sky = mix(sky, mistSky, clamp(mist * 0.78, 0.0, 0.88));

  let stormZenith = mix(vec3<f32>(0.08, 0.105, 0.135), vec3<f32>(0.008, 0.012, 0.022), nightFactor);
  let stormHorizon = mix(vec3<f32>(0.23, 0.275, 0.315), vec3<f32>(0.018, 0.026, 0.040), nightFactor);
  let stormSky = mix(stormZenith, stormHorizon, pow(1.0 - up, 2.0));
  sky = mix(sky, stormSky, clamp(storm * 0.78, 0.0, 0.86));

  // Mie forward scattering aureole around sun (tightened so sky stays deep and unbleached)
  let sunCol = sunLightColor(sunY, storm, mist);
  let mieBroad = hgPhase(cosTheta, 0.76) * (0.28 + twilight * 0.34 + mist * 0.25);
  let mieTight = hgPhase(cosTheta, 0.96) * 0.14;
  let mieMask = (1.0 - nightFactor * 0.95) * (1.0 - storm * 0.62) * smoothstep(-0.08, 0.02, sunY);
  sky += sunCol * (mieBroad + mieTight) * mieMask * 0.22;

  return max(sky, vec3<f32>(0.0));
}

fn sampleSkyRough(dir_in: vec3<f32>) -> vec3<f32> {
  // Fast roughness-convolved sky average (blends zenith + horizon + sun direction glow)
  let dir = normalize(vec3<f32>(dir_in.x, max(dir_in.y, 0.02), dir_in.z));
  let horizonDir = normalize(vec3<f32>(dir.x, 0.08, dir.z));
  let zenithDir = vec3<f32>(0.0, 0.92, 0.39);
  return mix(sampleAtmosphereBase(horizonDir), sampleAtmosphereBase(zenithDir), clamp(dir.y * 0.85, 0.0, 1.0));
}

fn sampleSky(dir_in: vec3<f32>, includeDisc: bool) -> vec3<f32> {
  let dir = normalize(dir_in);
  let sunD = normalize(u.sunDir.xyz);
  let sunY = sunD.y;
  let storm = u.sssColor.w;
  let mist = u.extra.x;
  let cloudCover = u.screen.w;
  let windDir = normalize(u.windParams.xy);
  let t = u.camPos.w;
  let up = max(dir.y, 0.0);

  let dayFactor = smoothstep(-0.08, 0.22, sunY);
  let nightFactor = 1.0 - smoothstep(-0.15, 0.05, sunY);
  let sunCol = sunLightColor(sunY, storm, mist);

  var col = sampleAtmosphereBase(dir);

  // Sun disc (true ~0.53 deg angular diameter with subtle anti-aliased edge)
  if (includeDisc && sunY > -0.05) {
    let sunDisc = smoothstep(0.999968, 0.999990, dot(dir, sunD)) * smoothstep(-0.04, 0.03, sunY);
    col += sunCol * sunDisc * 34.0 * (1.0 - storm * 0.78) * (1.0 - mist * 0.50);
  }

  // Moon & twinkling stars at night
  let moonDir = normalize(vec3<f32>(-sunD.x * 0.65, max(0.32, -sunD.y + 0.12), -sunD.z * 0.65));
  if (nightFactor > 0.01) {
    let moonCos = max(dot(dir, moonDir), 0.0);
    let moonHalo = hgPhase(moonCos, 0.78) * 0.10 + pow(moonCos, 160.0) * 0.22;
    col += vec3<f32>(0.55, 0.70, 0.95) * moonHalo * nightFactor * (1.0 - storm * 0.55);
    if (includeDisc) {
      let moonDisc = smoothstep(0.99925, 0.99958, moonCos);
      col += vec3<f32>(0.92, 0.95, 1.0) * moonDisc * 2.6 * nightFactor * (1.0 - storm * 0.72);
      if (up > 0.035) {
        let sp = dir.xz / (dir.y + 0.18) * 160.0;
        let cell = floor(sp);
        let h = hash21(cell);
        if (h > 0.995) {
          let f = fract(sp) - 0.5;
          let twinkle = 0.62 + 0.38 * sin(t * (2.0 + h * 11.0) + h * 90.0);
          let star = (1.0 - smoothstep(0.02, 0.20, length(f))) * twinkle * smoothstep(0.035, 0.28, up) * nightFactor * (1.0 - storm * 0.85);
          col += vec3<f32>(0.85, 0.92, 1.0) * star * 1.45;
        }
      }
    }
  }

  // Two-layer clouds with Beer-Powder directional sun scattering in sky pass;
  // fast single-tap fbm3 clouds in water reflections/haze (>2x faster GPU frame rate).
  if (up > 0.012) {
    let lightD = select(sunD, moonDir, nightFactor > 0.5);
    let lightCol = select(sunCol, vec3<f32>(0.42, 0.54, 0.78), nightFactor > 0.5);
    let cosL = dot(dir, lightD);
    let horizonFade = smoothstep(0.012, 0.17, up);

    if (includeDisc) {
      // Layer 1: High wispy wind-sheared cirrus
      let cirrusUV = dir.xz / (up + 0.22) * vec2<f32>(1.6, 1.6) - windDir * (t * 0.006);
      let wPerp = vec2<f32>(-windDir.y, windDir.x);
      let cirrusStretched = vec2<f32>(dot(cirrusUV, windDir) * 0.55, dot(cirrusUV, wPerp) * 1.9);
      let cWarp = fbm3(cirrusStretched * 0.9 + vec2<f32>(2.4, -5.1));
      let cirrusRaw = fbm3(cirrusStretched * 1.4 + cWarp * 0.55);
      let cirrusAlpha = smoothstep(0.56, 0.86, cirrusRaw) * horizonFade * (0.35 + 0.35 * (1.0 - storm));
      let cirrusTint = mix(vec3<f32>(0.08, 0.11, 0.18), lightCol * 0.42 + vec3<f32>(0.38, 0.44, 0.52), dayFactor);
      col = mix(col, cirrusTint, cirrusAlpha * 0.55);

      // Layer 2: Mid-altitude billowing stratocumulus with Beer-Powder scattering
      let cloudUV = dir.xz / (up + 0.125) * 1.05 - windDir * (t * 0.013);
      let baseN = fbm5(cloudUV);
      let thresh = mix(0.56, 0.28, cloudCover);
      let density = smoothstep(thresh, thresh + 0.28, baseN);
      let cloudAlpha = clamp(density * 1.32, 0.0, 1.0) * horizonFade;

      if (cloudAlpha > 0.004) {
        let stepDir = lightD.xz / (max(lightD.y, 0.16) + 0.28) * 0.16;
        let d1 = smoothstep(thresh, thresh + 0.28, fbm5(cloudUV + stepDir));
        let d2 = smoothstep(thresh, thresh + 0.28, fbm5(cloudUV + stepDir * 2.4));
        let tau = (d1 * 1.65 + d2 * 1.10 + density * 0.65) * mix(2.2, 3.8, u.extra.z);
        // Beer-Powder scattering: rich shadowed undersides + bright warm forward-scattered rims
        let beer = exp(-tau);
        let powder = 1.0 - exp(-tau * 2.2);
        let scatter = mix(beer, beer * powder * 2.2, 0.70);
        let forward = 0.28 + 1.15 * hgPhase(cosL, 0.72);

        let ambSky = mix(vec3<f32>(0.012, 0.018, 0.036), vec3<f32>(0.14, 0.19, 0.28), dayFactor);
        let ambStorm = mix(ambSky, vec3<f32>(0.075, 0.095, 0.118), storm * 0.75);
        let cloudRad = ambStorm * mix(0.42, 1.05, 1.0 - density * 0.55)
                     + lightCol * scatter * forward * 0.44 * (1.0 - storm * 0.52);
        let horizonHaze = sampleAtmosphereBase(normalize(vec3<f32>(dir.x, 0.02, dir.z)));
        let cloudFinal = mix(horizonHaze, cloudRad, smoothstep(0.012, 0.24, up));
        col = mix(col, cloudFinal, cloudAlpha * 0.94);
      }
    } else {
      // Fast single-tap cloud reflection for curved/rippled water
      let cloudUV = dir.xz / (up + 0.125) * 1.05 - windDir * (t * 0.013);
      let baseN = fbm3(cloudUV);
      let thresh = mix(0.56, 0.28, cloudCover) - 0.045;
      let density = smoothstep(thresh, thresh + 0.28, baseN);
      let cloudAlpha = clamp(density * 1.25, 0.0, 1.0) * horizonFade;
      if (cloudAlpha > 0.004) {
        let ambSky = mix(vec3<f32>(0.012, 0.018, 0.036), vec3<f32>(0.14, 0.19, 0.28), dayFactor);
        let ambStorm = mix(ambSky, vec3<f32>(0.075, 0.095, 0.118), storm * 0.75);
        let forward = 0.25 + 0.75 * hgPhase(cosL, 0.70);
        let cloudRad = ambStorm * mix(0.48, 1.02, 1.0 - density * 0.50)
                     + lightCol * (1.0 - density * 0.55) * forward * 0.26 * (1.0 - storm * 0.52);
        let horizonHaze = sampleAtmosphereBase(normalize(vec3<f32>(dir.x, 0.02, dir.z)));
        let cloudFinal = mix(horizonHaze, cloudRad, smoothstep(0.012, 0.24, up));
        col = mix(col, cloudFinal, cloudAlpha * 0.85);
      }
    }
  }

  return max(col, vec3<f32>(0.0));
}

// ---- AgX-Inspired Filmic Tone Mapping (natural photographic highlight desaturation) ----
fn agxDefaultContrastApprox(x: vec3<f32>) -> vec3<f32> {
  let x2 = x * x;
  let x4 = x2 * x2;
  return 15.5 * x4 * x2
       - 40.14 * x4 * x
       + 31.96 * x4
       - 6.868 * x2 * x
       + 0.4298 * x2
       + 0.1191 * x
       - 0.00232;
}

fn agxToneMap(col_in: vec3<f32>) -> vec3<f32> {
  let inset = mat3x3<f32>(
    vec3<f32>(0.84247906, 0.04232824, 0.04237565),
    vec3<f32>(0.07843360, 0.87846864, 0.07843360),
    vec3<f32>(0.07922375, 0.07916613, 0.87914297)
  );
  let outset = mat3x3<f32>(
    vec3<f32>( 1.19687900, -0.05289685, -0.05297163),
    vec3<f32>(-0.09802088,  1.15190313, -0.09804345),
    vec3<f32>(-0.09902974, -0.09896118,  1.15107368)
  );

  var col = max(inset * col_in, vec3<f32>(1e-6));
  // Log2 encoding [-12.47393, +4.026069] -> [0, 1]
  col = clamp((log2(col) + 12.47393) / 16.5, vec3<f32>(0.0), vec3<f32>(1.0));
  col = agxDefaultContrastApprox(col);
  // Subtle punchy look (gentle power contrast + slight saturation restoration)
  col = max(col, vec3<f32>(0.0));
  let luma = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
  col = pow(col, vec3<f32>(1.08));
  col = max(vec3<f32>(luma) + (col - vec3<f32>(luma)) * 1.12, vec3<f32>(0.0));
  return clamp(outset * col, vec3<f32>(0.0), vec3<f32>(1.0));
}

// ---- Sky Pass ----
struct SkyOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyOut {
  var p = vec2<f32>(-1.0, -1.0);
  if (vid == 1u) { p = vec2<f32>(3.0, -1.0); }
  if (vid == 2u) { p = vec2<f32>(-1.0, 3.0); }
  var out: SkyOut;
  out.pos = vec4<f32>(p, 0.9999, 1.0);
  out.ndc = p;
  return out;
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
  let pNear = u.invViewProj * vec4<f32>(in.ndc, 0.0, 1.0);
  let pFar = u.invViewProj * vec4<f32>(in.ndc, 1.0, 1.0);
  let dir = normalize(pFar.xyz / pFar.w - pNear.xyz / pNear.w);
  // Pre-tonemap organic lens vignette; AgX outputs display sRGB directly (no second gamma!)
  let vig = 1.0 - 0.16 * dot(in.ndc, in.ndc);
  var col = agxToneMap(sampleSky(dir, true) * u.screen.z * vig);
  let dither = (hash21(in.pos.xy) - 0.5) / 255.0;
  col = clamp(col + dither, vec3<f32>(0.0), vec3<f32>(1.0));
  return vec4<f32>(col, 1.0);
}

// ---- Ocean Pass (256x200 Polar Radial Mesh, 0.35 m to 14,000 m) ----
struct OceanIn {
  @location(0) polar: vec2<f32>,
};

struct OceanOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) origXZ: vec2<f32>,
  @location(2) dist: f32,
  @location(3) ndc: vec2<f32>,
};

@vertex
fn vs_ocean(in: OceanIn) -> OceanOut {
  let theta = in.polar.x;
  let rn = in.polar.y;
  // Exponential radial spacing: 0.0 center -> 0.35 m inner -> 14,000 m horizon
  let r = select(0.35 * pow(14000.0 / 0.35, (rn - 0.005) / 0.995), 0.0, rn <= 0.0001);

  let wx = u.camPos.x + cos(theta) * r;
  let wz = u.camPos.z + sin(theta) * r;
  let origXZ = vec2<f32>(wx, wz);

  // Only 1 vertex fetch per cascade (rgba16float repeating texture)
  let s0 = textureSampleLevel(texC0, sampRepeat, origXZ / u.tileLens.x, 0.0);
  let s1 = textureSampleLevel(texC1, sampRepeat, origXZ / u.tileLens.y, 0.0);
  let s2 = textureSampleLevel(texC2, sampRepeat, origXZ / u.tileLens.z, 0.0);

  // Distance-attenuated high-frequency displacement
  let a0 = 1.0 - smoothstep(2400.0, 11500.0, r);
  let a1 = 1.0 - smoothstep(420.0, 2200.0, r);
  let a2 = 1.0 - smoothstep(75.0, 420.0, r);

  let dispH = s0.r * a0 + s1.r * a1 + s2.r * a2;
  let dispX = s0.g * a0 + s1.g * a1 + s2.g * a2;
  let dispZ = s0.b * a0 + s1.b * a1 + s2.b * a2;

  let worldPos = vec3<f32>(wx + dispX, dispH, wz + dispZ);
  let clip = u.viewProj * vec4<f32>(worldPos, 1.0);

  var out: OceanOut;
  out.pos = clip;
  out.worldPos = worldPos;
  out.origXZ = origXZ;
  out.dist = length(worldPos - u.camPos.xyz);
  out.ndc = clip.xy / max(clip.w, 1e-4);
  return out;
}

// Compute displaced tangent derivatives (dDx, dH, dDz) for Jacobian geometric normal
struct TangDerivs {
  du: vec3<f32>,
  dv: vec3<f32>,
};

fn cascadeTangents(tex: texture_2d<f32>, uv: vec2<f32>, tileLen: f32) -> TangDerivs {
  let inv2Cell = 64.0 / tileLen;
  let sL = textureSampleLevel(tex, sampRepeat, uv - vec2<f32>(TEXEL, 0.0), 0.0).rgb;
  let sR = textureSampleLevel(tex, sampRepeat, uv + vec2<f32>(TEXEL, 0.0), 0.0).rgb;
  let sD = textureSampleLevel(tex, sampRepeat, uv - vec2<f32>(0.0, TEXEL), 0.0).rgb;
  let sU = textureSampleLevel(tex, sampRepeat, uv + vec2<f32>(0.0, TEXEL), 0.0).rgb;
  let dU = (sR - sL) * inv2Cell; // .r=dH, .g=dDx, .b=dDz
  let dV = (sU - sD) * inv2Cell;
  var out: TangDerivs;
  out.du = vec3<f32>(dU.g, dU.r, dU.b);
  out.dv = vec3<f32>(dV.g, dV.r, dV.b);
  return out;
}

// Energy-conserving Cook-Torrance GGX distribution & Smith masking-shadowing
fn ggxDistribution(NdotH: f32, alpha: f32) -> f32 {
  let a2 = alpha * alpha;
  let d = NdotH * NdotH * (a2 - 1.0) + 1.0;
  return a2 / (PI * d * d + 1e-5);
}

fn smithG1(NdotX: f32, alpha: f32) -> f32 {
  let a2 = alpha * alpha;
  let denom = NdotX + sqrt(a2 + (1.0 - a2) * NdotX * NdotX);
  return (2.0 * NdotX) / max(denom, 1e-4);
}

@fragment
fn fs_ocean(in: OceanOut) -> @location(0) vec4<f32> {
  let dist = in.dist;
  let t = u.camPos.w;
  let V = normalize(u.camPos.xyz - in.worldPos);
  let sunD = normalize(u.sunDir.xyz);
  let sunY = sunD.y;
  let storm = u.sssColor.w;
  let mist = u.extra.x;
  let windDir = normalize(u.windParams.xy);
  let windPerp = vec2<f32>(-windDir.y, windDir.x);
  let windNorm = clamp((u.windParams.z - 2.0) / 28.0, 0.0, 1.0);

  let dayFactor = smoothstep(-0.08, 0.22, sunY);
  let nightFactor = 1.0 - smoothstep(-0.15, 0.05, sunY);

  let uv0 = in.origXZ / u.tileLens.x;
  let uv1 = in.origXZ / u.tileLens.y;
  let uv2 = in.origXZ / u.tileLens.z;

  // Distance weights for cascades 0, 1, 2 and capillary wavelets
  let w0 = 1.0 - smoothstep(2000.0, 11500.0, dist);
  let w1 = 1.0 - smoothstep(320.0, 2100.0, dist);
  let w2 = 1.0 - smoothstep(55.0, 420.0, dist);
  let capFade = 1.0 - smoothstep(10.0, 190.0, dist);

  // 1) True choppy-wave geometric normals via Jacobian tangent cross product
  let t0 = cascadeTangents(texC0, uv0, u.tileLens.x);
  let t1 = cascadeTangents(texC1, uv1, u.tileLens.y);
  let t2 = cascadeTangents(texC2, uv2, u.tileLens.z);

  var du = t0.du * w0 + t1.du * w1 + t2.du * w2;
  var dv = t0.dv * w0 + t1.dv * w1 + t2.dv * w2;

  // Gently clamp extreme fold compression so wave crests stay sharp without inverted normals
  du.x = clamp(du.x, -0.88, 2.8);
  dv.z = clamp(dv.z, -0.88, 2.8);
  let crestPinch = clamp(-(du.x + dv.z) * 0.55, 0.0, 1.6);

  let Tu = vec3<f32>(1.0 + du.x, du.y, du.z);
  let Tv = vec3<f32>(dv.x, dv.y, 1.0 + dv.z);
  var N_macro = normalize(cross(Tv, Tu));
  N_macro = normalize(vec3<f32>(N_macro.x, max(N_macro.y, 0.14), N_macro.z));

  // 2) Analytic directional capillary wavelets blended onto macro normal
  var capG = vec2<f32>(0.0);
  if (capFade > 0.01) {
    capG = capillarySlope(in.origXZ, t, windDir, windNorm) * capFade;
  }
  var N = normalize(N_macro + vec3<f32>(-capG.x, 0.0, -capG.y));
  N = normalize(vec3<f32>(N.x, max(N.y, 0.10), N.z));
  let NdotV = clamp(dot(N, V), 0.001, 1.0);

  // Toksvig / Ross distance slope-variance-to-roughness filtering
  let alpha0 = mix(0.022, 0.095, windNorm);
  let varCap = (1.0 - capFade) * (0.0020 + 0.0110 * windNorm);
  let varC2  = (1.0 - w2)      * (0.0028 + 0.0155 * windNorm);
  let varC1  = (1.0 - w1)      * (0.0042 + 0.0220 * windNorm);
  let alphaEff = clamp(sqrt(alpha0 * alpha0 + varCap + varC2 + varC1), 0.022, 0.52);

  // 3) Three-layer domain-warped wind-streaked photorealistic ocean foam
  let f0 = textureSampleLevel(texC0, sampRepeat, uv0, 0.0).a;
  let f1 = textureSampleLevel(texC1, sampRepeat, uv1, 0.0).a;
  let f2 = textureSampleLevel(texC2, sampRepeat, uv2, 0.0).a;
  let rawFoam = clamp((f0 * 0.88 + f1 * 0.72 * (0.35 + 0.65 * w1) + f2 * 0.48 * (0.25 + 0.75 * w2)) * u.tileLens.w, 0.0, 1.35);

  // Early-out foam domain-warp + fbm octaves on non-foaming pixels
  var subVeil = 0.0;
  var whitecap = 0.0;
  var totalFoam = 0.0;
  var Nf = N;
  var capFbm = 0.5;
  var laceMicro = 0.0;
  if (rawFoam >= 0.01 || crestPinch >= 0.45) {
    let wFlow = vec2<f32>(dot(in.origXZ, windDir), dot(in.origXZ, windPerp));
    let warpVec = vec2<f32>(
      fbm3(wFlow * 0.075 - vec2<f32>(t * 0.04, 0.0)),
      fbm3(wFlow * 0.075 + vec2<f32>(5.3, -3.7) - vec2<f32>(t * 0.03, 0.0))
    ) - 0.5;

    // Layer A: subtle aerated seawater veil strictly inside breaking foam zones
    let subNoise = fbm3(wFlow * 0.36 + warpVec * 1.4 - vec2<f32>(t * 0.09, 0.0));
    subVeil = smoothstep(0.18, 0.55, rawFoam) * (0.45 + 0.55 * subNoise);

    // Layer B: thick aerated opaque whitecap foam on actively breaking/steep crests
    let crestFoam = clamp(rawFoam + max(crestPinch - 0.52, 0.0) * 0.45 * windNorm, 0.0, 1.35);
    capFbm = fbm5(wFlow * 0.62 + warpVec * 1.9 - vec2<f32>(t * 0.14, 0.0));
    let capDetail = valueNoise(wFlow * 3.1 + warpVec * 3.0);
    whitecap = smoothstep(0.14, 0.48, crestFoam * (0.55 + 0.78 * capFbm) + capDetail * 0.08);

    // Layer C: crisp porous wind-aligned trailing Langmuir lace filaments
    let laceUV = vec2<f32>(wFlow.x * 0.22 - t * 0.08, wFlow.y * 0.82) + warpVec * 0.95;
    let laceMain = fbm3(laceUV);
    laceMicro = valueNoise(laceUV * 3.4 + vec2<f32>(2.1, -6.3));
    let laceEroded = smoothstep(0.46, 0.70, laceMain * 0.78 + laceMicro * 0.26);
    let langmuir = smoothstep(0.06, 0.36, rawFoam) * laceEroded * 0.72;
    totalFoam = clamp(whitecap + langmuir * (1.0 - whitecap), 0.0, 1.0);

    // Subtle foam micro-normal perturbation on aerated caps
    Nf = normalize(N + vec3<f32>(warpVec.x * 0.22, 0.0, warpVec.y * 0.22) * whitecap);
  }
  let alphaFoam = mix(alphaEff, 0.55, totalFoam * 0.65);

  // 4) Dielectric water Fresnel (F0 = 0.0204)
  let F0 = 0.0204;
  let fresnel = clamp(F0 + (1.0 - F0) * pow(1.0 - NdotV, 5.0), 0.0, 1.0);

  // 5) Light source (sun by day, moon by night)
  let moonDir = normalize(vec3<f32>(-sunD.x * 0.65, max(0.32, -sunD.y + 0.12), -sunD.z * 0.65));
  let lightDir = select(sunD, moonDir, nightFactor > 0.55);
  let lightCol = select(
    sunLightColor(sunY, storm, mist),
    vec3<f32>(0.44, 0.58, 0.84) * 0.65,
    nightFactor > 0.55
  );
  let NdotL = max(dot(N, lightDir), 0.0);

  // Physically grounded Beer-Lambert deep ocean body + ambient sky irradiance
  let ambIrr = mix(0.055, 1.0, dayFactor) * (1.0 - storm * 0.34) * (0.85 + 0.15 * mist);
  let skyHem = sampleAtmosphereBase(vec3<f32>(0.0, 0.65, 0.76));
  var waterBody = u.waterColor.rgb * (0.45 * ambIrr + 0.55 * skyHem) * (0.72 + 0.38 * (1.0 - NdotV));

  // Restrained deep bottle-green SSS strictly inside tall sharp backlit crests
  let crestThin = smoothstep(0.55, 2.6, in.worldPos.y) * (0.35 + 0.65 * clamp(crestPinch, 0.0, 1.2));
  let sssPhase = pow(max(dot(V, normalize(-lightDir + N * 0.35)), 0.0), 4.5);
  let sssAmt = crestThin * (sssPhase * 1.45) * u.extra.y * (1.0 - storm * 0.58) * (0.12 + 0.88 * (1.0 - nightFactor));
  waterBody += u.sssColor.rgb * sssAmt * (lightCol * 0.40 + skyHem * 0.16);

  // Layer A aerated seawater scatter (low-chroma natural slate-teal, zero swimming-pool cyan)
  let subCol = mix(u.waterColor.rgb * 2.2, vec3<f32>(0.08, 0.12, 0.13), 0.55) * (0.35 * ambIrr + 0.65 * skyHem);
  waterBody = mix(waterBody, subCol, subVeil * 0.30);

  // 6) Roughness-convolved sky reflection with wave-trough self-occlusion / multi-bounce
  let R = reflect(-V, N);
  let above = smoothstep(-0.18, 0.09, R.y);
  let occDir = normalize(vec3<f32>(R.x, abs(R.y) * 0.35 + 0.014, R.z));
  let sharpRefl = sampleSky(occDir, false);
  let roughRefl = sampleSkyRough(occDir);
  let roughBlend = smoothstep(0.07, 0.40, alphaEff);
  var skyRefl = mix(sharpRefl, roughRefl, roughBlend);
  // Multi-bounce darkened trough reflection gives real photographic dark weight and contrast
  skyRefl = mix(skyRefl * 0.18 + u.waterColor.rgb * 0.35, skyRefl, above);

  // Energy-conserving dual-lobe Cook-Torrance GGX specular glitter
  let H = normalize(V + lightDir);
  let NdotH = max(dot(N, H), 0.0);
  let aTight = max(alphaEff * 0.68, 0.018);
  let aBroad = min(alphaFoam * 2.15 + 0.04, 0.68);
  let D = ggxDistribution(NdotH, aTight) * 0.65 + ggxDistribution(NdotH, aBroad) * 0.35;
  let G = smithG1(NdotV, aTight) * smithG1(NdotL, aTight);
  let troughVis = smoothstep(-0.08, 0.14, R.y) * smoothstep(-0.03, 0.16, lightDir.y);
  let specFade = (1.0 - totalFoam * 0.90) * troughVis;
  let specular = lightCol * ((D * G * fresnel) / (4.0 * NdotV * NdotL + 0.002)) * NdotL * specFade * 0.85;

  // Combine Fresnel reflection + water body + Cook-Torrance glitter
  var col = mix(waterBody, skyRefl, fresnel * (1.0 - totalFoam * 0.55)) + specular;

  // Layer B + C foam lighting (warm sunlit top vs cool sky shadow)
  let foamNdotL = max(dot(Nf, lightDir), 0.0);
  let foamSkyAmb = sampleAtmosphereBase(vec3<f32>(0.0, 0.72, 0.69)) * 0.72;
  let foamSun = lightCol * foamNdotL * 0.44;
  var foamAlbedo = mix(vec3<f32>(0.76, 0.82, 0.86), vec3<f32>(0.93, 0.95, 0.96), whitecap);
  foamAlbedo *= (foamSkyAmb + foamSun + vec3<f32>(0.04, 0.05, 0.06) * dayFactor);
  // Subtle crevice shadowing inside foam thickness
  foamAlbedo *= mix(0.84, 1.04, capFbm);
  col = mix(col, foamAlbedo, totalFoam * 0.90);

  // Subtle bioluminescent cyan glow on breaking crests at night / Midnight preset
  let bioNight = 1.0 - smoothstep(-0.18, -0.02, sunY);
  let bioStrength = max(bioNight * 0.58, u.waterColor.w);
  if (bioStrength > 0.01) {
    let bioPulse = 0.70 + 0.30 * sin(t * 2.2 + in.origXZ.x * 0.14 + in.origXZ.y * 0.11);
    let bioMask = smoothstep(0.06, 0.52, rawFoam) * (0.45 + 0.55 * laceMicro) * bioPulse;
    let bioEdge = smoothstep(0.02, 0.28, rawFoam) * 0.32;
    col += vec3<f32>(0.04, 0.92, 1.0) * (bioMask * 1.25 + bioEdge) * bioStrength;
  }

  // Maritime boundary-layer aerial perspective melting horizon seam seamlessly into sky
  let flatHorizonDir = normalize(vec3<f32>(in.worldPos.x - u.camPos.x, 0.010, in.worldPos.z - u.camPos.z));
  let horizonCol = sampleSky(flatHorizonDir, false);
  let fogDensity = mix(0.00014, 0.00046, clamp(storm * 0.65 + mist * 0.85, 0.0, 1.0));
  let fogAmt = 1.0 - exp(-pow(dist * fogDensity, 1.28));
  let farEdgeFade = smoothstep(9500.0, 13600.0, dist);
  col = mix(col, horizonCol, clamp(max(fogAmt, farEdgeFade), 0.0, 1.0));

  // Pre-tonemap organic lens vignette from fragment screen coords (immune to near-plane clip.w); AgX outputs sRGB
  let scrNdc = (in.pos.xy / max(u.screen.xy, vec2<f32>(1.0))) * 2.0 - 1.0;
  let vig = 1.0 - 0.16 * dot(scrNdc, scrNdc);
  col = agxToneMap(col * u.screen.z * vig);
  let dither = (hash21(in.pos.xy) - 0.5) / 255.0;
  col = clamp(col + dither, vec3<f32>(0.0), vec3<f32>(1.0));
  return vec4<f32>(col, 1.0);
}
