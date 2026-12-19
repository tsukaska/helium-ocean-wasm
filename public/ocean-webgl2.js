// WebGL2 (GLSL ES 3.00) automatic fallback renderer driven by the same 4,933 B ocean.wasm binary.
// Uses RGBA16F + HALF_FLOAT + LINEAR repeating textures (core WebGL2, zero required extensions).

const COMMON_GLSL = `
precision highp float;
precision highp sampler2D;

uniform mat4 u_viewProj;
uniform mat4 u_invViewProj;
uniform vec4 u_camPos;      // xyz = camera world pos, w = time
uniform vec4 u_sunDir;      // xyz = normalized toward sun, w = sunElevationRad
uniform vec4 u_windParams;  // x = windDirCos, y = windDirSin, z = windSpeed, w = choppiness
uniform vec4 u_waterColor;  // rgb = deep body tint, w = bioBoost
uniform vec4 u_sssColor;    // rgb = subsurface jade/emerald tint, w = stormFactor
uniform vec4 u_tileLens;    // x = 240.0, y = 47.0, z = 11.3, w = foamBoost
uniform vec4 u_screen;      // x = width, y = height, z = exposure, w = cloudCover
uniform vec4 u_extra;       // x = mistFactor, y = sssScale, z = cloudContrast, w = unused

uniform sampler2D texC0;
uniform sampler2D texC1;
uniform sampler2D texC2;

const float PI = 3.14159265359;
const float TEXEL = 1.0 / 128.0;

float hash21(vec2 p) {
  vec2 q = fract(p * vec2(123.34, 456.21));
  q += dot(q, q + 45.32);
  return fract(q.x * q.y);
}

float valueNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 w = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}

float fbm3(vec2 p_in) {
  vec2 p = p_in;
  float acc = 0.0;
  float amp = 0.5;
  mat2 m = mat2(0.80, 0.60, -0.60, 0.80);
  for (int i = 0; i < 3; i++) {
    acc += amp * valueNoise(p);
    p = m * p * 2.07 + vec2(13.7, 29.3);
    amp *= 0.5;
  }
  return acc;
}

float fbm5(vec2 p_in) {
  vec2 p = p_in;
  float acc = 0.0;
  float amp = 0.5;
  mat2 m = mat2(0.80, 0.60, -0.60, 0.80);
  for (int i = 0; i < 5; i++) {
    acc += amp * valueNoise(p);
    p = m * p * 2.03 + vec2(17.1, 31.7);
    amp *= 0.5;
  }
  return acc;
}

vec2 capillarySlope(vec2 xz, float t, vec2 windDir, float windNorm) {
  vec2 wPerp = vec2(-windDir.y, windDir.x);
  float warp = sin(dot(xz, wPerp) * 0.31 + t * 0.27) * 0.55
             + cos(dot(xz, windDir) * 0.19 - t * 0.21) * 0.35;

  float angles[8] = float[8](-0.82, -0.52, -0.28, -0.08, 0.14, 0.36, 0.62, 0.94);
  float freqs[8]  = float[8]( 1.85,  2.71,  3.89,  5.47, 7.63, 10.9, 15.2, 21.7);
  float amps[8]   = float[8]( 0.0148, 0.0110, 0.0081, 0.0059, 0.0042, 0.0028, 0.0019, 0.0012);
  float phases[8] = float[8]( 0.4, 1.9, 3.1, 4.7, 0.8, 2.5, 5.2, 1.3);

  float gain = 0.42 + 0.95 * windNorm;
  vec2 slope = vec2(0.0);

  for (int i = 0; i < 8; i++) {
    float ang = angles[i];
    vec2 d = windDir * cos(ang) + wPerp * sin(ang);
    float k = freqs[i];
    float omega = sqrt(9.81 * k + 0.000074 * k * k * k);
    float arg = dot(d, xz) * k - omega * t + phases[i] + warp * (0.35 + 0.04 * k);
    float c = cos(arg);
    float s = sin(arg);
    float steep = 1.0 - 0.32 * s;
    slope += d * (amps[i] * gain * k * c * steep);
  }
  return slope;
}

vec3 sunLightColor(float sunY, float storm, float mist) {
  float elevDeg = max(sunY * 90.0, -2.0);
  float airMass = 1.0 / (max(sunY, 0.015) + 0.15 * pow(max(elevDeg + 3.885, 0.2), -1.253));
  vec3 betaR = vec3(0.052, 0.118, 0.265);
  vec3 betaM = vec3(0.036, 0.042, 0.050) * (1.0 + mist * 1.4);
  vec3 trans = exp(-(betaR + betaM) * min(airMass, 14.0));
  vec3 dayCol = trans * 4.2;
  vec3 overcast = mix(dayCol, vec3(1.15, 1.22, 1.30), clamp(storm * 0.65 + mist * 0.42, 0.0, 0.85));
  return max(overcast, vec3(0.0));
}

float hgPhase(float cosTheta, float g) {
  float g2 = g * g;
  return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * cosTheta, 0.001), 1.5));
}

vec3 sampleAtmosphereBase(vec3 dir) {
  vec3 sunD = normalize(u_sunDir.xyz);
  float sunY = sunD.y;
  float storm = u_sssColor.w;
  float mist = u_extra.x;

  float dayFactor = smoothstep(-0.08, 0.22, sunY);
  float nightFactor = 1.0 - smoothstep(-0.15, 0.05, sunY);
  float up = max(dir.y, 0.0);

  float optDepth = exp(-up * 3.4) / (up + 0.145);
  float horizonBand = clamp(1.0 - exp(-optDepth * 0.42), 0.0, 1.0);

  float elevDeg = max(sunY * 90.0, -2.0);
  float sunAir = 1.0 / (max(sunY, 0.02) + 0.15 * pow(max(elevDeg + 3.885, 0.2), -1.253));
  vec3 sunTrans = exp(-vec3(0.052, 0.118, 0.265) * min(sunAir, 12.0));

  float cosTheta = dot(dir, sunD);
  float rayleighPhase = 0.75 * (1.0 + cosTheta * cosTheta);
  vec3 zenithRad = vec3(0.065, 0.20, 0.56) * (0.28 + 0.72 * dayFactor) * (0.55 + 0.45 * rayleighPhase);
  vec3 horizScatter = mix(vec3(0.92, 0.58, 0.34), vec3(0.62, 0.76, 0.90), smoothstep(0.02, 0.32, sunY));
  vec3 horizRad = horizScatter * (0.48 + 0.52 * sunTrans) * (0.22 + 0.95 * dayFactor);

  vec3 sky = mix(zenithRad, horizRad, horizonBand);

  float tw = (sunY - 0.06) / 0.13;
  float twilight = exp(-(tw * tw));
  float antiHorizon = exp(-up * 5.2);
  float azGlow = pow(max(cosTheta, 0.0), 3.0);
  sky += vec3(1.15, 0.48, 0.18) * twilight * antiHorizon * (0.20 + 0.62 * azGlow);

  vec3 nightZenith = vec3(0.005, 0.011, 0.028);
  vec3 nightHorizon = vec3(0.020, 0.036, 0.068);
  vec3 nightSky = mix(nightZenith, nightHorizon, horizonBand);
  sky = mix(sky, nightSky, nightFactor);

  vec3 mistZenith = mix(vec3(0.24, 0.31, 0.39), vec3(0.016, 0.026, 0.045), nightFactor);
  vec3 mistHorizon = mix(vec3(0.58, 0.65, 0.71), vec3(0.032, 0.048, 0.078), nightFactor);
  vec3 mistSky = mix(mistZenith, mistHorizon, pow(max(1.0 - up, 0.0), 2.1));
  sky = mix(sky, mistSky, clamp(mist * 0.78, 0.0, 0.88));

  vec3 stormZenith = mix(vec3(0.08, 0.105, 0.135), vec3(0.008, 0.012, 0.022), nightFactor);
  vec3 stormHorizon = mix(vec3(0.23, 0.275, 0.315), vec3(0.018, 0.026, 0.040), nightFactor);
  vec3 stormSky = mix(stormZenith, stormHorizon, pow(max(1.0 - up, 0.0), 2.0));
  sky = mix(sky, stormSky, clamp(storm * 0.78, 0.0, 0.86));

  vec3 sunCol = sunLightColor(sunY, storm, mist);
  float mieBroad = hgPhase(cosTheta, 0.76) * (0.28 + twilight * 0.34 + mist * 0.25);
  float mieTight = hgPhase(cosTheta, 0.96) * 0.14;
  float mieMask = (1.0 - nightFactor * 0.95) * (1.0 - storm * 0.62) * smoothstep(-0.08, 0.02, sunY);
  sky += sunCol * (mieBroad + mieTight) * mieMask * 0.22;

  return max(sky, vec3(0.0));
}

vec3 sampleSkyRough(vec3 dir_in) {
  vec3 dir = normalize(vec3(dir_in.x, max(dir_in.y, 0.02), dir_in.z));
  vec3 horizonDir = normalize(vec3(dir.x, 0.08, dir.z));
  vec3 zenithDir = vec3(0.0, 0.92, 0.39);
  return mix(sampleAtmosphereBase(horizonDir), sampleAtmosphereBase(zenithDir), clamp(dir.y * 0.85, 0.0, 1.0));
}

vec3 sampleSky(vec3 dir_in, bool includeDisc) {
  vec3 dir = normalize(dir_in);
  vec3 sunD = normalize(u_sunDir.xyz);
  float sunY = sunD.y;
  float storm = u_sssColor.w;
  float mist = u_extra.x;
  float cloudCover = u_screen.w;
  vec2 windDir = normalize(u_windParams.xy);
  float t = u_camPos.w;
  float up = max(dir.y, 0.0);

  float dayFactor = smoothstep(-0.08, 0.22, sunY);
  float nightFactor = 1.0 - smoothstep(-0.15, 0.05, sunY);
  vec3 sunCol = sunLightColor(sunY, storm, mist);

  vec3 col = sampleAtmosphereBase(dir);

  if (includeDisc && sunY > -0.05) {
    float sunDisc = smoothstep(0.999968, 0.999990, dot(dir, sunD)) * smoothstep(-0.04, 0.03, sunY);
    col += sunCol * sunDisc * 34.0 * (1.0 - storm * 0.78) * (1.0 - mist * 0.50);
  }

  vec3 moonDir = normalize(vec3(-sunD.x * 0.65, max(0.32, -sunD.y + 0.12), -sunD.z * 0.65));
  if (nightFactor > 0.01) {
    float moonCos = max(dot(dir, moonDir), 0.0);
    float moonHalo = hgPhase(moonCos, 0.78) * 0.10 + pow(moonCos, 160.0) * 0.22;
    col += vec3(0.55, 0.70, 0.95) * moonHalo * nightFactor * (1.0 - storm * 0.55);
    if (includeDisc) {
      float moonDisc = smoothstep(0.99925, 0.99958, moonCos);
      col += vec3(0.92, 0.95, 1.0) * moonDisc * 2.6 * nightFactor * (1.0 - storm * 0.72);
      if (up > 0.035) {
        vec2 sp = dir.xz / (dir.y + 0.18) * 160.0;
        vec2 cell = floor(sp);
        float h = hash21(cell);
        if (h > 0.995) {
          vec2 f = fract(sp) - 0.5;
          float twinkle = 0.62 + 0.38 * sin(t * (2.0 + h * 11.0) + h * 90.0);
          float star = (1.0 - smoothstep(0.02, 0.20, length(f))) * twinkle * smoothstep(0.035, 0.28, up) * nightFactor * (1.0 - storm * 0.85);
          col += vec3(0.85, 0.92, 1.0) * star * 1.45;
        }
      }
    }
  }

  if (up > 0.012) {
    vec3 lightD = nightFactor > 0.5 ? moonDir : sunD;
    vec3 lightCol = nightFactor > 0.5 ? vec3(0.42, 0.54, 0.78) : sunCol;
    float cosL = dot(dir, lightD);
    float horizonFade = smoothstep(0.012, 0.17, up);

    if (includeDisc) {
      vec2 cirrusUV = dir.xz / (up + 0.22) * vec2(1.6, 1.6) - windDir * (t * 0.006);
      vec2 wPerp = vec2(-windDir.y, windDir.x);
      vec2 cirrusStretched = vec2(dot(cirrusUV, windDir) * 0.55, dot(cirrusUV, wPerp) * 1.9);
      float cWarp = fbm3(cirrusStretched * 0.9 + vec2(2.4, -5.1));
      float cirrusRaw = fbm3(cirrusStretched * 1.4 + cWarp * 0.55);
      float cirrusAlpha = smoothstep(0.56, 0.86, cirrusRaw) * horizonFade * (0.35 + 0.35 * (1.0 - storm));
      vec3 cirrusTint = mix(vec3(0.08, 0.11, 0.18), lightCol * 0.42 + vec3(0.38, 0.44, 0.52), dayFactor);
      col = mix(col, cirrusTint, cirrusAlpha * 0.55);

      vec2 cloudUV = dir.xz / (up + 0.125) * 1.05 - windDir * (t * 0.013);
      float baseN = fbm5(cloudUV);
      float thresh = mix(0.56, 0.28, cloudCover);
      float density = smoothstep(thresh, thresh + 0.28, baseN);
      float cloudAlpha = clamp(density * 1.32, 0.0, 1.0) * horizonFade;

      if (cloudAlpha > 0.004) {
        vec2 stepDir = lightD.xz / (max(lightD.y, 0.16) + 0.28) * 0.16;
        float d1 = smoothstep(thresh, thresh + 0.28, fbm5(cloudUV + stepDir));
        float d2 = smoothstep(thresh, thresh + 0.28, fbm5(cloudUV + stepDir * 2.4));
        float tau = (d1 * 1.65 + d2 * 1.10 + density * 0.65) * mix(2.2, 3.8, u_extra.z);
        float beer = exp(-tau);
        float powder = 1.0 - exp(-tau * 2.2);
        float scatter = mix(beer, beer * powder * 2.2, 0.70);
        float forward = 0.28 + 1.15 * hgPhase(cosL, 0.72);

        vec3 ambSky = mix(vec3(0.012, 0.018, 0.036), vec3(0.14, 0.19, 0.28), dayFactor);
        vec3 ambStorm = mix(ambSky, vec3(0.075, 0.095, 0.118), storm * 0.75);
        vec3 cloudRad = ambStorm * mix(0.42, 1.05, 1.0 - density * 0.55)
                      + lightCol * scatter * forward * 0.44 * (1.0 - storm * 0.52);
        vec3 horizonHaze = sampleAtmosphereBase(normalize(vec3(dir.x, 0.02, dir.z)));
        vec3 cloudFinal = mix(horizonHaze, cloudRad, smoothstep(0.012, 0.24, up));
        col = mix(col, cloudFinal, cloudAlpha * 0.94);
      }
    } else {
      vec2 cloudUV = dir.xz / (up + 0.125) * 1.05 - windDir * (t * 0.013);
      float baseN = fbm3(cloudUV);
      float thresh = mix(0.56, 0.28, cloudCover) - 0.045;
      float density = smoothstep(thresh, thresh + 0.28, baseN);
      float cloudAlpha = clamp(density * 1.25, 0.0, 1.0) * horizonFade;
      if (cloudAlpha > 0.004) {
        vec3 ambSky = mix(vec3(0.012, 0.018, 0.036), vec3(0.14, 0.19, 0.28), dayFactor);
        vec3 ambStorm = mix(ambSky, vec3(0.075, 0.095, 0.118), storm * 0.75);
        float forward = 0.25 + 0.75 * hgPhase(cosL, 0.70);
        vec3 cloudRad = ambStorm * mix(0.48, 1.02, 1.0 - density * 0.50)
                      + lightCol * (1.0 - density * 0.55) * forward * 0.26 * (1.0 - storm * 0.52);
        vec3 horizonHaze = sampleAtmosphereBase(normalize(vec3(dir.x, 0.02, dir.z)));
        vec3 cloudFinal = mix(horizonHaze, cloudRad, smoothstep(0.012, 0.24, up));
        col = mix(col, cloudFinal, cloudAlpha * 0.85);
      }
    }
  }

  return max(col, vec3(0.0));
}

vec3 agxDefaultContrastApprox(vec3 x) {
  vec3 x2 = x * x;
  vec3 x4 = x2 * x2;
  return 15.5 * x4 * x2
       - 40.14 * x4 * x
       + 31.96 * x4
       - 6.868 * x2 * x
       + 0.4298 * x2
       + 0.1191 * x
       - 0.00232;
}

vec3 agxToneMap(vec3 col_in) {
  mat3 inset = mat3(
    vec3(0.84247906, 0.04232824, 0.04237565),
    vec3(0.07843360, 0.87846864, 0.07843360),
    vec3(0.07922375, 0.07916613, 0.87914297)
  );
  mat3 outset = mat3(
    vec3( 1.19687900, -0.05289685, -0.05297163),
    vec3(-0.09802088,  1.15190313, -0.09804345),
    vec3(-0.09902974, -0.09896118,  1.15107368)
  );

  vec3 col = max(inset * col_in, vec3(1e-6));
  col = clamp((log2(col) + 12.47393) / 16.5, vec3(0.0), vec3(1.0));
  col = agxDefaultContrastApprox(col);
  col = max(col, vec3(0.0));
  float luma = dot(col, vec3(0.2126, 0.7152, 0.0722));
  col = pow(col, vec3(1.08));
  col = max(vec3(luma) + (col - vec3(luma)) * 1.12, vec3(0.0));
  return clamp(outset * col, vec3(0.0), vec3(1.0));
}
`;

const SKY_VS = `#version 300 es
precision highp float;
out vec2 v_ndc;
void main() {
  vec2 p = vec2(-1.0, -1.0);
  if (gl_VertexID == 1) p = vec2(3.0, -1.0);
  if (gl_VertexID == 2) p = vec2(-1.0, 3.0);
  gl_Position = vec4(p, 0.9999, 1.0);
  v_ndc = p;
}
`;

const SKY_FS = `#version 300 es
${COMMON_GLSL}
in vec2 v_ndc;
out vec4 fragColor;
void main() {
  vec4 pNear = u_invViewProj * vec4(v_ndc, -1.0, 1.0);
  vec4 pFar = u_invViewProj * vec4(v_ndc, 1.0, 1.0);
  vec3 dir = normalize(pFar.xyz / pFar.w - pNear.xyz / pNear.w);
  float vig = 1.0 - 0.16 * dot(v_ndc, v_ndc);
  vec3 col = agxToneMap(sampleSky(dir, true) * u_screen.z * vig);
  float dither = (hash21(gl_FragCoord.xy) - 0.5) / 255.0;
  col = clamp(col + dither, vec3(0.0), vec3(1.0));
  fragColor = vec4(col, 1.0);
}
`;

const OCEAN_VS = `#version 300 es
precision highp float;
precision highp sampler2D;
layout(location = 0) in vec2 a_polar;

uniform mat4 u_viewProj;
uniform vec4 u_camPos;
uniform vec4 u_tileLens;
uniform sampler2D texC0;
uniform sampler2D texC1;
uniform sampler2D texC2;

out vec3 v_worldPos;
out vec2 v_origXZ;
out float v_dist;

void main() {
  float theta = a_polar.x;
  float rn = a_polar.y;
  float r = (rn <= 0.0001) ? 0.0 : 0.35 * pow(14000.0 / 0.35, (rn - 0.005) / 0.995);

  float wx = u_camPos.x + cos(theta) * r;
  float wz = u_camPos.z + sin(theta) * r;
  vec2 origXZ = vec2(wx, wz);

  vec4 s0 = textureLod(texC0, origXZ / u_tileLens.x, 0.0);
  vec4 s1 = textureLod(texC1, origXZ / u_tileLens.y, 0.0);
  vec4 s2 = textureLod(texC2, origXZ / u_tileLens.z, 0.0);

  float a0 = 1.0 - smoothstep(2400.0, 11500.0, r);
  float a1 = 1.0 - smoothstep(420.0, 2200.0, r);
  float a2 = 1.0 - smoothstep(75.0, 420.0, r);

  float dispH = s0.r * a0 + s1.r * a1 + s2.r * a2;
  float dispX = s0.g * a0 + s1.g * a1 + s2.g * a2;
  float dispZ = s0.b * a0 + s1.b * a1 + s2.b * a2;

  vec3 worldPos = vec3(wx + dispX, dispH, wz + dispZ);
  gl_Position = u_viewProj * vec4(worldPos, 1.0);
  v_worldPos = worldPos;
  v_origXZ = origXZ;
  v_dist = length(worldPos - u_camPos.xyz);
}
`;

const OCEAN_FS = `#version 300 es
${COMMON_GLSL}
in vec3 v_worldPos;
in vec2 v_origXZ;
in float v_dist;
out vec4 fragColor;

void cascadeTangents(sampler2D tex, vec2 uv, float tileLen, out vec3 du, out vec3 dv) {
  float inv2Cell = 64.0 / tileLen;
  vec3 sL = textureLod(tex, uv - vec2(TEXEL, 0.0), 0.0).rgb;
  vec3 sR = textureLod(tex, uv + vec2(TEXEL, 0.0), 0.0).rgb;
  vec3 sD = textureLod(tex, uv - vec2(0.0, TEXEL), 0.0).rgb;
  vec3 sU = textureLod(tex, uv + vec2(0.0, TEXEL), 0.0).rgb;
  vec3 dU = (sR - sL) * inv2Cell;
  vec3 dV = (sU - sD) * inv2Cell;
  du = vec3(dU.g, dU.r, dU.b);
  dv = vec3(dV.g, dV.r, dV.b);
}

float ggxDistribution(float NdotH, float alpha) {
  float a2 = alpha * alpha;
  float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
  return a2 / (PI * d * d + 1e-5);
}

float smithG1(float NdotX, float alpha) {
  float a2 = alpha * alpha;
  float denom = NdotX + sqrt(a2 + (1.0 - a2) * NdotX * NdotX);
  return (2.0 * NdotX) / max(denom, 1e-4);
}

void main() {
  float dist = v_dist;
  float t = u_camPos.w;
  vec3 V = normalize(u_camPos.xyz - v_worldPos);
  vec3 sunD = normalize(u_sunDir.xyz);
  float sunY = sunD.y;
  float storm = u_sssColor.w;
  float mist = u_extra.x;
  vec2 windDir = normalize(u_windParams.xy);
  vec2 windPerp = vec2(-windDir.y, windDir.x);
  float windNorm = clamp((u_windParams.z - 2.0) / 28.0, 0.0, 1.0);

  float dayFactor = smoothstep(-0.08, 0.22, sunY);
  float nightFactor = 1.0 - smoothstep(-0.15, 0.05, sunY);

  vec2 uv0 = v_origXZ / u_tileLens.x;
  vec2 uv1 = v_origXZ / u_tileLens.y;
  vec2 uv2 = v_origXZ / u_tileLens.z;

  float w0 = 1.0 - smoothstep(2000.0, 11500.0, dist);
  float w1 = 1.0 - smoothstep(320.0, 2100.0, dist);
  float w2 = 1.0 - smoothstep(55.0, 420.0, dist);
  float capFade = 1.0 - smoothstep(10.0, 190.0, dist);

  vec3 du0, dv0, du1, dv1, du2, dv2;
  cascadeTangents(texC0, uv0, u_tileLens.x, du0, dv0);
  cascadeTangents(texC1, uv1, u_tileLens.y, du1, dv1);
  cascadeTangents(texC2, uv2, u_tileLens.z, du2, dv2);

  vec3 du = du0 * w0 + du1 * w1 + du2 * w2;
  vec3 dv = dv0 * w0 + dv1 * w1 + dv2 * w2;

  du.x = clamp(du.x, -0.88, 2.8);
  dv.z = clamp(dv.z, -0.88, 2.8);
  float crestPinch = clamp(-(du.x + dv.z) * 0.55, 0.0, 1.6);

  vec3 Tu = vec3(1.0 + du.x, du.y, du.z);
  vec3 Tv = vec3(dv.x, dv.y, 1.0 + dv.z);
  vec3 N_macro = normalize(cross(Tv, Tu));
  N_macro = normalize(vec3(N_macro.x, max(N_macro.y, 0.14), N_macro.z));

  vec2 capG = vec2(0.0);
  if (capFade > 0.01) {
    capG = capillarySlope(v_origXZ, t, windDir, windNorm) * capFade;
  }
  vec3 N = normalize(N_macro + vec3(-capG.x, 0.0, -capG.y));
  N = normalize(vec3(N.x, max(N.y, 0.10), N.z));
  float NdotV = clamp(dot(N, V), 0.001, 1.0);

  float alpha0 = mix(0.022, 0.095, windNorm);
  float varCap = (1.0 - capFade) * (0.0020 + 0.0110 * windNorm);
  float varC2  = (1.0 - w2)      * (0.0028 + 0.0155 * windNorm);
  float varC1  = (1.0 - w1)      * (0.0042 + 0.0220 * windNorm);
  float alphaEff = clamp(sqrt(alpha0 * alpha0 + varCap + varC2 + varC1), 0.022, 0.52);

  float f0 = textureLod(texC0, uv0, 0.0).a;
  float f1 = textureLod(texC1, uv1, 0.0).a;
  float f2 = textureLod(texC2, uv2, 0.0).a;
  float rawFoam = clamp((f0 * 0.88 + f1 * 0.72 * (0.35 + 0.65 * w1) + f2 * 0.48 * (0.25 + 0.75 * w2)) * u_tileLens.w, 0.0, 1.35);

  float subVeil = 0.0;
  float whitecap = 0.0;
  float totalFoam = 0.0;
  vec3 Nf = N;
  float capFbm = 0.5;
  float laceMicro = 0.0;
  if (rawFoam >= 0.01 || crestPinch >= 0.45) {
    vec2 wFlow = vec2(dot(v_origXZ, windDir), dot(v_origXZ, windPerp));
    vec2 warpVec = vec2(
      fbm3(wFlow * 0.075 - vec2(t * 0.04, 0.0)),
      fbm3(wFlow * 0.075 + vec2(5.3, -3.7) - vec2(t * 0.03, 0.0))
    ) - 0.5;

    float subNoise = fbm3(wFlow * 0.36 + warpVec * 1.4 - vec2(t * 0.09, 0.0));
    subVeil = smoothstep(0.18, 0.55, rawFoam) * (0.45 + 0.55 * subNoise);

    float crestFoam = clamp(rawFoam + max(crestPinch - 0.52, 0.0) * 0.45 * windNorm, 0.0, 1.35);
    capFbm = fbm5(wFlow * 0.62 + warpVec * 1.9 - vec2(t * 0.14, 0.0));
    float capDetail = valueNoise(wFlow * 3.1 + warpVec * 3.0);
    whitecap = smoothstep(0.14, 0.48, crestFoam * (0.55 + 0.78 * capFbm) + capDetail * 0.08);

    vec2 laceUV = vec2(wFlow.x * 0.22 - t * 0.08, wFlow.y * 0.82) + warpVec * 0.95;
    float laceMain = fbm3(laceUV);
    laceMicro = valueNoise(laceUV * 3.4 + vec2(2.1, -6.3));
    float laceEroded = smoothstep(0.46, 0.70, laceMain * 0.78 + laceMicro * 0.26);
    float langmuir = smoothstep(0.06, 0.36, rawFoam) * laceEroded * 0.72;
    totalFoam = clamp(whitecap + langmuir * (1.0 - whitecap), 0.0, 1.0);

    Nf = normalize(N + vec3(warpVec.x * 0.22, 0.0, warpVec.y * 0.22) * whitecap);
  }
  float alphaFoam = mix(alphaEff, 0.55, totalFoam * 0.65);

  float F0 = 0.0204;
  float fresnel = clamp(F0 + (1.0 - F0) * pow(1.0 - NdotV, 5.0), 0.0, 1.0);

  vec3 moonDir = normalize(vec3(-sunD.x * 0.65, max(0.32, -sunD.y + 0.12), -sunD.z * 0.65));
  vec3 lightDir = nightFactor > 0.55 ? moonDir : sunD;
  vec3 lightCol = nightFactor > 0.55 ? vec3(0.44, 0.58, 0.84) * 0.65 : sunLightColor(sunY, storm, mist);
  float NdotL = max(dot(N, lightDir), 0.0);

  float ambIrr = mix(0.055, 1.0, dayFactor) * (1.0 - storm * 0.34) * (0.85 + 0.15 * mist);
  vec3 skyHem = sampleAtmosphereBase(vec3(0.0, 0.65, 0.76));
  vec3 waterBody = u_waterColor.rgb * (0.45 * ambIrr + 0.55 * skyHem) * (0.72 + 0.38 * (1.0 - NdotV));

  float crestThin = smoothstep(0.55, 2.6, v_worldPos.y) * (0.35 + 0.65 * clamp(crestPinch, 0.0, 1.2));
  float sssPhase = pow(max(dot(V, normalize(-lightDir + N * 0.35)), 0.0), 4.5);
  float sssAmt = crestThin * (sssPhase * 1.45) * u_extra.y * (1.0 - storm * 0.58) * (0.12 + 0.88 * (1.0 - nightFactor));
  waterBody += u_sssColor.rgb * sssAmt * (lightCol * 0.40 + skyHem * 0.16);

  vec3 subCol = mix(u_waterColor.rgb * 2.2, vec3(0.08, 0.12, 0.13), 0.55) * (0.35 * ambIrr + 0.65 * skyHem);
  waterBody = mix(waterBody, subCol, subVeil * 0.30);

  vec3 R = reflect(-V, N);
  float above = smoothstep(-0.18, 0.09, R.y);
  vec3 occDir = normalize(vec3(R.x, abs(R.y) * 0.35 + 0.014, R.z));
  vec3 sharpRefl = sampleSky(occDir, false);
  vec3 roughRefl = sampleSkyRough(occDir);
  float roughBlend = smoothstep(0.07, 0.40, alphaEff);
  vec3 skyRefl = mix(sharpRefl, roughRefl, roughBlend);
  skyRefl = mix(skyRefl * 0.18 + u_waterColor.rgb * 0.35, skyRefl, above);

  vec3 H = normalize(V + lightDir);
  float NdotH = max(dot(N, H), 0.0);
  float aTight = max(alphaEff * 0.68, 0.018);
  float aBroad = min(alphaFoam * 2.15 + 0.04, 0.68);
  float D = ggxDistribution(NdotH, aTight) * 0.65 + ggxDistribution(NdotH, aBroad) * 0.35;
  float G = smithG1(NdotV, aTight) * smithG1(NdotL, aTight);
  float troughVis = smoothstep(-0.08, 0.14, R.y) * smoothstep(-0.03, 0.16, lightDir.y);
  float specFade = (1.0 - totalFoam * 0.90) * troughVis;
  vec3 specular = lightCol * ((D * G * fresnel) / (4.0 * NdotV * NdotL + 0.002)) * NdotL * specFade * 0.85;

  vec3 col = mix(waterBody, skyRefl, fresnel * (1.0 - totalFoam * 0.55)) + specular;

  float foamNdotL = max(dot(Nf, lightDir), 0.0);
  vec3 foamSkyAmb = sampleAtmosphereBase(vec3(0.0, 0.72, 0.69)) * 0.72;
  vec3 foamSun = lightCol * foamNdotL * 0.44;
  vec3 foamAlbedo = mix(vec3(0.76, 0.82, 0.86), vec3(0.93, 0.95, 0.96), whitecap);
  foamAlbedo *= (foamSkyAmb + foamSun + vec3(0.04, 0.05, 0.06) * dayFactor);
  foamAlbedo *= mix(0.84, 1.04, capFbm);
  col = mix(col, foamAlbedo, totalFoam * 0.90);

  float bioNight = 1.0 - smoothstep(-0.18, -0.02, sunY);
  float bioStrength = max(bioNight * 0.58, u_waterColor.w);
  if (bioStrength > 0.01) {
    float bioPulse = 0.70 + 0.30 * sin(t * 2.2 + v_origXZ.x * 0.14 + v_origXZ.y * 0.11);
    float bioMask = smoothstep(0.06, 0.52, rawFoam) * (0.45 + 0.55 * laceMicro) * bioPulse;
    float bioEdge = smoothstep(0.02, 0.28, rawFoam) * 0.32;
    col += vec3(0.04, 0.92, 1.0) * (bioMask * 1.25 + bioEdge) * bioStrength;
  }

  vec3 flatHorizonDir = normalize(vec3(v_worldPos.x - u_camPos.x, 0.010, v_worldPos.z - u_camPos.z));
  vec3 horizonCol = sampleSky(flatHorizonDir, false);
  float fogDensity = mix(0.00014, 0.00046, clamp(storm * 0.65 + mist * 0.85, 0.0, 1.0));
  float fogAmt = 1.0 - exp(-pow(dist * fogDensity, 1.28));
  float farEdgeFade = smoothstep(9500.0, 13600.0, dist);
  col = mix(col, horizonCol, clamp(max(fogAmt, farEdgeFade), 0.0, 1.0));

  vec2 scrNdc = (gl_FragCoord.xy / max(u_screen.xy, vec2(1.0))) * 2.0 - 1.0;
  float vig = 1.0 - 0.16 * dot(scrNdc, scrNdc);
  col = agxToneMap(col * u_screen.z * vig);
  float dither = (hash21(gl_FragCoord.xy) - 0.5) / 255.0;
  col = clamp(col + dither, vec3(0.0), vec3(1.0));
  fragColor = vec4(col, 1.0);
}
`;

function compileShader(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(shader) || 'Unknown GLSL compile error';
    gl.deleteShader(shader);
    throw new Error(info);
  }
  return shader;
}

function linkProgram(gl, vsSrc, fsSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(prog) || 'Unknown GLSL link error';
    gl.deleteProgram(prog);
    throw new Error(info);
  }
  return prog;
}

function getUniformLocs(gl, prog) {
  return {
    viewProj: gl.getUniformLocation(prog, 'u_viewProj'),
    invViewProj: gl.getUniformLocation(prog, 'u_invViewProj'),
    camPos: gl.getUniformLocation(prog, 'u_camPos'),
    sunDir: gl.getUniformLocation(prog, 'u_sunDir'),
    windParams: gl.getUniformLocation(prog, 'u_windParams'),
    waterColor: gl.getUniformLocation(prog, 'u_waterColor'),
    sssColor: gl.getUniformLocation(prog, 'u_sssColor'),
    tileLens: gl.getUniformLocation(prog, 'u_tileLens'),
    screen: gl.getUniformLocation(prog, 'u_screen'),
    extra: gl.getUniformLocation(prog, 'u_extra'),
    texC0: gl.getUniformLocation(prog, 'texC0'),
    texC1: gl.getUniformLocation(prog, 'texC1'),
    texC2: gl.getUniformLocation(prog, 'texC2'),
  };
}

function bindSharedUniforms(gl, locs, uniformData, vpMat, invVpMat) {
  if (locs.viewProj) gl.uniformMatrix4fv(locs.viewProj, false, vpMat);
  if (locs.invViewProj) gl.uniformMatrix4fv(locs.invViewProj, false, invVpMat);
  if (locs.camPos) gl.uniform4f(locs.camPos, uniformData[32], uniformData[33], uniformData[34], uniformData[35]);
  if (locs.sunDir) gl.uniform4f(locs.sunDir, uniformData[36], uniformData[37], uniformData[38], uniformData[39]);
  if (locs.windParams) gl.uniform4f(locs.windParams, uniformData[40], uniformData[41], uniformData[42], uniformData[43]);
  if (locs.waterColor) gl.uniform4f(locs.waterColor, uniformData[44], uniformData[45], uniformData[46], uniformData[47]);
  if (locs.sssColor) gl.uniform4f(locs.sssColor, uniformData[48], uniformData[49], uniformData[50], uniformData[51]);
  if (locs.tileLens) gl.uniform4f(locs.tileLens, uniformData[52], uniformData[53], uniformData[54], uniformData[55]);
  if (locs.screen) gl.uniform4f(locs.screen, uniformData[56], uniformData[57], uniformData[58], uniformData[59]);
  if (locs.extra) gl.uniform4f(locs.extra, uniformData[60], uniformData[61], uniformData[62], uniformData[63]);
}

export function mat4PerspectiveGL(out, fovy, aspect, near, far) {
  const f = 1.0 / Math.tan(fovy * 0.5);
  const nf = 1.0 / (near - far);
  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1;
  out[14] = 2.0 * far * near * nf;
}

export function createWebGL2Renderer(canvas, N, ANG, RAD, verts, indices, memoryBuffer, cascadePtrs) {
  const opts = { alpha: false, antialias: false, depth: true, powerPreference: 'high-performance' };
  const gl = canvas.getContext('webgl2', opts) || canvas.getContext('webgl2', { alpha: false, antialias: false, depth: true });
  if (!gl) {
    throw new Error('WebGL2 context unavailable on this browser or device.');
  }

  let adapterName = gl.getParameter(gl.RENDERER) || 'WebGL2 GPU';
  const dbg = gl.getExtension('WEBGL_debug_renderer_info');
  if (dbg) {
    const unmasked = gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL);
    if (unmasked) adapterName = unmasked;
  }

  const skyProg = linkProgram(gl, SKY_VS, SKY_FS);
  const oceanProg = linkProgram(gl, OCEAN_VS, OCEAN_FS);
  const skyLocs = getUniformLocs(gl, skyProg);
  const oceanLocs = getUniformLocs(gl, oceanProg);

  const cascadeTex = [0, 1, 2].map(() => {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA16F, N, N);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    return tex;
  });

  const cascadeU16Views = cascadePtrs.map((ptr) => new Uint16Array(memoryBuffer, ptr, N * N * 4));

  const skyVao = gl.createVertexArray();
  const oceanVao = gl.createVertexArray();
  gl.bindVertexArray(oceanVao);

  const vertBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vertBuf);
  gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 8, 0);

  const idxBuf = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
  gl.bindVertexArray(null);

  gl.useProgram(skyProg);
  if (skyLocs.texC0) gl.uniform1i(skyLocs.texC0, 0);
  if (skyLocs.texC1) gl.uniform1i(skyLocs.texC1, 1);
  if (skyLocs.texC2) gl.uniform1i(skyLocs.texC2, 2);

  gl.useProgram(oceanProg);
  if (oceanLocs.texC0) gl.uniform1i(oceanLocs.texC0, 0);
  if (oceanLocs.texC1) gl.uniform1i(oceanLocs.texC1, 1);
  if (oceanLocs.texC2) gl.uniform1i(oceanLocs.texC2, 2);

  gl.disable(gl.CULL_FACE);

  const indexCount = indices.length;

  return {
    backend: 'WebGL2',
    adapterName,
    resize(w, h) {
      gl.viewport(0, 0, w, h);
    },
    render(uniformData, vpMat, invVpMat) {
      for (let c = 0; c < 3; c++) {
        gl.activeTexture(gl.TEXTURE0 + c);
        gl.bindTexture(gl.TEXTURE_2D, cascadeTex[c]);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, N, N, gl.RGBA, gl.HALF_FLOAT, cascadeU16Views[c]);
      }

      gl.clearColor(0, 0, 0, 1);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

      // Sky pass
      gl.disable(gl.DEPTH_TEST);
      gl.depthMask(false);
      gl.useProgram(skyProg);
      bindSharedUniforms(gl, skyLocs, uniformData, vpMat, invVpMat);
      gl.bindVertexArray(skyVao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);

      // Ocean pass
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LESS);
      gl.depthMask(true);
      gl.useProgram(oceanProg);
      bindSharedUniforms(gl, oceanLocs, uniformData, vpMat, invVpMat);
      gl.bindVertexArray(oceanVao);
      gl.drawElements(gl.TRIANGLES, indexCount, gl.UNSIGNED_INT, 0);
    },
  };
}
