/**
 * NeuroWay — Unified Single-Canvas 65,000-Particle 3D GPU Engine
 * Seamless GPU-native intro -> 3D MRI Brain -> Vortex -> Waves:
 *   Intro Act 1: 65,000 crisp particles stream upward forming a 3D perspective road (no glare!)
 *   Intro Act 2: Those exact particles assemble into crisp "NeuroWay" typography
 *   Intro Act 3: The letters physically morph in 3D directly into the FreeSurfer MRI Brain
 *   Intro Act 4: Minimalist HUD fades in cleanly around the living 3D brain
 */

const OCCLUDER_VS = `
precision highp float;
attribute vec3 a_pos;
attribute vec3 a_norm;
uniform vec2 u_res;
uniform float u_time, u_yaw, u_pitch, u_camDist, u_alpha, u_pulse;
mat2 rot2(float a){ float c=cos(a),s=sin(a); return mat2(c,-s,s,c); }
void main() {
  float breath = 1.0 + sin(u_time * 1.1) * (0.008 + u_alpha * 0.014) + u_pulse * 0.010;
  vec3 pos = a_pos * (breath * 0.965) - a_norm * 0.012;
  pos.xz = rot2(u_yaw) * pos.xz;
  pos.yz = rot2(u_pitch) * pos.yz;
  float zView = u_camDist - pos.z;
  float aspect = u_res.x / max(1.0, u_res.y);
  vec2 ndc = vec2(pos.x * 1.82 / (zView * aspect), pos.y * 1.82 / zView);
  gl_Position = vec4(ndc, clamp((zView - 2.6) / 3.4, -0.98, 0.98), 1.0);
}
`;
const OCCLUDER_FS = `precision highp float; void main(){ gl_FragColor = vec4(0.0,0.0,0.0,1.0); }`;

const PARTICLE_VS = `
precision highp float;

attribute vec3 a_pos;
attribute vec3 a_norm;
attribute float a_gyrus;
attribute float a_region;
attribute vec3 a_rand;     // x: 0..2pi, y: 0..1, z: normalized index 0..1
attribute vec3 a_textPos;  // 3D target position on "NeuroWay" wordmark

uniform vec2 u_res;
uniform float u_time, u_alphaPhase, u_betaPhase, u_yaw, u_pitch, u_camDist;
uniform float u_roadToText;  // 0.0 = upward particle road -> 1.0 = "NeuroWay" text
uniform float u_textToBrain; // 0.0 = "NeuroWay" text -> 1.0 = live 3D Brain/Vortex/Waves
uniform float u_wBrain, u_wVortex, u_wWaves;
uniform float u_bandFilter;  // 0=ALL, 1=DELTA, 2=THETA, 3=ALPHA, 4=BETA, 5=GAMMA
uniform float u_delta, u_theta, u_alpha, u_beta, u_gamma;
uniform float u_attention, u_load, u_pulse, u_synthetic;

varying float v_gyrus, v_activity, v_spark, v_lit, v_rim, v_bandMix, v_additive, v_introFade;

mat2 rot2(float a){ float c=cos(a),s=sin(a); return mat2(c,-s,s,c); }

vec3 vortexFlow(vec3 p, float t, float seed) {
  float a = sin(p.y * 2.6 + t * 0.75 + seed * 0.4) * cos(p.z * 2.2 - t * 0.55);
  float b = sin(p.z * 2.8 - t * 0.65 + seed * 0.3) * cos(p.x * 2.4 + t * 0.50);
  float c = sin(p.x * 2.5 + t * 0.60 - seed * 0.2) * cos(p.y * 2.7 - t * 0.70);
  return vec3(a, b, c);
}

void main() {
  float occW   = clamp(1.0 - a_region * 1.65, 0.0, 1.0);
  float centW  = 1.0 - abs(a_region - 0.5) * 2.0;
  float frontW = clamp((a_region - 0.35) * 1.65, 0.0, 1.0);

  float bandPower = 0.0, waveFreq = 5.8, waveSpeed = 2.2, spatialMask = 1.0, bandBreath = 1.0;
  if (u_bandFilter < 0.5) {
    bandPower = occW * u_alpha * 1.2 + centW * (u_theta * 0.7 + u_attention * 0.6) + frontW * (u_beta * 1.15 + u_load * 0.4);
    waveSpeed = 2.0 + u_beta * 2.0;
  } else if (u_bandFilter < 1.5) {
    bandPower = u_delta * 1.9; waveFreq = 2.0; waveSpeed = 0.75; spatialMask = 0.85; bandBreath = 2.2;
  } else if (u_bandFilter < 2.5) {
    bandPower = u_theta * 2.1; waveFreq = 3.8; waveSpeed = 1.45; spatialMask = 0.08 + 0.92 * centW; bandBreath = 1.2;
  } else if (u_bandFilter < 3.5) {
    bandPower = u_alpha * 2.1; waveFreq = 5.0; waveSpeed = 1.95; spatialMask = 0.06 + 0.94 * occW; bandBreath = 1.5;
  } else if (u_bandFilter < 4.5) {
    bandPower = u_beta * 2.2; waveFreq = 9.5; waveSpeed = 4.2; spatialMask = 0.06 + 0.94 * frontW; bandBreath = 0.6;
  } else if (u_bandFilter < 5.5) {
    bandPower = u_gamma * 3.0 + u_attention * 0.6; waveFreq = 16.0; waveSpeed = 6.5;
    spatialMask = 0.05 + 0.95 * smoothstep(0.55, 0.95, a_gyrus); bandBreath = 0.4;
  } else {
    // 6 = ALPHA + BETA (default hackathon focus: occipital alpha + frontal beta)
    bandPower = occW * u_alpha * 1.45 + frontW * u_beta * 1.45;
    waveFreq = 6.2; waveSpeed = 2.1 + u_beta * 2.2;
    spatialMask = 0.08 + 0.92 * max(occW, frontW); bandBreath = 1.25;
  }

  float wave = sin(a_pos.z * waveFreq - u_betaPhase * (waveSpeed * 0.45) + a_pos.y * 2.4 + a_rand.x * 0.35);
  float waveGlow = smoothstep(0.50, 1.0, wave) * (0.32 + u_pulse * 0.90) * spatialMask;

  // ── WORLD 0: REAL 3D MRI BRAIN ─────────────────────────────────────────────
  float breath = 1.0 + sin(u_alphaPhase * 1.15) * (0.010 + u_alpha * 0.018) * bandBreath + u_pulse * 0.014;
  vec3 pBrain = a_pos * breath + a_norm * (waveGlow * (0.032 + 0.020 * bandPower) * a_gyrus);
  if (u_synthetic > 0.01 && u_wBrain > 0.5) {
    float drift = u_synthetic * (0.06 + 0.20 * sin(u_time * 0.55 + a_rand.x) * a_rand.y);
    pBrain.xz = rot2(drift * 1.1) * pBrain.xz;
    pBrain += a_norm * drift * 0.40;
  }

  // ── WORLD 1: HARMONIC AURORA TOROID & NEURAL RIBBONS ───────────────────────
  vec3 pVortex = vec3(0.0);
  if (u_wVortex > 0.005) {
    float u = a_rand.z * 6.2831853 * 3.0 + a_rand.x * 0.12;
    float v = fract(a_rand.x * 1.73205 + a_rand.y * 0.61803) * 6.2831853;
    float layer = smoothstep(0.25, 0.85, a_rand.y);

    // Smoothly accumulated phases -> zero jitter when alpha/beta change
    float ribbonWave = sin(u * 3.0 - u_alphaPhase * 0.85 + v * 2.0) * (0.10 + u_alpha * 0.14);
    float fineRipple = cos(u * 7.0 + u_betaPhase * 1.35 - v * 3.0) * (0.025 + u_beta * 0.055);
    float R = mix(0.62, 0.96, layer) + ribbonWave + u_pulse * 0.04;
    float r = mix(0.14, 0.30, layer) * (0.85 + u_alpha * 0.45) + fineRipple;

    float phi = u + u_alphaPhase * mix(0.18, -0.12, layer);
    float theta = v + u_betaPhase * 0.32 + sin(u * 2.0) * 0.45;

    float cx = (R + r * cos(theta)) * cos(phi);
    float cz = (R + r * cos(theta)) * sin(phi);
    float cy = r * sin(theta) * (1.15 + u_attention * 0.25) + sin(phi * 3.0 - u_alphaPhase * 0.7) * 0.16;

    // Subtle organic tilt so the toroid reads as a 3D sculpture
    vec3 tor = vec3(cx, cy, cz);
    tor.yz = rot2(0.38) * tor.yz;
    tor.xy = rot2(0.18 * sin(u_alphaPhase * 0.25)) * tor.xy;
    pVortex = tor;
  }

  // ── WORLD 2: EXPANSIVE, CALM 3D WAVE OCEAN ─────────────────────────────────
  vec3 pWaves = vec3(0.0);
  if (u_wWaves > 0.005) {
    float row = floor(a_rand.z * 180.0);
    float col = fract(a_rand.z * 180.0);
    float gx = (col - 0.5) * 4.4;
    float gz = (row / 180.0 - 0.5) * 3.8;
    float radialEnv = exp(-(gx * gx * 0.16 + gz * gz * 0.18));

    float w1 = sin(gx * 2.1 + u_alphaPhase * 0.65 + gz * 1.35) * (0.14 + u_alpha * 0.11);
    float w2 = cos(gx * 4.2 - u_betaPhase * 1.05 - gz * 2.1) * (0.045 + u_beta * 0.065);
    float w3 = sin(length(vec2(gx, gz)) * 3.4 - u_time * 0.95) * (0.03 + u_pulse * 0.045);
    pWaves = vec3(gx, (w1 + w2 + w3) * radialEnv - 0.12, gz);
  }

  vec3 posMain = pBrain * u_wBrain + pVortex * u_wVortex + pWaves * u_wWaves;
  float nonBrain = 1.0 - u_wBrain;
  vec3 nrm = a_norm;

  float effectiveYaw = mix(u_yaw, u_yaw * 0.35, u_wWaves);
  posMain.xz = rot2(effectiveYaw) * posMain.xz;
  posMain.yz = rot2(u_pitch) * posMain.yz;
  nrm.xz = rot2(effectiveYaw) * nrm.xz;
  nrm.yz = rot2(u_pitch) * nrm.yz;
  nrm = normalize(nrm);

  // ── SEAMLESS INTRO: HIGHWAY EXITS PAST CAMERA -> NEW PARTICLES FORM "NeuroWay" -> 3D BRAIN
  vec3 finalPos = posMain;
  float introFactor = 1.0 - u_textToBrain;
  float introAlpha = 1.0;

  if (introFactor > 0.001) {
    bool isRoadParticle = (a_rand.y < 0.08);
    bool isTextParticle = (a_rand.y >= 0.08 && a_rand.y < 0.19);

    float stagger = fract(a_rand.x * 0.7) * 0.18;
    float t1 = smoothstep(stagger, 1.0, u_roadToText);
    float t2 = smoothstep(stagger, 1.0, u_textToBrain);

    if (isRoadParticle) {
      // Fast driving highway that exits cleanly downward past the camera
      float d = fract(a_rand.z * 6.0 + u_time * 0.95);
      float roadZ = mix(-4.2, 1.95, d) + t1 * 2.6;
      float roadCurveX = sin(d * 4.8 - u_time * 2.8) * 0.48 * (1.0 - d * 0.45);
      float uLane = fract(a_rand.x * 3.17);
      float laneX = (uLane < 0.25) ? -0.38
                  : (uLane < 0.50) ?  0.38
                  : (uLane < 0.62) ?  0.0
                  : (uLane - 0.81) * 1.9;
      float widthScale = mix(0.18, 1.15, d * d);
      vec3 pRoad = vec3(
        roadCurveX + laneX * widthScale,
        mix(0.08, -0.78, d) - t1 * 1.75,
        roadZ
      );

      if (u_textToBrain < 0.01) {
        finalPos = pRoad;
        float roadVis = smoothstep(0.0, 0.14, d) * smoothstep(1.0, 0.86, d);
        introAlpha = roadVis * (1.0 - smoothstep(0.0, 0.78, u_roadToText));
      } else {
        // Also bloom directly from the "NeuroWay" letters into the brain!
        finalPos = mix(a_textPos, posMain, t2);
        introAlpha = smoothstep(0.05, 0.55, t2);
      }
    } else if (isTextParticle) {
      // Airy "NeuroWay" particles flying in from outside frame -> then morphing into 3D Brain
      float outerR = 2.65 + fract(a_rand.x * 2.1) * 1.3;
      vec3 pOutside = vec3(
        cos(a_rand.x) * outerR * 1.4,
        sin(a_rand.x) * outerR * 0.9,
        -0.8 + fract(a_rand.z * 11.0) * 1.2
      );
      vec3 pText = a_textPos + vec3(0.0, sin(u_time * 1.6 + a_textPos.x * 2.5) * 0.008, 0.0);

      vec3 pWord = mix(pOutside, pText, t1);
      float midArc = sin(t2 * 3.14159265);
      vec3 swirlOffset = vec3(
        sin(a_rand.x + t2 * 3.0) * 0.16,
        cos(a_rand.x * 1.3 + t2 * 2.5) * 0.14,
        sin(a_rand.x * 0.7) * 0.24
      ) * midArc;

      finalPos = mix(pWord, posMain, t2) + swirlOffset;
      introAlpha = smoothstep(0.05, 0.50, t1) * 0.88;
    } else {
      // NO random circle! All remaining cortical particles bloom DIRECTLY out of the "NeuroWay" letters!
      float midArc = sin(t2 * 3.14159265);
      vec3 swirlOffset = vec3(
        sin(a_rand.x + t2 * 3.2) * 0.18,
        cos(a_rand.x * 1.4 + t2 * 2.6) * 0.16,
        sin(a_rand.x * 0.9) * 0.28
      ) * midArc;
      finalPos = mix(a_textPos, posMain, t2) + swirlOffset;
      introAlpha = smoothstep(0.02, 0.45, t2);
    }
  }

  vec3 viewDir = vec3(0.0, 0.0, 1.0);
  vec3 lightKey = normalize(vec3(0.45, 0.70, 0.85));
  float diff = max(dot(nrm, lightKey), 0.0);
  float fresnel = pow(1.0 - max(dot(nrm, viewDir), 0.0), 2.2);

  float zView = u_camDist - finalPos.z;
  float aspect = u_res.x / max(1.0, u_res.y);
  vec2 ndc = vec2(finalPos.x * 1.82 / (zView * aspect), finalPos.y * 1.82 / zView);
  float ndcZ = clamp((zView - 2.6) / 3.4, -0.98, 0.98);
  gl_Position = vec4(ndc, ndcZ, 1.0);

  // Use thin, crisp brain-identical micro-particles throughout the entire intro (NO glare!)
  float zoomScale = clamp(2.85 / zView, 0.55, 1.95);
  float brainPt = mix(mix(1.3, 2.75, a_gyrus), 2.05, nonBrain) * zoomScale;
  float introPt = mix(1.35, 1.85, a_rand.y);
  float baseSize = mix(brainPt, introPt, introFactor);
  float sparkOut = mix(waveGlow, clamp(0.30 + u_pulse * 0.50 + abs(finalPos.y) * 1.4, 0.0, 1.15), nonBrain * 0.65);
  sparkOut *= u_textToBrain; // Keep intro completely crisp without whiteout sparks

  gl_PointSize = clamp(baseSize * (1.0 + sparkOut * 0.42) * (min(u_res.x, u_res.y) / 900.0), 1.15, 4.8);

  v_gyrus = mix(mix(a_gyrus, clamp(0.45 + finalPos.y * 1.6, 0.15, 1.0), nonBrain), 0.78, introFactor);
  v_activity = clamp(bandPower * spatialMask, 0.0, 1.4) * u_textToBrain;
  v_spark = sparkOut;
  float litMain = mix((0.26 + 0.74 * diff) * mix(1.0, 0.25 + 0.95 * spatialMask, step(0.5, u_bandFilter)), 0.72 + 0.28 * clamp((finalPos.z + 1.8) / 3.6, 0.0, 1.0), nonBrain);
  v_lit = mix(litMain, 0.88, introFactor);
  v_rim = fresnel * u_textToBrain;
  v_bandMix = mix(mix(a_region, clamp(0.5 + finalPos.y * 1.8, 0.0, 1.0), nonBrain * 0.75), clamp(0.5 + a_textPos.x * 0.45, 0.0, 1.0), introFactor);
  v_additive = nonBrain * u_textToBrain;
  v_introFade = mix(1.0, introAlpha, introFactor);
}
`;

const PARTICLE_FS = `
precision highp float;

uniform float u_bandFilter, u_synthetic, u_wWaves;
varying float v_gyrus, v_activity, v_spark, v_lit, v_rim, v_bandMix, v_additive, v_introFade;

void main() {
  vec2 c = gl_PointCoord - vec2(0.5);
  float r = length(c);
  if (r > 0.5) discard;
  float dotMask = smoothstep(0.5, 0.14, r);

  vec3 cLow, cHigh;
  if (u_synthetic > 0.5) {
    cLow = vec3(0.46, 0.36, 0.98); cHigh = vec3(0.95, 0.66, 0.94);
  } else if (u_bandFilter > 0.5 && u_bandFilter < 1.5) {
    cLow = vec3(0.18, 0.32, 0.80); cHigh = vec3(0.52, 0.74, 1.00);
  } else if (u_bandFilter >= 1.5 && u_bandFilter < 2.5) {
    cLow = vec3(0.08, 0.58, 0.56); cHigh = vec3(0.48, 0.98, 0.86);
  } else if (u_bandFilter >= 2.5 && u_bandFilter < 3.5) {
    cLow = vec3(0.14, 0.56, 0.90); cHigh = vec3(0.68, 0.95, 1.00);
  } else if (u_bandFilter >= 3.5 && u_bandFilter < 4.5) {
    cLow = vec3(0.44, 0.38, 0.92); cHigh = vec3(0.90, 0.84, 1.00);
  } else if (u_bandFilter >= 4.5) {
    cLow = vec3(0.76, 0.28, 0.62); cHigh = vec3(1.00, 0.82, 0.94);
  } else if (u_wWaves > 0.4) {
    cLow = vec3(0.10, 0.48, 0.82); cHigh = vec3(0.86, 0.95, 1.00);
  } else {
    cLow = vec3(0.16, 0.60, 0.88); cHigh = vec3(0.78, 0.88, 1.00);
  }

  vec3 baseCol = mix(cLow, cHigh, smoothstep(0.12, 0.88, v_bandMix));
  vec3 pureWhite = vec3(0.97, 0.99, 1.00);

  float fold = smoothstep(0.10, 0.88, v_gyrus);
  vec3 col = baseCol * (0.28 + 0.88 * fold) * v_lit * (0.82 + v_activity * 0.40);
  col += baseCol * v_rim * (0.55 * (1.0 - v_additive));
  col = mix(col, pureWhite, clamp(v_spark * 0.72, 0.0, 0.88));

  float aBrain = clamp(0.26 + 0.70 * fold + v_rim * 0.35 + v_spark * 0.45, 0.0, 0.94);
  float aMorph = clamp(0.14 + 0.32 * v_spark + 0.22 * fold, 0.0, 0.60);
  float alpha = dotMask * mix(aBrain, aMorph, v_additive) * v_introFade;
  gl_FragColor = vec4(clamp(col, 0.0, 1.0), alpha);
}
`;

/** Sample crisp 3D particle coordinates spelling "NeuroWay" matching our exact particle count. */
function sampleWordmarkTargets(count) {
  const w = 1024;
  const h = 256;
  const off = document.createElement("canvas");
  off.width = w;
  off.height = h;
  const ctx = off.getContext("2d");
  ctx.fillStyle = "#ffffff";
  ctx.font = '300 148px "Segoe UI Variable", "Segoe UI", system-ui, sans-serif';
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText("NeuroWay", w / 2, h / 2);

  const img = ctx.getImageData(0, 0, w, h).data;
  const pts = [];
  // Sparser grid (step 5) so individual luminous particles are clearly visible inside each letter!
  for (let y = 0; y < h; y += 5) {
    for (let x = 0; x < w; x += 5) {
      if (img[(y * w + x) * 4 + 3] > 140) {
        const wx = ((x - w / 2) / (w / 2)) * 1.48;
        const wy = -((y - h / 2) / (w / 2)) * 1.48;
        pts.push(wx, wy);
      }
    }
  }

  const nPts = Math.max(1, pts.length / 2);
  const out = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    // Pick uniformly with micro-jitter so all 65,000 particles form razor-sharp letters
    const idx = Math.floor(Math.random() * nPts) * 2;
    out[i * 3] = pts[idx] + (Math.random() - 0.5) * 0.008;
    out[i * 3 + 1] = pts[idx + 1] + (Math.random() - 0.5) * 0.008;
    out[i * 3 + 2] = (Math.random() - 0.5) * 0.035;
  }
  return out;
}

export class NeuroShaderEngine {
  constructor(canvas, onIntroComplete = null) {
    this.canvas = canvas;
    this.onIntroComplete = onIntroComplete;
    this.gl = canvas.getContext("webgl", { preserveDrawingBuffer: true, antialias: true, depth: true });
    if (!this.gl) throw new Error("WebGL not supported");

    this.mode = 0; // 0: Мозг, 1: Аврора · Тороид, 2: Волны
    this.bandFilter = 6; // Default: Alpha + Beta (user can toggle "Все" for all 5 rhythms)
    this.startTime = performance.now();
    this.alphaPhase = 0.0;
    this.betaPhase = 0.0;
    this.introStartTime = null;
    this.introFinished = false;
    this.brainCount = 0;
    this.surfIndexCount = 0;
    this.weights = [1, 0, 0];

    this.yaw = 0.78;
    this.pitch = 0.24;
    this.yawVel = 0.20; // smooth angular velocity (auto-orbit target = 0.20 rad/s)
    this.lastRenderTs = performance.now();
    this.camDist = 3.05;
    this.targetCamDist = 3.05;
    this.isDragging = false;
    this.lastMouse = { x: 0, y: 0 };

    this.smooth = {
      delta: 0.2, theta: 0.2, alpha: 0.35, beta: 0.25, gamma: 0.08,
      attention: 0.5, load: 0.4, iaf: 0.5, pulse: 0.0, synthetic: 0.0,
    };
    this.target = { ...this.smooth };

    this._initPrograms();
    this._bindInteractions();
    this._loadBrainAssets();
    this.resize();
  }

  _bindInteractions() {
    window.addEventListener("mousedown", (e) => {
      if (e.target !== this.canvas) return;
      this.isDragging = true;
      this.lastMouse = { x: e.clientX, y: e.clientY };
    });
    window.addEventListener("mousemove", (e) => {
      if (!this.isDragging) return;
      const dx = e.clientX - this.lastMouse.x;
      const dy = e.clientY - this.lastMouse.y;
      this.yaw += dx * 0.0065;
      this.pitch = Math.max(-1.15, Math.min(1.15, this.pitch + dy * 0.0065));
      // Capture smooth inertia velocity for release
      this.yawVel = Math.max(-3.5, Math.min(3.5, dx * 0.32));
      this.lastMouse = { x: e.clientX, y: e.clientY };
    });
    window.addEventListener("mouseup", () => { this.isDragging = false; });

    window.addEventListener("wheel", (e) => {
      if (e.target !== this.canvas && !e.target.closest("#view-install")) return;
      e.preventDefault();
      this.targetCamDist = Math.max(1.65, Math.min(5.6, this.targetCamDist + e.deltaY * 0.0022));
    }, { passive: false });
  }

  _compile(type, src) {
    const gl = this.gl;
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) console.error("Shader error:", gl.getShaderInfoLog(sh));
    return sh;
  }

  _link(vs, fs) {
    const gl = this.gl;
    const p = gl.createProgram();
    gl.attachShader(p, this._compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, this._compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) console.error("Link error:", gl.getProgramInfoLog(p));
    return p;
  }

  _uniforms(prog, names) {
    const out = {};
    for (const n of names) out[n] = this.gl.getUniformLocation(prog, n);
    return out;
  }

  _initPrograms() {
    const gl = this.gl;
    this.occProg = this._link(OCCLUDER_VS, OCCLUDER_FS);
    this.occA = { pos: gl.getAttribLocation(this.occProg, "a_pos"), norm: gl.getAttribLocation(this.occProg, "a_norm") };
    this.occU = this._uniforms(this.occProg, ["u_res", "u_time", "u_yaw", "u_pitch", "u_camDist", "u_alpha", "u_pulse"]);

    this.partProg = this._link(PARTICLE_VS, PARTICLE_FS);
    this.partA = {
      pos: gl.getAttribLocation(this.partProg, "a_pos"),
      norm: gl.getAttribLocation(this.partProg, "a_norm"),
      gyrus: gl.getAttribLocation(this.partProg, "a_gyrus"),
      region: gl.getAttribLocation(this.partProg, "a_region"),
      rand: gl.getAttribLocation(this.partProg, "a_rand"),
      textPos: gl.getAttribLocation(this.partProg, "a_textPos"),
    };
    this.partU = this._uniforms(this.partProg, [
      "u_res", "u_time", "u_alphaPhase", "u_betaPhase", "u_yaw", "u_pitch", "u_camDist",
      "u_roadToText", "u_textToBrain",
      "u_wBrain", "u_wVortex", "u_wWaves",
      "u_bandFilter", "u_delta", "u_theta", "u_alpha", "u_beta", "u_gamma",
      "u_attention", "u_load", "u_pulse", "u_synthetic",
    ]);

    this.surfPosBuf = gl.createBuffer();
    this.surfNormBuf = gl.createBuffer();
    this.surfIdxBuf = gl.createBuffer();

    this.brainPosBuf = gl.createBuffer();
    this.brainNormBuf = gl.createBuffer();
    this.brainGyrBuf = gl.createBuffer();
    this.brainRegBuf = gl.createBuffer();
    this.brainRandBuf = gl.createBuffer();
    this.textPosBuf = gl.createBuffer();
  }

  async _loadBrainAssets() {
    const gl = this.gl;
    try {
      const res = await fetch("/static/brain_surface.bin?v=1");
      const buf = await res.arrayBuffer();
      const [nVerts, nIndices] = new Uint32Array(buf, 0, 2);
      const vF = new Float32Array(buf, 8, nVerts * 7);
      const idx = new Uint16Array(buf, 8 + nVerts * 7 * 4, nIndices);

      const pos = new Float32Array(nVerts * 3);
      const nrm = new Float32Array(nVerts * 3);
      for (let i = 0; i < nVerts; i++) {
        const b = i * 7;
        pos[i * 3] = vF[b]; pos[i * 3 + 1] = vF[b + 1]; pos[i * 3 + 2] = vF[b + 2];
        nrm[i * 3] = vF[b + 3]; nrm[i * 3 + 1] = vF[b + 4]; nrm[i * 3 + 2] = vF[b + 5];
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, this.surfPosBuf); gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.surfNormBuf); gl.bufferData(gl.ARRAY_BUFFER, nrm, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.surfIdxBuf); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
      this.surfIndexCount = nIndices;
    } catch (e) { console.error(e); }

    try {
      const res = await fetch("/static/brain_mesh.bin?v=2");
      const buf = await res.arrayBuffer();
      const packed = new Float32Array(buf);
      const count = Math.floor(packed.length / 8);

      const pos = new Float32Array(count * 3);
      const nrm = new Float32Array(count * 3);
      const gyr = new Float32Array(count);
      const reg = new Float32Array(count);
      const rnd = new Float32Array(count * 3);
      for (let i = 0; i < count; i++) {
        const b = i * 8;
        pos[i * 3] = packed[b]; pos[i * 3 + 1] = packed[b + 1]; pos[i * 3 + 2] = packed[b + 2];
        nrm[i * 3] = packed[b + 3]; nrm[i * 3 + 1] = packed[b + 4]; nrm[i * 3 + 2] = packed[b + 5];
        gyr[i] = packed[b + 6]; reg[i] = packed[b + 7];
        rnd[i * 3] = Math.random() * 6.2831;
        rnd[i * 3 + 1] = Math.random();
        rnd[i * 3 + 2] = i / Math.max(1, count - 1);
      }

      const textPts = sampleWordmarkTargets(count);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.brainPosBuf); gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.brainNormBuf); gl.bufferData(gl.ARRAY_BUFFER, nrm, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.brainGyrBuf); gl.bufferData(gl.ARRAY_BUFFER, gyr, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.brainRegBuf); gl.bufferData(gl.ARRAY_BUFFER, reg, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.brainRandBuf); gl.bufferData(gl.ARRAY_BUFFER, rnd, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.textPosBuf); gl.bufferData(gl.ARRAY_BUFFER, textPts, gl.STATIC_DRAW);

      this.brainCount = count;
      this.introStartTime = performance.now();
    } catch (e) { console.error(e); }
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.floor(this.canvas.clientWidth * dpr);
    const h = Math.floor(this.canvas.clientHeight * dpr);
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      this.gl.viewport(0, 0, w, h);
    }
  }

  setMode(idx) { this.mode = idx; }
  setBandFilter(idx) { this.bandFilter = idx; }

  updateBrainState(frame) {
    if (!frame) return;
    const b = frame.bands || {};
    this.target.delta = Math.min(1, (b.delta || 0.18) * 2.2);
    this.target.theta = Math.min(1, (b.theta || 0.18) * 2.2);
    this.target.alpha = Math.min(1, (b.alpha || 0.25) * 1.9);
    this.target.beta = Math.min(1, (b.beta || 0.2) * 2.2);
    this.target.gamma = Math.min(1, (b.gamma || 0.06) * 4.5);
    this.target.attention = frame.attention ?? 0.5;
    this.target.load = frame.cognitive_load ?? 0.4;
    this.target.iaf = Math.max(0, Math.min(1, ((frame.iaf || 10.0) - 7.5) / 6.0));
    this.target.synthetic = frame.is_synthetic ? 1.0 : 0.0;
  }

  render(audioPulse = 0.0) {
    this.resize();
    const gl = this.gl;
    for (const k of ["delta", "theta", "alpha", "beta", "gamma", "attention", "load", "iaf", "synthetic"]) {
      this.smooth[k] += (this.target[k] - this.smooth[k]) * 0.065;
    }
    this.smooth.pulse += (audioPulse - this.smooth.pulse) * 0.25;
    this.camDist += (this.targetCamDist - this.camDist) * 0.12;

    let wSum = 0;
    for (let i = 0; i < 3; i++) {
      const tgt = i === this.mode ? 1.0 : 0.0;
      this.weights[i] += (tgt - this.weights[i]) * 0.05;
      wSum += this.weights[i];
    }
    const w = this.weights.map((x) => x / (wSum || 1));

    const now = performance.now();
    const dt = Math.min(0.05, (now - this.lastRenderTs) * 0.001);
    this.lastRenderTs = now;
    const elapsed = (now - this.startTime) * 0.001;
    this.alphaPhase += dt * (0.75 + this.smooth.alpha * 0.45);
    this.betaPhase += dt * (0.95 + this.smooth.beta * 0.70);

    // Smooth inertia: after releasing mouse, velocity eases seamlessly into auto-orbit (0.20 rad/s)
    if (!this.isDragging) {
      this.yawVel += (0.20 - this.yawVel) * 0.045;
      this.yaw += this.yawVel * dt;
    }

    // Seamless 3-Act Intro Timeline (seconds since mesh loaded):
    // 0.0 -> 1.1s : Upward perspective particle road
    // 1.1 -> 2.1s : Smoothly forms "NeuroWay" wordmark
    // 2.1 -> 2.75s: Holds crisp "NeuroWay"
    // 2.75 -> 4.15s: Morphs those exact 65,000 particles directly into the 3D MRI Brain!
    // 3.9s+        : Triggers smooth HUD fade-in!
    let roadToText = 0.0;
    let textToBrain = 0.0;
    if (this.introStartTime !== null) {
      const it = (now - this.introStartTime) * 0.001;
      roadToText = Math.max(0, Math.min(1, (it - 1.45) / 0.65));
      textToBrain = Math.max(0, Math.min(1, (it - 2.45) / 0.85));
      if (!this.introFinished && textToBrain >= 0.88) {
        this.introFinished = true;
        if (this.onIntroComplete) this.onIntroComplete();
      }
    }

    const yaw = this.yaw;
    const pitch = this.pitch;

    gl.clearColor(0.016, 0.022, 0.038, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    // Activate invisible depth occluder only once brain has assembled
    const useOccluder = textToBrain > 0.92 && w[0] > 0.88 && this.surfIndexCount > 0;
    if (useOccluder) {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.disable(gl.BLEND);
      gl.colorMask(false, false, false, false);
      gl.depthMask(true);
      gl.useProgram(this.occProg);

      for (let i = 0; i < 7; i++) gl.disableVertexAttribArray(i);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.surfPosBuf);
      gl.enableVertexAttribArray(this.occA.pos);
      gl.vertexAttribPointer(this.occA.pos, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.surfNormBuf);
      gl.enableVertexAttribArray(this.occA.norm);
      gl.vertexAttribPointer(this.occA.norm, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.surfIdxBuf);

      gl.uniform2f(this.occU.u_res, this.canvas.width, this.canvas.height);
      gl.uniform1f(this.occU.u_time, elapsed);
      gl.uniform1f(this.occU.u_yaw, yaw);
      gl.uniform1f(this.occU.u_pitch, pitch);
      gl.uniform1f(this.occU.u_camDist, this.camDist);
      gl.uniform1f(this.occU.u_alpha, this.smooth.alpha);
      gl.uniform1f(this.occU.u_pulse, this.smooth.pulse);
      gl.drawElements(gl.TRIANGLES, this.surfIndexCount, gl.UNSIGNED_SHORT, 0);
      gl.colorMask(true, true, true, true);
    } else {
      gl.disable(gl.DEPTH_TEST);
    }

    if (this.brainCount > 0) {
      for (let i = 0; i < 7; i++) gl.disableVertexAttribArray(i);
      gl.enable(gl.BLEND);
      // Smooth non-additive blending across all 3 worlds -> zero sudden brightness pop or glare
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      gl.useProgram(this.partProg);

      const bind = (buf, loc, sz) => {
        if (loc < 0) return;
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, sz, gl.FLOAT, false, 0, 0);
      };
      bind(this.brainPosBuf, this.partA.pos, 3);
      bind(this.brainNormBuf, this.partA.norm, 3);
      bind(this.brainGyrBuf, this.partA.gyrus, 1);
      bind(this.brainRegBuf, this.partA.region, 1);
      bind(this.brainRandBuf, this.partA.rand, 3);
      bind(this.textPosBuf, this.partA.textPos, 3);

      const u = this.partU;
      gl.uniform2f(u.u_res, this.canvas.width, this.canvas.height);
      gl.uniform1f(u.u_time, elapsed);
      gl.uniform1f(u.u_alphaPhase, this.alphaPhase);
      gl.uniform1f(u.u_betaPhase, this.betaPhase);
      gl.uniform1f(u.u_yaw, yaw);
      gl.uniform1f(u.u_pitch, pitch);
      gl.uniform1f(u.u_camDist, this.camDist);
      gl.uniform1f(u.u_roadToText, roadToText);
      gl.uniform1f(u.u_textToBrain, textToBrain);
      gl.uniform1f(u.u_wBrain, w[0]);
      gl.uniform1f(u.u_wVortex, w[1]);
      gl.uniform1f(u.u_wWaves, w[2]);
      gl.uniform1f(u.u_bandFilter, this.bandFilter);
      gl.uniform1f(u.u_delta, this.smooth.delta);
      gl.uniform1f(u.u_theta, this.smooth.theta);
      gl.uniform1f(u.u_alpha, this.smooth.alpha);
      gl.uniform1f(u.u_beta, this.smooth.beta);
      gl.uniform1f(u.u_gamma, this.smooth.gamma);
      gl.uniform1f(u.u_attention, this.smooth.attention);
      gl.uniform1f(u.u_load, this.smooth.load);
      gl.uniform1f(u.u_pulse, this.smooth.pulse);
      gl.uniform1f(u.u_synthetic, this.smooth.synthetic);

      gl.drawArrays(gl.POINTS, 0, this.brainCount);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }
    gl.disable(gl.DEPTH_TEST);
  }

  /**
   * Deterministic single-frame GPU render for Module 1 MP4 export (768x432).
   * Uses the exact live NeuroWay WebGL shaders + FreeSurfer Z-occluder + 65,000 particles.
   */
  renderExportFrame(elapsed, alphaNorm, betaNorm, yaw, pitch, mode = 0) {
    const gl = this.gl;
    const W = 768;
    const H = 432;
    if (this.canvas.width !== W || this.canvas.height !== H) {
      this.canvas.width = W;
      this.canvas.height = H;
      gl.viewport(0, 0, W, H);
    }

    const w = [mode === 0 ? 1.0 : 0.0, mode === 1 ? 1.0 : 0.0, mode === 2 ? 1.0 : 0.0];
    // Alpha drives cortical breathing/scale & occipital glow; Beta drives bright contrast & frontal energy
    const camDist = 4.35 - alphaNorm * 0.58;
    const uAlpha = 0.15 + alphaNorm * 1.25;
    const uBeta = 0.12 + betaNorm * 1.45;
    const uAtt = 0.25 + betaNorm * 0.75;
    const uLoad = 0.20 + betaNorm * 0.70;
    const uPulse = 0.10 + betaNorm * 0.65;

    gl.clearColor(0.016, 0.022, 0.038, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    if (w[0] > 0.5 && this.surfIndexCount > 0) {
      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.disable(gl.BLEND);
      gl.colorMask(false, false, false, false);
      gl.depthMask(true);
      gl.useProgram(this.occProg);

      for (let i = 0; i < 7; i++) gl.disableVertexAttribArray(i);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.surfPosBuf);
      gl.enableVertexAttribArray(this.occA.pos);
      gl.vertexAttribPointer(this.occA.pos, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.surfNormBuf);
      gl.enableVertexAttribArray(this.occA.norm);
      gl.vertexAttribPointer(this.occA.norm, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.surfIdxBuf);

      gl.uniform2f(this.occU.u_res, W, H);
      gl.uniform1f(this.occU.u_time, elapsed);
      gl.uniform1f(this.occU.u_yaw, yaw);
      gl.uniform1f(this.occU.u_pitch, pitch);
      gl.uniform1f(this.occU.u_camDist, camDist);
      gl.uniform1f(this.occU.u_alpha, uAlpha);
      gl.uniform1f(this.occU.u_pulse, uPulse);
      gl.drawElements(gl.TRIANGLES, this.surfIndexCount, gl.UNSIGNED_SHORT, 0);
      gl.colorMask(true, true, true, true);
    } else {
      gl.disable(gl.DEPTH_TEST);
    }

    if (this.brainCount > 0) {
      for (let i = 0; i < 7; i++) gl.disableVertexAttribArray(i);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, w[0] > 0.5 ? gl.ONE_MINUS_SRC_ALPHA : gl.ONE);
      gl.depthMask(false);
      gl.useProgram(this.partProg);

      const bind = (buf, loc, sz) => {
        if (loc < 0) return;
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.enableVertexAttribArray(loc);
        gl.vertexAttribPointer(loc, sz, gl.FLOAT, false, 0, 0);
      };
      bind(this.brainPosBuf, this.partA.pos, 3);
      bind(this.brainNormBuf, this.partA.norm, 3);
      bind(this.brainGyrBuf, this.partA.gyrus, 1);
      bind(this.brainRegBuf, this.partA.region, 1);
      bind(this.brainRandBuf, this.partA.rand, 3);
      bind(this.textPosBuf, this.partA.textPos, 3);

      const u = this.partU;
      gl.uniform2f(u.u_res, W, H);
      gl.uniform1f(u.u_time, elapsed);
      gl.uniform1f(u.u_yaw, yaw);
      gl.uniform1f(u.u_pitch, pitch);
      gl.uniform1f(u.u_camDist, camDist);
      gl.uniform1f(u.u_roadToText, 1.0);
      gl.uniform1f(u.u_textToBrain, 1.0);
      gl.uniform1f(u.u_wBrain, w[0]);
      gl.uniform1f(u.u_wVortex, w[1]);
      gl.uniform1f(u.u_wWaves, w[2]);
      gl.uniform1f(u.u_bandFilter, 0.0);
      gl.uniform1f(u.u_delta, 0.25);
      gl.uniform1f(u.u_theta, 0.25);
      gl.uniform1f(u.u_alpha, uAlpha);
      gl.uniform1f(u.u_beta, uBeta);
      gl.uniform1f(u.u_gamma, 0.20 + betaNorm * 0.45);
      gl.uniform1f(u.u_attention, uAtt);
      gl.uniform1f(u.u_load, uLoad);
      gl.uniform1f(u.u_pulse, uPulse);
      gl.uniform1f(u.u_synthetic, 0.0);

      gl.drawArrays(gl.POINTS, 0, this.brainCount);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }
    gl.disable(gl.DEPTH_TEST);

    if (!this._exportBuf || this._exportBuf.length !== W * H * 4) {
      this._exportBuf = new Uint8Array(W * H * 4);
    }
    gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, this._exportBuf);
    return this._exportBuf;
  }
}
