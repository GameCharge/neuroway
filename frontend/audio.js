/**
 * NeuroArt — Clean, Musical 5-Instrument Generative Engine (Web Audio API)
 * Restores spacious, crystalline phrasing (zero muddy note pile-up) + adds
 * genuine Karplus-Strong physical string modeling for real Acoustic Guitar!
 *
 *   "handpan" — Ханг · стекло     (Default! Hypnotic resonant steel Handpan)
 *   "guitar"  — Гитара · струна   (True Karplus-Strong physical plucked string!)
 *   "harp"    — Арфа · эфир       (Glistening celestial harp + warm echo)
 *   "cosmos"  — Синт · космос     (Cinematic lush analog pad + resonant pluck)
 *   "piano"   — Рояль · felt      (Clean neoclassical Nils Frahm Felt Piano)
 */

function midiToFreq(m) {
  return 440 * Math.pow(2, (m - 69) / 12);
}

const PROGRESSIONS = {
  relax: [
    { bass: 45, arp: [45, 52, 57, 60, 64, 67], melody: [69, 71, 72, 74, 76, 79, 81] }, // Am9
    { bass: 41, arp: [41, 48, 53, 57, 60, 64], melody: [67, 69, 72, 74, 76, 77, 81] }, // Fmaj7
    { bass: 48, arp: [48, 55, 60, 62, 64, 67], melody: [67, 69, 71, 72, 74, 76, 79] }, // Cmaj9
    { bass: 43, arp: [43, 50, 55, 59, 62, 64], melody: [67, 69, 71, 74, 76, 79, 83] }, // G6
  ],
  focus: [
    { bass: 40, arp: [40, 47, 52, 54, 55, 59], melody: [67, 69, 71, 74, 76, 78, 79] }, // Em9
    { bass: 48, arp: [48, 55, 59, 60, 64, 67], melody: [67, 69, 71, 72, 76, 79, 81] }, // Cmaj7
    { bass: 43, arp: [43, 50, 54, 55, 59, 62], melody: [67, 69, 71, 74, 76, 78, 83] }, // Gmaj9
    { bass: 38, arp: [38, 45, 50, 52, 54, 57], melody: [66, 67, 69, 71, 74, 76, 78] }, // D6/9
  ],
  load: [
    { bass: 38, arp: [38, 45, 50, 52, 53, 57], melody: [65, 67, 69, 70, 72, 74, 77] }, // Dm9
    { bass: 46, arp: [46, 53, 57, 58, 62, 65], melody: [65, 67, 69, 70, 74, 77, 79] }, // Bbmaj7
    { bass: 43, arp: [43, 50, 53, 55, 58, 62], melody: [65, 67, 69, 70, 74, 77, 81] }, // Gm9
    { bass: 45, arp: [45, 52, 55, 57, 62, 64], melody: [64, 67, 69, 72, 74, 76, 79] }, // A7sus4
  ],
};

// Clean, musical broken-chord accompaniment (spacious, never muddy)
const LH_PATTERN = [0, 1, 2, 4, 3, 2, 5, 4];
const MELODY_MOTIFS = [
  [2, null, 3, 4, null, 3, 2, null],
  [4, null, 5, null, 4, 3, 2, null],
  [1, 2, 4, null, 3, null, 2, 1],
  [5, null, 4, 3, 2, null, 3, null],
];

export class NeuroAudioEngine {
  constructor() {
    this.ctx = null;
    this.isRunning = false;
    this.isMuted = false;
    this.instrument = "handpan";
    this.pulse = 0.0;
    this.nextBeatTime = 0;
    this.stepInBar = 0;
    this.barIndex = 0;
    this.motifIndex = 0;
    this.streamDest = null;
    this.tapBuffer = null;
    this.padVoices = [];
    this.ksCache = new Map(); // Cache Karplus-Strong physical guitar strings per MIDI note
    this.brain = { alpha: 0.35, beta: 0.25, theta: 0.2, attention: 0.5, load: 0.4, state: "relax" };
  }

  _padLevelFor(inst) {
    if (inst === "cosmos") return 0.22;
    if (inst === "handpan") return 0.055;
    return 0.04;
  }

  setInstrument(name) {
    this.instrument = name;
    if (this.ctx && this.isRunning && this.padGain) {
      this.padGain.gain.setTargetAtTime(this._padLevelFor(name), this.ctx.currentTime, 0.45);
    }
  }

  _createHallImpulse(ctx, seconds = 3.2, decay = 2.4) {
    const rate = ctx.sampleRate;
    const len = Math.floor(rate * seconds);
    const impulse = ctx.createBuffer(2, len, rate);
    for (let ch = 0; ch < 2; ch++) {
      const data = impulse.getChannelData(ch);
      for (let i = 0; i < len; i++) {
        const t = i / len;
        const env = i < rate * 0.018 ? (i / (rate * 0.018)) * 0.3 : Math.pow(1.0 - t, decay);
        data[i] = (Math.random() * 2 - 1) * env * 0.45;
      }
    }
    return impulse;
  }

  _createTapNoise(ctx) {
    const len = Math.floor(ctx.sampleRate * 0.02);
    const buf = ctx.createBuffer(1, len, ctx.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < len; i++) data[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / len, 3.2);
    return buf;
  }

  /**
   * True Karplus-Strong physical string simulation:
   * Simulates an actual plucked acoustic guitar string (waveguide delay + damping + body warmth).
   * Cached per MIDI note so playback is instant and zero-CPU!
   */
  _getKarplusStrongBuffer(midi) {
    if (this.ksCache.has(midi)) return this.ksCache.get(midi);
    const ctx = this.ctx;
    const sr = ctx.sampleRate;
    const freq = midiToFreq(midi);
    const dur = 2.6;
    const total = Math.floor(sr * dur);
    const period = Math.max(2, Math.round(sr / freq));

    const buf = ctx.createBuffer(1, total, sr);
    const out = buf.getChannelData(0);

    // Warm band-limited pluck excitation (filtered noise burst = realistic finger/pick pluck)
    const ring = new Float32Array(period);
    let prev = 0;
    for (let i = 0; i < period; i++) {
      const n = Math.random() * 2 - 1;
      prev = 0.65 * n + 0.35 * prev;
      ring[i] = prev;
    }

    // Physical string damping (higher strings decay slightly faster, like real nylon/steel guitar)
    const decay = midi > 64 ? 0.9945 : 0.9968;
    let ptr = 0;
    for (let i = 0; i < total; i++) {
      const nextPtr = (ptr + 1) % period;
      const sample = ring[ptr];
      out[i] = sample;
      // Classic Karplus-Strong 2-point lowpass string reflection
      ring[ptr] = decay * 0.5 * (sample + ring[nextPtr]);
      ptr = nextPtr;
    }

    // Smooth 4ms attack to prevent any click
    const attLen = Math.floor(sr * 0.004);
    for (let i = 0; i < attLen; i++) out[i] *= i / attLen;

    this.ksCache.set(midi, buf);
    return buf;
  }

  init() {
    if (this.ctx) return;
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    const ctx = new AudioCtx();
    this.ctx = ctx;
    this.tapBuffer = this._createTapNoise(ctx);

    this.masterGain = ctx.createGain();
    this.masterGain.gain.value = 0.48;

    const warmShelf = ctx.createBiquadFilter();
    warmShelf.type = "lowshelf";
    warmShelf.frequency.value = 220;
    warmShelf.gain.value = 2.8;

    const comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -14;
    comp.ratio.value = 3.2;

    this.streamDest = ctx.createMediaStreamDestination();
    this.masterGain.connect(warmShelf);
    warmShelf.connect(comp);
    comp.connect(ctx.destination);
    comp.connect(this.streamDest);

    this.reverb = ctx.createConvolver();
    this.reverb.buffer = this._createHallImpulse(ctx, 3.2, 2.4);
    this.reverbFilter = ctx.createBiquadFilter();
    this.reverbFilter.type = "lowpass";
    this.reverbFilter.frequency.value = 2600;
    this.reverbGain = ctx.createGain();
    this.reverbGain.gain.value = 0.50;
    this.reverb.connect(this.reverbFilter);
    this.reverbFilter.connect(this.reverbGain);
    this.reverbGain.connect(this.masterGain);

    this.delay = ctx.createDelay(1.0);
    this.delay.delayTime.value = 0.42;
    this.delayFeedback = ctx.createGain();
    this.delayFeedback.gain.value = 0.25;
    this.delayFilter = ctx.createBiquadFilter();
    this.delayFilter.type = "lowpass";
    this.delayFilter.frequency.value = 1500;
    this.delay.connect(this.delayFilter);
    this.delayFilter.connect(this.delayFeedback);
    this.delayFeedback.connect(this.delay);
    this.delayFilter.connect(this.reverb);

    this.padFilter = ctx.createBiquadFilter();
    this.padFilter.type = "lowpass";
    this.padFilter.frequency.value = 480;
    this.padFilter.Q.value = 1.2;
    this.padGain = ctx.createGain();
    this.padGain.gain.value = 0.0001;
    this.padFilter.connect(this.padGain);
    this.padGain.connect(this.masterGain);
    this.padGain.connect(this.reverb);

    const initFreqs = [110, 164.81, 220, 261.63];
    this.padVoices = initFreqs.map((f, idx) => {
      const o1 = ctx.createOscillator();
      const o2 = ctx.createOscillator();
      o1.type = idx === 0 ? "sawtooth" : "triangle";
      o2.type = "sawtooth";
      o1.frequency.value = f;
      o2.frequency.value = f * 1.004;
      const g = ctx.createGain();
      g.gain.value = idx === 0 ? 0.20 : 0.12;
      o1.connect(g); o2.connect(g); g.connect(this.padFilter);
      o1.start(); o2.start();
      return { o1, o2 };
    });
  }

  start() {
    this.init();
    if (this.ctx.state === "suspended") this.ctx.resume();
    this.isRunning = true;
    this.nextBeatTime = this.ctx.currentTime + 0.06;
    if (!this.isMuted) {
      this.padGain.gain.setTargetAtTime(this._padLevelFor(this.instrument), this.ctx.currentTime, 0.8);
    }
  }

  stop() {
    this.isRunning = false;
    if (this.ctx && this.padGain) {
      this.padGain.gain.setTargetAtTime(0.0001, this.ctx.currentTime, 0.35);
    }
  }

  setMuted(muted) {
    this.isMuted = muted;
    if (!this.ctx) return;
    this.masterGain.gain.setTargetAtTime(muted ? 0.0001 : 0.48, this.ctx.currentTime, 0.12);
  }

  updateBrainState(frame) {
    if (!frame) return;
    const b = frame.bands || {};
    this.brain.alpha = b.alpha || 0.3;
    this.brain.beta = b.beta || 0.2;
    this.brain.theta = b.theta || 0.2;
    this.brain.attention = frame.attention ?? 0.5;
    this.brain.load = frame.cognitive_load ?? 0.4;
    const stAlias = { rest: "relax", movie: "load" }[frame.state] || frame.state;
    this.brain.state = PROGRESSIONS[stAlias] ? stAlias : "relax";

    if (this.ctx && this.isRunning) {
      const now = this.ctx.currentTime;
      const cutoff = (this.instrument === "cosmos" ? 420 : 280) + this.brain.beta * 1700 + this.brain.attention * 800;
      this.padFilter.frequency.setTargetAtTime(Math.min(3000, cutoff), now, 0.35);
      this.reverbGain.gain.setTargetAtTime(0.42 + Math.min(0.30, this.brain.alpha * 0.8), now, 0.5);
    }
  }

  // 1. HANDPAN + GLASS (Clean, hypnotic, resonant)
  _playHandpan(time, midi, vel, dur, isHigh) {
    const ctx = this.ctx;
    const f0 = midiToFreq(midi);
    const out = ctx.createGain();
    out.gain.setValueAtTime(0.0001, time);
    out.gain.linearRampToValueAtTime(vel, time + 0.008);
    out.gain.exponentialRampToValueAtTime(0.0001, time + dur);

    const partials = isHigh
      ? [[1.0, 0.62, dur], [2.0, 0.24, dur * 0.65], [3.006, 0.14, dur * 0.38]]
      : [[1.0, 0.72, dur], [2.0, 0.26, dur * 0.55], [2.995, 0.12, dur * 0.30]];

    partials.forEach(([ratio, amp, dec]) => {
      const osc = ctx.createOscillator();
      osc.type = "sine";
      osc.frequency.setValueAtTime(f0 * ratio * 1.006, time);
      osc.frequency.exponentialRampToValueAtTime(f0 * ratio, time + 0.045);
      const g = ctx.createGain();
      g.gain.setValueAtTime(amp, time);
      g.gain.exponentialRampToValueAtTime(0.0001, time + dec);
      osc.connect(g); g.connect(out);
      osc.start(time); osc.stop(time + dec + 0.05);
    });

    if (this.tapBuffer) {
      const tap = ctx.createBufferSource();
      tap.buffer = this.tapBuffer;
      const bp = ctx.createBiquadFilter();
      bp.type = "bandpass"; bp.frequency.value = isHigh ? 1400 : 520; bp.Q.value = 1.6;
      const tg = ctx.createGain(); tg.gain.value = vel * 0.32;
      tap.connect(bp); bp.connect(tg); tg.connect(out);
      tap.start(time);
    }
    out.connect(this.masterGain); out.connect(this.reverb);
    if (isHigh) out.connect(this.delay);
  }

  // 2. REAL PHYSICAL ACOUSTIC GUITAR (Karplus-Strong plucked waveguide string!)
  _playGuitarKS(time, midi, vel, isHigh) {
    const ctx = this.ctx;
    const src = ctx.createBufferSource();
    src.buffer = this._getKarplusStrongBuffer(midi);

    // Acoustic guitar body warmth filter
    const body = ctx.createBiquadFilter();
    body.type = "peaking";
    body.frequency.value = 230;
    body.gain.value = 4.0;
    body.Q.value = 1.4;

    const tone = ctx.createBiquadFilter();
    tone.type = "lowpass";
    tone.frequency.value = isHigh ? 3600 : 2400;

    const g = ctx.createGain();
    g.gain.setValueAtTime(vel * 1.15, time);

    src.connect(body);
    body.connect(tone);
    tone.connect(g);
    g.connect(this.masterGain);
    g.connect(this.reverb);
    if (isHigh) g.connect(this.delay);

    src.start(time);
  }

  // 3. CELESTIAL HARP
  _playHarp(time, midi, vel, dur, isHigh) {
    const ctx = this.ctx;
    const f = midiToFreq(isHigh ? midi + 12 : midi);
    const osc1 = ctx.createOscillator();
    const osc2 = ctx.createOscillator();
    osc1.type = "triangle"; osc2.type = "sine";
    osc1.frequency.setValueAtTime(f, time);
    osc2.frequency.setValueAtTime(f * 2.0, time);

    const filt = ctx.createBiquadFilter();
    filt.type = "lowpass";
    filt.frequency.setValueAtTime(Math.min(5800, f * 5.0), time);
    filt.frequency.exponentialRampToValueAtTime(Math.max(400, f * 1.4), time + dur * 0.65);

    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, time);
    env.gain.linearRampToValueAtTime(vel * 0.85, time + 0.004);
    env.gain.exponentialRampToValueAtTime(vel * 0.22, time + 0.25);
    env.gain.exponentialRampToValueAtTime(0.0001, time + dur * 1.1);

    const g2 = ctx.createGain(); g2.gain.value = 0.20;
    osc1.connect(filt); osc2.connect(g2); g2.connect(filt);
    filt.connect(env);
    env.connect(this.masterGain); env.connect(this.reverb); env.connect(this.delay);
    osc1.start(time); osc2.start(time);
    osc1.stop(time + dur * 1.15); osc2.stop(time + dur * 1.15);
  }

  // 4. CINEMATIC ANALOG SYNTH (Hans Zimmer / Jon Hopkins)
  _playCosmos(time, midi, vel, dur, isHigh) {
    const ctx = this.ctx;
    const f = midiToFreq(midi);
    const osc1 = ctx.createOscillator();
    const osc2 = ctx.createOscillator();
    osc1.type = "sawtooth"; osc2.type = "triangle";
    osc1.frequency.setValueAtTime(f, time);
    osc2.frequency.setValueAtTime(f * 1.004, time);

    const filt = ctx.createBiquadFilter();
    filt.type = "lowpass"; filt.Q.value = 3.0;
    filt.frequency.setValueAtTime(Math.min(4800, (isHigh ? 2600 : 1150) + this.brain.beta * 1800), time);
    filt.frequency.exponentialRampToValueAtTime(220, time + dur * 0.75);

    const env = ctx.createGain();
    env.gain.setValueAtTime(0.0001, time);
    env.gain.linearRampToValueAtTime(vel * 0.68, time + (isHigh ? 0.025 : 0.08));
    env.gain.exponentialRampToValueAtTime(0.0001, time + dur);

    osc1.connect(filt); osc2.connect(filt); filt.connect(env);
    env.connect(this.masterGain); env.connect(this.reverb); env.connect(this.delay);
    osc1.start(time); osc2.start(time);
    osc1.stop(time + dur + 0.06); osc2.stop(time + dur + 0.06);
  }

  // 5. NEOCLASSICAL FELT PIANO
  _playPiano(time, midi, vel, dur, isHigh) {
    const ctx = this.ctx;
    const freq = midiToFreq(midi);
    const noteGain = ctx.createGain();
    const filter = ctx.createBiquadFilter();
    filter.type = "lowpass";
    filter.frequency.setValueAtTime(Math.min(4400, (isHigh ? 2000 : 1200) + this.brain.beta * 1300), time);
    filter.frequency.exponentialRampToValueAtTime(Math.max(240, freq * 1.35), time + dur * 0.72);

    const osc1 = ctx.createOscillator();
    const osc2 = ctx.createOscillator();
    osc1.type = "triangle"; osc2.type = "sine";
    osc1.frequency.setValueAtTime(freq, time);
    osc2.frequency.setValueAtTime(freq * 1.0014, time);
    osc1.connect(filter); osc2.connect(filter);

    noteGain.gain.setValueAtTime(0.0001, time);
    noteGain.gain.linearRampToValueAtTime(vel, time + 0.011);
    noteGain.gain.exponentialRampToValueAtTime(vel * 0.42, time + 0.35);
    noteGain.gain.exponentialRampToValueAtTime(0.0001, time + dur);

    filter.connect(noteGain);
    noteGain.connect(this.masterGain); noteGain.connect(this.reverb);
    if (isHigh) noteGain.connect(this.delay);
    osc1.start(time); osc2.start(time);
    osc1.stop(time + dur + 0.06); osc2.stop(time + dur + 0.06);
  }

  _playNote(time, midi, vel, dur, isHigh) {
    switch (this.instrument) {
      case "guitar":  return this._playGuitarKS(time, midi, vel, isHigh);
      case "harp":    return this._playHarp(time, midi, vel, dur, isHigh);
      case "cosmos":  return this._playCosmos(time, midi, vel, dur, isHigh);
      case "piano":   return this._playPiano(time, midi, vel, dur, isHigh);
      default:        return this._playHandpan(time, midi, vel, dur, isHigh);
    }
  }

  tick() {
    this.pulse *= 0.90;
    if (!this.ctx || !this.isRunning || this.isMuted) return this.pulse;

    const now = this.ctx.currentTime;
    if (now >= this.nextBeatTime) {
      const prog = PROGRESSIONS[this.brain.state] || PROGRESSIONS.relax;
      const bar = prog[this.barIndex % prog.length];
      const rubato = (Math.random() - 0.5) * 0.014;
      const t = Math.max(now, this.nextBeatTime + rubato);

      if (this.stepInBar === 0) {
        const padMidis = [bar.bass, bar.arp[1], bar.arp[2], bar.arp[4]];
        this.padVoices.forEach((v, i) => {
          const f = midiToFreq(padMidis[i] || bar.bass);
          v.o1.frequency.setTargetAtTime(f, t, 0.7);
          v.o2.frequency.setTargetAtTime(f * 1.004, t, 0.7);
        });
        this._playNote(t, bar.bass, 0.24, 3.4, false);
        this.pulse = Math.max(this.pulse, 0.75);
      }

      // Clean, musical spacing (lets each note ring clearly without turning into mud)
      const playLH = this.brain.state !== "relax" || this.stepInBar % 2 === 0 || this.stepInBar === 3 || this.stepInBar === 5;
      if (playLH) {
        const arpIdx = LH_PATTERN[this.stepInBar % LH_PATTERN.length];
        this._playNote(t, bar.arp[arpIdx % bar.arp.length], 0.13 + Math.min(0.07, this.brain.alpha * 0.13), 2.5, false);
        this.pulse = Math.max(this.pulse, 0.38);
      }

      const motif = MELODY_MOTIFS[this.motifIndex % MELODY_MOTIFS.length];
      const deg = motif[this.stepInBar % motif.length];
      if (deg !== null) {
        const attShift = this.brain.attention > 0.68 ? 1 : (this.brain.attention < 0.32 ? -1 : 0);
        const mIdx = Math.max(0, Math.min(bar.melody.length - 1, deg + attShift));
        const rhMidi = bar.melody[mIdx];
        const rhVel = 0.20 + Math.min(0.14, this.brain.attention * 0.14 + this.brain.beta * 0.10);
        this._playNote(t + 0.008, rhMidi, rhVel, 3.0, true);
        this.pulse = Math.min(1.0, 0.68 + this.brain.beta * 0.46);
      }

      this.stepInBar++;
      if (this.stepInBar >= 8) {
        this.stepInBar = 0;
        this.barIndex = (this.barIndex + 1) % prog.length;
        if (this.barIndex === 0) this.motifIndex = (this.motifIndex + 1) % MELODY_MOTIFS.length;
      }

      const eighthSec = Math.max(0.25, 0.43 - this.brain.beta * 0.21 - this.brain.load * 0.09);
      this.nextBeatTime = now + eighthSec;
    }

    return this.pulse;
  }

  getAudioStream() {
    this.init();
    return this.streamDest ? this.streamDest.stream : null;
  }
}
