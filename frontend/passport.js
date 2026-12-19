/**
 * NeuroWay — Minimalist Museum-Grade Biometric Passport (SVG Print)
 * Editorial Swiss exhibition aesthetic on pure abyssal black (#04060A)
 * with bioluminescent ice-cyan & platinum-silver harmonic signature.
 */

export function buildNeuroPassportSVG(recData) {
  const s = recData.summary || {};
  const idInfo = recData.identity || {};
  const bands = s.mean_bands || { delta: 0.2, theta: 0.2, alpha: 0.3, beta: 0.2, gamma: 0.1 };
  const frames = recData.frames || [];

  const iaf = s.mean_iaf_hz || 10.0;
  const slope = s.mean_slope || -1.5;
  const conn = s.mean_connectivity || 0.55;
  const att = Math.round((s.mean_attention || 0.5) * 100);
  const load = Math.round((s.mean_cognitive_load || 0.4) * 100);
  const subject = idInfo.predicted_subject || recData.subject_id || "Unknown";
  const conf = Math.round((idInfo.confidence || 0.9) * 100);
  const isSynth = !!recData.is_synthetic;

  const stateMap = { rest: "Покой", relax: "Покой", focus: "Фокус", movie: "Просмотр", load: "Нагрузка" };
  const domState = stateMap[s.dominant_state] || "Покой";

  // Delicate multi-layered harmonic wave signature (unique to subject IAF & rhythms)
  const cx = 300;
  const cy = 330;
  const k1 = Math.max(3, Math.round(iaf * 0.65));
  const k2 = Math.max(4, Math.round(3 + bands.beta * 14));
  const rings = [];

  for (let l = 0; l < 5; l++) {
    const pts = [];
    const baseR = 72 + l * 26;
    const ampA = 16 + bands.alpha * 44;
    const ampB = 10 + bands.beta * 38;
    const phase = l * 0.48 + Math.abs(slope) * 0.65;

    for (let i = 0; i <= 360; i += 2) {
      const th = (i * Math.PI) / 180;
      const r =
        baseR +
        ampA * Math.cos(k1 * th + phase) * Math.sin(2 * th) +
        ampB * Math.sin(k2 * th - phase * 1.3);
      pts.push(`${(cx + r * Math.cos(th)).toFixed(1)},${(cy + r * Math.sin(th)).toFixed(1)}`);
    }

    const stroke =
      l === 0
        ? (isSynth ? "#A594FF" : "#64D2FF")
        : l === 1
        ? "#F3F5F8"
        : l === 2
        ? (isSynth ? "#E5A0FF" : "#8EDBFF")
        : "rgba(243,245,248,0.22)";
    rings.push(
      `<polygon points="${pts.join(" ")}" fill="none" stroke="${stroke}" stroke-width="${
        l === 1 ? 1.35 : 0.85
      }" opacity="${(0.92 - l * 0.14).toFixed(2)}" />`
    );
  }

  // Fine radial frequency hairlines
  const bandKeys = ["delta", "theta", "alpha", "beta", "gamma"];
  const bandCols = ["#527AF5", "#38D6B8", "#64D2FF", "#A594FF", "#F598CE"];
  const radials = [];
  for (let i = 0; i < 72; i++) {
    const ang = (i / 72) * Math.PI * 2 - Math.PI / 2;
    const bIdx = Math.floor((i / 72) * 5);
    const val = bands[bandKeys[bIdx]] || 0.15;
    const r0 = 196;
    const r1 = r0 + 8 + val * 36;
    radials.push(
      `<line x1="${(cx + r0 * Math.cos(ang)).toFixed(1)}" y1="${(cy + r0 * Math.sin(ang)).toFixed(
        1
      )}" x2="${(cx + r1 * Math.cos(ang)).toFixed(1)}" y2="${(cy + r1 * Math.sin(ang)).toFixed(
        1
      )}" stroke="${bandCols[bIdx]}" stroke-width="1.2" opacity="0.65" />`
    );
  }

  // Minimalist state waveform ribbon at bottom
  const barX = 48;
  const barW = 504;
  const barY = 678;
  const barH = 22;
  const stateCols = { relax: "#64D2FF", focus: "#F3F5F8", load: "#A594FF" };
  const ribbon = [];
  const step = Math.max(1, Math.floor(frames.length / 96));
  const sampled = frames.filter((_, idx) => idx % step === 0);
  const segW = barW / Math.max(1, sampled.length);
  sampled.forEach((f, idx) => {
    const c = stateCols[f.state] || "#7C879B";
    const h = Math.max(4, barH * (0.28 + (f.attention || 0.5) * 0.72));
    ribbon.push(
      `<rect x="${(barX + idx * segW).toFixed(1)}" y="${(barY + (barH - h) / 2).toFixed(1)}" width="${Math.max(
        1.2,
        segW - 1.2
      ).toFixed(1)}" height="${h.toFixed(1)}" fill="${c}" opacity="0.85" />`
    );
  });

  const code = `NW-${subject.replace(/[^A-Za-z0-9]/g, "").slice(-4).toUpperCase()}-${Math.round(iaf * 10)}`;

  return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 840" width="600" height="840">
  <defs>
    <radialGradient id="nwGlow" cx="50%" cy="39%" r="52%">
      <stop offset="0%" stop-color="${isSynth ? "#17112B" : "#0A1726"}" />
      <stop offset="100%" stop-color="#04060A" />
    </radialGradient>
  </defs>

  <rect width="600" height="840" fill="url(#nwGlow)" />
  <rect x="24" y="24" width="552" height="792" fill="none" stroke="rgba(243,245,248,0.12)" stroke-width="1" />

  <!-- Editorial Brand Header -->
  <text x="48" y="68" fill="#F3F5F8" font-family="Segoe UI, system-ui, sans-serif" font-size="22" font-weight="300" letter-spacing="-0.3">NeuroWay</text>
  <text x="552" y="66" text-anchor="end" fill="${isSynth ? "#A594FF" : "#64D2FF"}" font-family="Segoe UI, system-ui, sans-serif" font-size="12">${isSynth ? "Синтетический сон" : "Биометрический паспорт ЭЭГ"}</text>
  <line x1="48" y1="86" x2="552" y2="86" stroke="rgba(243,245,248,0.10)" />

  <!-- Subject Row -->
  <text x="48" y="120" fill="#7C879B" font-family="Segoe UI, system-ui, sans-serif" font-size="11">Субъект</text>
  <text x="48" y="146" fill="#F3F5F8" font-family="Segoe UI, system-ui, sans-serif" font-size="24" font-weight="300">${subject}</text>
  <text x="552" y="120" text-anchor="end" fill="#7C879B" font-family="Segoe UI, system-ui, sans-serif" font-size="11">Точность идентификации</text>
  <text x="552" y="146" text-anchor="end" fill="#64D2FF" font-family="Segoe UI, system-ui, sans-serif" font-size="22" font-weight="300">${conf}%</text>

  <!-- Central Generative Neuro-Signature -->
  <circle cx="${cx}" cy="${cy}" r="188" fill="none" stroke="rgba(243,245,248,0.06)" />
  <circle cx="${cx}" cy="${cy}" r="94" fill="none" stroke="rgba(243,245,248,0.05)" stroke-dasharray="2 6" />
  ${radials.join("\n  ")}
  ${rings.join("\n  ")}
  <circle cx="${cx}" cy="${cy}" r="3" fill="#F3F5F8" />

  <!-- Clean Telemetry Grid -->
  <line x1="48" y1="582" x2="552" y2="582" stroke="rgba(243,245,248,0.10)" />

  <text x="48" y="610" fill="#7C879B" font-family="Segoe UI, system-ui, sans-serif" font-size="11">Пик альфа (IAF)</text>
  <text x="48" y="636" fill="#F3F5F8" font-family="Segoe UI, system-ui, sans-serif" font-size="20" font-weight="300">${iaf.toFixed(2)} Гц</text>

  <text x="180" y="610" fill="#7C879B" font-family="Segoe UI, system-ui, sans-serif" font-size="11">Наклон 1/f</text>
  <text x="180" y="636" fill="#F3F5F8" font-family="Segoe UI, system-ui, sans-serif" font-size="20" font-weight="300">${slope.toFixed(2)}</text>

  <text x="312" y="610" fill="#7C879B" font-family="Segoe UI, system-ui, sans-serif" font-size="11">Внимание</text>
  <text x="312" y="636" fill="#64D2FF" font-family="Segoe UI, system-ui, sans-serif" font-size="20" font-weight="300">${att}%</text>

  <text x="444" y="610" fill="#7C879B" font-family="Segoe UI, system-ui, sans-serif" font-size="11">Связность</text>
  <text x="444" y="636" fill="#F3F5F8" font-family="Segoe UI, system-ui, sans-serif" font-size="20" font-weight="300">${Math.round(conn * 100)}%</text>

  <!-- State Timeline Ribbon -->
  ${ribbon.join("\n  ")}

  <!-- Minimal Footer -->
  <line x1="48" y1="726" x2="552" y2="726" stroke="rgba(243,245,248,0.10)" />
  <text x="48" y="756" fill="#7C879B" font-family="Segoe UI, system-ui, sans-serif" font-size="11">Состояние: ${domState} · Нагрузка: ${load}% · Alpha ${(bands.alpha * 100).toFixed(0)}% / Beta ${(bands.beta * 100).toFixed(0)}%</text>
  <text x="48" y="782" fill="#525D70" font-family="Segoe UI, system-ui, sans-serif" font-size="11">ГУАП × РЕГО · Санкт-Петербург, 2026</text>
  <text x="552" y="782" text-anchor="end" fill="#525D70" font-family="Segoe UI, system-ui, sans-serif" font-size="11">${code}</text>
</svg>`;
}
