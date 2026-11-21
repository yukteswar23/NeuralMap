// NeuralMap visual system (spec §2): a light and a dark research-instrument theme.
//   light  white field, black ink, MATLAB default colour order, MATLAB-style axes / box / grid
//   dark   near-black field, yellow ink, the MATLAB-dark categorical variant
// Continuous values always use viridis (same in both themes); categorical colours never carry
// continuous values. No glow / bloom anywhere.
//
// applyTheme(name) sets the CSS custom properties on <html>, remembers the choice in localStorage
// (`nm.theme`, try/catch: storage may be unavailable) and emits a `theme` event on `themeEvents`
// ({detail: tokens}). Node-safe: nothing touches the DOM at import time.

export const THEMES = {
  light: {
    name: 'light',
    bg: '#FFFFFF',
    panel: '#FAFAFA',
    ink: '#111111',
    ink2: '#5A5A5A',
    grid: '#E6E6E6',
    accent: '#0072BD',
    alert: '#A2142F',
    dead: '#B4B4B4',
    edge: '#111111',          // hairline edges on solid 3-D faces (MATLAB bar3 look)
    pulseFwd: '#111111',      // forward pulses (activation): ink
    pulseBwd: '#D95319',      // backward pulses (gradient)
    categorical: ['#0072BD', '#D95319', '#EDB120', '#7E2F8E', '#77AC30', '#4DBEEE', '#A2142F'],
  },
  dark: {
    name: 'dark',
    bg: '#0A0A0A',
    panel: '#100F0C',
    ink: '#F2C230',
    ink2: '#B89A3E',
    grid: '#2A2618',
    accent: '#FFE066',
    alert: '#FF5C7A',
    dead: '#4A4330',
    edge: '#0A0A0A',
    pulseFwd: '#F2C230',
    pulseBwd: '#7FE0FF',
    categorical: ['#4DA3FF', '#FF8A4D', '#FFD24D', '#C38BFF', '#A6E05C', '#7FE0FF', '#FF5C7A'],
  },
};

export const DEFAULT_THEME = 'light';
export const STORAGE_KEY = 'nm.theme';

/** UI typefaces (vendored): Instrument Sans for interface text, KaTeX (Computer Modern) for maths and
 *  axis / tick labels. */
export const UI_FONT = '"Instrument Sans", "Segoe UI", system-ui, sans-serif';
export const MATH_FONT = 'KaTeX_Main, "Latin Modern Roman", "Times New Roman", serif';
export const MATH_ITALIC_FONT = 'KaTeX_Math, "Latin Modern Math", "Times New Roman", serif';

// viridis (matplotlib), 16 evenly spaced samples; linear interpolation between them
export const VIRIDIS = ['#440154', '#481A6C', '#472F7D', '#414487', '#39568C', '#31688E', '#2A788E', '#23888E',
  '#1F988B', '#22A884', '#35B779', '#54C568', '#7AD151', '#A5DB36', '#D2E21B', '#FDE725'];
const hexRGB = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
const VIR = VIRIDIS.map(hexRGB);

/** viridis(t) -> [r, g, b] (0-255), t clamped to [0, 1], non-finite -> 0. */
export function viridis(t) {
  if (!Number.isFinite(t)) t = 0;
  t = t < 0 ? 0 : t > 1 ? 1 : t;
  const u = t * (VIR.length - 1);
  const i = Math.min(VIR.length - 2, Math.floor(u)), f = u - i;
  const a = VIR[i], b = VIR[i + 1];
  return [0, 1, 2].map((k) => Math.round(a[k] + (b[k] - a[k]) * f));
}
export const viridisCss = (t) => `rgb(${viridis(t).join(',')})`;
export const VIRIDIS_GRADIENT = `linear-gradient(90deg, ${VIRIDIS.map((c, i) => `${c} ${((i / (VIRIDIS.length - 1)) * 100).toFixed(2)}%`).join(', ')})`;

/** WCAG 2 relative luminance of a #RRGGBB colour. */
export function relLuminance(hex) {
  const lin = hexRGB(hex).map((v) => { const c = v / 255; return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; });
  return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
}

/** WCAG 2 contrast ratio (1 .. 21), symmetric. */
export function contrastRatio(a, b) {
  const la = relLuminance(a), lb = relLuminance(b);
  return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05);
}

/** '#RRGGBB' + alpha -> 'rgba(...)' (canvas strokes / fills with transparency). */
export function withAlpha(hex, a) {
  const [r, g, b] = hexRGB(hex);
  return `rgba(${r},${g},${b},${a})`;
}

export const themeEvents = new EventTarget();
let current = DEFAULT_THEME;

export const currentTheme = () => current;
export const tokens = () => THEMES[current];
export const nextTheme = () => (current === 'light' ? 'dark' : 'light');

/** Categorical colour of the i-th layer (tower order). `cycle` > 0 once the 7 colours repeat: views add a
 *  marker-shape cue so colour is never the only identifier. */
export function layerColor(i, name = current) {
  const pal = (THEMES[name] ?? THEMES[DEFAULT_THEME]).categorical;
  const k = Math.max(0, Math.floor(i) || 0);
  return { color: pal[k % pal.length], cycle: Math.floor(k / pal.length) };
}

/** Theme to start with: ?theme= (URL), else the remembered choice, else light. */
export function initialTheme(search = globalThis.location?.search ?? '') {
  const q = new URLSearchParams(search).get('theme');
  if (q && THEMES[q]) return q;
  try {
    const v = globalThis.localStorage?.getItem(STORAGE_KEY);
    if (v && THEMES[v]) return v;
  } catch { /* storage unavailable (private mode, sandbox): fall through */ }
  return DEFAULT_THEME;
}

export function applyTheme(name) {
  current = THEMES[name] ? name : DEFAULT_THEME;
  const t = THEMES[current];
  try { globalThis.localStorage?.setItem(STORAGE_KEY, current); } catch { /* not persisted */ }
  const root = globalThis.document?.documentElement;
  if (root) {
    const v = {
      '--bg': t.bg, '--panel': t.panel, '--ink': t.ink, '--ink-2': t.ink2, '--grid': t.grid, '--accent': t.accent,
      '--alert': t.alert, '--dead': t.dead, '--pulse-f': t.pulseFwd, '--pulse-b': t.pulseBwd, '--viridis': VIRIDIS_GRADIENT,
    };
    t.categorical.forEach((c, i) => { v[`--cat-${i}`] = c; });
    for (const [k, val] of Object.entries(v)) root.style.setProperty(k, val);
    root.dataset.theme = current;
    root.style.colorScheme = current;
  }
  themeEvents.dispatchEvent(new CustomEvent('theme', { detail: t }));
  return t;
}

/** fn(tokens) now and on every theme change. Returns an unsubscribe function. */
export function onTheme(fn) {
  const h = (e) => fn(e.detail);
  themeEvents.addEventListener('theme', h);
  fn(THEMES[current]);
  return () => themeEvents.removeEventListener('theme', h);
}
