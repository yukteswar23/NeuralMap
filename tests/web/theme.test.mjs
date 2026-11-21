// node --test tests/web/theme.test.mjs — theme tokens (spec §2), contrast, viridis, persistence, maths labels.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { THEMES, VIRIDIS, viridis, contrastRatio, relLuminance, layerColor, applyTheme, currentTheme,
  tokens, themeEvents, STORAGE_KEY, nextTheme } from '../../neuralmap/web/src/theme.js';
import { parseMath, rampRGB } from '../../neuralmap/web/src/charts.js';

test('theme tokens are exactly the spec values', () => {
  const L = THEMES.light, D = THEMES.dark;
  assert.equal(L.bg, '#FFFFFF'); assert.equal(D.bg, '#0A0A0A');
  assert.equal(L.ink, '#111111'); assert.equal(D.ink, '#F2C230');
  assert.equal(L.ink2, '#5A5A5A'); assert.equal(D.ink2, '#B89A3E');
  assert.equal(L.grid, '#E6E6E6'); assert.equal(D.grid, '#2A2618');
  assert.equal(L.accent, '#0072BD'); assert.equal(D.accent, '#FFE066');
  assert.deepEqual(L.categorical, ['#0072BD', '#D95319', '#EDB120', '#7E2F8E', '#77AC30', '#4DBEEE', '#A2142F']);
  assert.deepEqual(D.categorical, ['#4DA3FF', '#FF8A4D', '#FFD24D', '#C38BFF', '#A6E05C', '#7FE0FF', '#FF5C7A']);
  assert.deepEqual(Object.keys(THEMES).sort(), ['dark', 'light']);
  // both themes carry the same token set
  assert.deepEqual(Object.keys(L).sort(), Object.keys(D).sort());
});

test('contrast ratio follows WCAG 2 and text meets AA (>= 4.5) in both themes', () => {
  assert.ok(Math.abs(contrastRatio('#FFFFFF', '#000000') - 21) < 1e-9);
  assert.ok(Math.abs(contrastRatio('#777777', '#777777') - 1) < 1e-9);
  assert.equal(contrastRatio('#111111', '#FFFFFF'), contrastRatio('#FFFFFF', '#111111'));
  assert.ok(Math.abs(relLuminance('#FFFFFF') - 1) < 1e-12 && relLuminance('#000000') === 0);
  for (const t of Object.values(THEMES)) {
    for (const k of ['ink', 'ink2', 'accent', 'alert']) {
      assert.ok(contrastRatio(t[k], t.bg) >= 4.5, `${t.name} ${k} ${t[k]} on ${t.bg}: ${contrastRatio(t[k], t.bg).toFixed(2)}`);
    }
  }
  // spec: yellow ink on near-black is about 11:1
  assert.ok(Math.abs(contrastRatio('#F2C230', '#0A0A0A') - 11) < 1);
});

test('viridis endpoints, monotone luminance, clamping', () => {
  assert.deepEqual(viridis(0), [0x44, 0x01, 0x54]);
  assert.deepEqual(viridis(1), [0xfd, 0xe7, 0x25]);
  assert.deepEqual(viridis(-1), viridis(0));
  assert.deepEqual(viridis(NaN), viridis(0));
  assert.deepEqual(viridis(2), viridis(1));
  assert.equal(VIRIDIS.length, 16);
  let prev = -1;
  for (let i = 0; i <= 200; i++) {
    const [r, g, b] = viridis(i / 200);
    const l = relLuminance(`#${[r, g, b].map((v) => v.toString(16).padStart(2, '0')).join('')}`);
    assert.ok(l >= prev - 1e-9, `luminance drops at ${i / 200}`);
    prev = l;
  }
  // charts share the same continuous map
  assert.deepEqual(rampRGB(0.37), viridis(0.37));
});

test('layer colours cycle the categorical palette and flag the cycle for a marker cue', () => {
  assert.deepEqual(layerColor(0, 'light'), { color: '#0072BD', cycle: 0 });
  assert.deepEqual(layerColor(6, 'dark'), { color: '#FF5C7A', cycle: 0 });
  assert.deepEqual(layerColor(7, 'light'), { color: '#0072BD', cycle: 1 });
  assert.deepEqual(layerColor(15, 'dark'), { color: '#FF8A4D', cycle: 2 });
});

test('applyTheme persists under nm.theme, emits a theme event and survives a throwing storage', () => {
  const mem = new Map();
  globalThis.localStorage = { getItem: (k) => mem.get(k) ?? null, setItem: (k, v) => mem.set(k, String(v)) };
  const seen = [];
  const fn = (e) => seen.push(e.detail.name);
  themeEvents.addEventListener('theme', fn);
  applyTheme('dark');
  assert.equal(STORAGE_KEY, 'nm.theme');
  assert.equal(mem.get('nm.theme'), 'dark');
  assert.equal(currentTheme(), 'dark');
  assert.equal(tokens().ink, '#F2C230');
  assert.equal(nextTheme(), 'light');
  applyTheme('nonsense');                       // unknown names fall back to the default (light)
  assert.equal(currentTheme(), 'light');
  globalThis.localStorage = { getItem: () => { throw new Error('denied'); }, setItem: () => { throw new Error('denied'); } };
  applyTheme('dark');                           // storage failure never breaks theming
  assert.equal(currentTheme(), 'dark');
  themeEvents.removeEventListener('theme', fn);
  assert.deepEqual(seen, ['dark', 'light', 'dark']);
  delete globalThis.localStorage;
});

test('parseMath splits text and $maths$ into styled runs', () => {
  assert.deepEqual(parseMath('training step'), [{ t: 'training step', f: 'main', s: 0 }]);
  assert.deepEqual(parseMath('$\\|\\nabla W\\|_2$'), [
    { t: '‖∇', f: 'main', s: 0 }, { t: 'W', f: 'math', s: 0 }, { t: '‖', f: 'main', s: 0 }, { t: '2', f: 'main', s: -1 }]);
  assert.deepEqual(parseMath('mean $|a|$'), [
    { t: 'mean |', f: 'main', s: 0 }, { t: 'a', f: 'math', s: 0 }, { t: '|', f: 'main', s: 0 }]);     // same-style runs merge
  assert.deepEqual(parseMath('$10^{-4}$'), [{ t: '10', f: 'main', s: 0 }, { t: '−4', f: 'main', s: 1 }]);
  assert.deepEqual(parseMath('$\\log_{10}(1+n)$'), [
    { t: 'log', f: 'main', s: 0 }, { t: '10', f: 'main', s: -1 }, { t: '(1+', f: 'main', s: 0 }, { t: 'n', f: 'math', s: 0 }, { t: ')', f: 'main', s: 0 }]);
  assert.deepEqual(parseMath('-0.5'), [{ t: '−0.5', f: 'main', s: 0 }]);     // true minus sign
});

test('texHtml escapes text and typesets maths only through KaTeX', async () => {
  const { texHtml } = await import('../../neuralmap/web/src/charts.js');
  assert.equal(texHtml('a < b'), 'a &lt; b');
  assert.equal(texHtml('mean $|a|$'), 'mean |a|');                  // no KaTeX loaded: escaped source
  globalThis.katex = { renderToString: (s) => `<k>${s}</k>` };
  assert.equal(texHtml('mean $|a|$ <x>'), 'mean <k>|a|</k> &lt;x&gt;');
  delete globalThis.katex;
});
