import { annotationRow } from './imagepanel.js';

export async function mountAskPanel(root, atlas, store, client) {
  if (client.isStatic || !client.token) return null;
  root.classList.add('ask-panel', 'on');
  root.innerHTML = `<header><b>Ask NeuralMap</b><button type="button" class="ask-toggle">Open</button></header>
    <div class="ask-body"><form><textarea rows="3" placeholder="What changed in this run?"></textarea><button>Ask</button></form>
    <div class="ask-status"></div><article class="ask-answer"></article><details><summary>Tool calls</summary><ol class="ask-tools"></ol></details>
    <section><h3>Annotations</h3><div class="ask-annotations"></div></section></div>`;
  const body = root.querySelector('.ask-body'), answer = root.querySelector('.ask-answer'), status = root.querySelector('.ask-status'), tools = root.querySelector('.ask-tools'), anns = root.querySelector('.ask-annotations');
  root.querySelector('.ask-toggle').onclick = () => { root.classList.toggle('expanded'); root.querySelector('.ask-toggle').textContent = root.classList.contains('expanded') ? 'Close' : 'Open'; };
  let annotations = [];
  const renderAnnotations = () => {
    anns.innerHTML = '';
    for (const a of annotations) {
      const b = document.createElement('button'); b.type = 'button'; b.className = `annotation ${a.author}`; b.textContent = `${a.author}: ${a.text}`;
      b.title = `${a.evidence?.length ?? 0} evidence item(s)`;
      b.onclick = () => { if (a.target?.neuron) store.selectNeuron(a.target.neuron); };
      anns.appendChild(b);
    }
    const f = atlas.view?.frame; if (f) atlas.setHighlights(annotations.map((a) => annotationRow(a, f)).filter((i) => i >= 0));
  };
  annotations = await client.annotations().catch(() => []); renderAnnotations();
  root.querySelector('form').onsubmit = async (e) => {
    e.preventDefault(); const question = e.currentTarget.querySelector('textarea').value.trim(); if (!question) return;
    const submit = e.currentTarget.querySelector('button'); submit.disabled = true; status.textContent = 'Inspecting the run…'; answer.textContent = ''; tools.innerHTML = '';
    try {
      const result = await client.ask(question); answer.textContent = result.answer || (result.refusal ? 'The request was refused.' : 'No answer returned.');
      for (const call of result.tool_calls ?? []) { const li = document.createElement('li'); li.textContent = `${call.name} ${JSON.stringify(call.args ?? {})}`; tools.appendChild(li); }
      annotations = [...annotations, ...(result.annotations ?? [])]; renderAnnotations(); status.textContent = '';
    } catch (err) { status.textContent = String(err.message ?? err); }
    finally { submit.disabled = false; }
  };
  atlas.on('view', renderAnnotations);
  return { get annotations() { return annotations; } };
}
