/* Financial Document Intelligence RAG - chat UI logic */

const chatEl = document.getElementById('chat');
const formEl = document.getElementById('ask-form');
const inputEl = document.getElementById('question');
const sendEl = document.getElementById('send');

let busy = false;

/* ----------------------------------------------------------- bootstrap */
async function boot() {
  try {
    const health = await fetch('/api/health').then(r => r.json());
    const badge = document.getElementById('health-badge');
    if (health.ready) {
      badge.className = 'mt-3 text-xs px-2 py-1 rounded bg-emerald-900 text-emerald-300 inline-block';
      badge.innerHTML = `<i class="fas fa-check-circle"></i> ${health.model}`;
    } else {
      badge.className = 'mt-3 text-xs px-2 py-1 rounded bg-red-900 text-red-300 inline-block';
      badge.innerHTML = `<i class="fas fa-triangle-exclamation"></i> not ready`;
      badge.title = health.llm_detail || '';
    }

    // Where the dense vectors live - worth surfacing, since a Pinecone-backed
    // run looks identical in the UI but is hitting a remote index.
    const storeEl = document.getElementById('store-badge');
    if (storeEl) {
      const remote = health.vector_store === 'pinecone';
      storeEl.className = 'mt-2 text-xs px-2 py-1 rounded inline-block '
        + (remote ? 'bg-indigo-900 text-indigo-300' : 'bg-slate-700 text-slate-300');
      storeEl.innerHTML =
        `<i class="fas fa-${remote ? 'cloud' : 'hard-drive'}"></i> `
        + `${health.vector_store} (dense) + BM25 (local)`;
      storeEl.title = JSON.stringify(health.store_detail || {});
    }
  } catch (_) { /* banner is non-critical */ }

  try {
    const corpus = await fetch('/api/corpus').then(r => r.json());
    document.getElementById('corpus-list').innerHTML = corpus.documents.map(d => `
      <a href="${d.url}" target="_blank" rel="noopener"
         class="block bg-slate-800 hover:bg-slate-700 rounded px-3 py-2 transition">
        <div class="font-semibold text-emerald-400">${d.ticker}
          <span class="text-slate-400 font-normal">FY${d.fiscal_year}</span></div>
        <div class="text-xs text-slate-400 truncate">${d.company}</div>
        <div class="text-xs text-slate-500">filed ${d.filed}</div>
      </a>`).join('');

    const sem = corpus.chunking.semantic || {};
    const fix = corpus.chunking.fixed || {};
    document.getElementById('chunk-stats').innerHTML =
      `<div><span class="text-slate-300">semantic:</span> ${sem.n_chunks} chunks ·
        avg ${sem.avg_tokens} tok · ${sem.n_table_chunks} tables</div>
       <div><span class="text-slate-300">fixed:</span> ${fix.n_chunks} chunks ·
        avg ${fix.avg_tokens} tok · ${fix.n_table_chunks} tables</div>`;

    document.getElementById('stat-docs').textContent = corpus.documents.length;
    document.getElementById('stat-chunks').textContent = sem.n_chunks ?? '–';
    document.getElementById('stat-tables').textContent = sem.n_table_chunks ?? '–';
  } catch (_) { /* ignore */ }

  try {
    const qs = await fetch('/api/questions').then(r => r.json());
    document.getElementById('sample-questions').innerHTML = qs.questions.map(q => `
      <button class="sample-q" data-q="${escapeAttr(q.question)}">
        <span class="cat-badge cat-${q.category}">${q.category.replace('_', ' ')}</span>
        ${escapeHtml(q.question)}
      </button>`).join('');
    document.querySelectorAll('.sample-q').forEach(btn => {
      btn.addEventListener('click', () => {
        inputEl.value = btn.dataset.q;
        formEl.requestSubmit();
      });
    });
  } catch (_) { /* ignore */ }
}

/* --------------------------------------------------------------- utils */
function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function escapeAttr(s) { return escapeHtml(s).replace(/\n/g, ' '); }

/** Minimal markdown: bold, inline code, pipe tables, citation chips. */
function renderAnswer(text, nCitations) {
  const lines = text.split('\n');
  const out = [];
  let tbl = [];

  const flushTable = () => {
    if (tbl.length < 2) { tbl.forEach(l => out.push(`<p>${inline(l)}</p>`)); tbl = []; return; }
    const rows = tbl.filter(l => !/^\s*\|?[\s:\-|]+\|?\s*$/.test(l))
      .map(l => l.replace(/^\||\|$/g, '').split('|').map(c => c.trim()));
    const [head, ...body] = rows;
    out.push(`<table><thead><tr>${head.map(h => `<th>${inline(h)}</th>`).join('')}</tr></thead>` +
      `<tbody>${body.map(r => `<tr>${r.map(c => `<td>${inline(c)}</td>`).join('')}</tr>`).join('')}</tbody></table>`);
    tbl = [];
  };

  const inline = (s) => escapeHtml(s)
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/`(.+?)`/g, '<code class="bg-slate-100 px-1 rounded">$1</code>')
    .replace(/\[(\d+)\]/g, (m, n) =>
      (+n >= 1 && +n <= nCitations)
        ? `<a class="cite-chip" href="#cite-${n}">${n}</a>` : m);

  for (const line of lines) {
    if (line.includes('|') && line.split('|').length > 2) { tbl.push(line); continue; }
    if (tbl.length) flushTable();
    if (!line.trim()) continue;
    if (/^\s*[-*]\s+/.test(line)) out.push(`<li>${inline(line.replace(/^\s*[-*]\s+/, ''))}</li>`);
    else out.push(`<p class="mb-2">${inline(line)}</p>`);
  }
  if (tbl.length) flushTable();
  return out.join('');
}

function bubble(html, cls = '') {
  const el = document.createElement('article');
  el.className = `max-w-3xl mx-auto ${cls}`;
  el.innerHTML = html;
  chatEl.appendChild(el);
  chatEl.scrollTop = chatEl.scrollHeight;
  return el;
}

/* ------------------------------------------------------------ rendering */
function renderResult(res) {
  const v = res.verification || {};
  const refused = res.refused;
  const faith = v.faithfulness;

  const badges = [];
  badges.push(`<span class="px-2 py-0.5 rounded bg-slate-100 border border-slate-300">
      <i class="fas fa-layer-group"></i> ${res.settings.strategy}</span>`);
  badges.push(`<span class="px-2 py-0.5 rounded bg-slate-100 border border-slate-300">
      <i class="fas fa-magnifying-glass"></i> ${res.settings.mode}${res.settings.rerank ? ' + rerank' : ''}</span>`);
  badges.push(`<span class="px-2 py-0.5 rounded bg-slate-100 border border-slate-300">
      <i class="fas fa-clock"></i> ${res.latency_s}s</span>`);
  if (!refused && faith !== undefined) {
    const good = faith >= 0.8;
    badges.push(`<span class="px-2 py-0.5 rounded ${good
      ? 'bg-emerald-100 text-emerald-800 border border-emerald-300'
      : 'bg-amber-100 text-amber-800 border border-amber-300'}">
      <i class="fas fa-shield-halved"></i> faithfulness ${faith.toFixed(2)}</span>`);
  }
  if (refused) {
    badges.push(`<span class="px-2 py-0.5 rounded bg-red-100 text-red-800 border border-red-300">
      <i class="fas fa-hand"></i> refused</span>`);
  }

  const citeHtml = (res.citations || []).map(c => `
    <div id="cite-${c.n}" class="passage-card is-cited bg-slate-50 rounded p-3 mb-2">
      <div class="flex items-center justify-between text-xs mb-1">
        <span class="font-semibold text-emerald-700">[${c.n}] ${escapeHtml(c.citation)}</span>
        <span class="text-slate-500">
          ${c.kind === 'table' ? '<i class="fas fa-table"></i> table' : '<i class="fas fa-align-left"></i> text'}
          · relevance ${c.score ?? '–'}/10
        </span>
      </div>
      <pre>${escapeHtml(c.excerpt)}${c.excerpt.length >= 700 ? '…' : ''}</pre>
      <a href="${c.url}" target="_blank" rel="noopener"
         class="text-xs text-emerald-700 hover:underline mt-1 inline-block">
        <i class="fas fa-external-link"></i> open filing on SEC.gov</a>
    </div>`).join('');

  const retrHtml = (res.retrieved || []).map(r => `
    <div class="passage-card bg-white rounded p-2 mb-1.5">
      <div class="text-xs flex justify-between">
        <span class="font-medium">${escapeHtml(r.citation)}</span>
        <span class="text-slate-500">
          ${r.kind} · rrf ${r.fused_score}
          ${r.rerank_score !== null ? ` · rerank ${r.rerank_score}/10` : ''}
          ${r.dense_rank !== null ? ` · d#${r.dense_rank + 1}` : ''}
          ${r.sparse_rank !== null ? ` · s#${r.sparse_rank + 1}` : ''}
        </span>
      </div>
    </div>`).join('');

  const warn = [];
  if (v.figures_not_in_context?.length) {
    warn.push(`<div class="bg-red-50 border border-red-200 rounded p-2 text-xs text-red-800 mb-2">
      <strong><i class="fas fa-triangle-exclamation"></i> Figures not found in the cited passages:</strong>
      <ul class="list-disc ml-4 mt-1">${v.figures_not_in_context.map(f => `<li>${escapeHtml(f)}</li>`).join('')}</ul>
    </div>`);
  }
  if (v.derived_figures?.length) {
    warn.push(`<div class="bg-amber-50 border border-amber-200 rounded p-2 text-xs text-amber-800 mb-2">
      <strong><i class="fas fa-calculator"></i> Derived (computed from cited figures, not quoted):</strong>
      <ul class="list-disc ml-4 mt-1">${v.derived_figures.map(f => `<li>${escapeHtml(f)}</li>`).join('')}</ul>
    </div>`);
  }

  return `
    <div class="bg-white rounded-xl shadow-sm border ${refused ? 'border-red-200' : 'border-slate-200'} overflow-hidden">
      <div class="p-5">
        <div class="flex flex-wrap gap-1.5 text-xs mb-3">${badges.join('')}</div>
        <div class="answer-body text-sm">${renderAnswer(res.answer, (res.citations || []).length)}</div>
      </div>

      ${warn.length ? `<div class="px-5 pb-1">${warn.join('')}</div>` : ''}

      ${citeHtml ? `<div class="px-5 pb-4">
        <h4 class="text-xs font-semibold uppercase tracking-wide text-slate-500 mb-2">
          Sources (${res.citations.length})</h4>${citeHtml}</div>` : ''}

      <details class="border-t border-slate-200 bg-slate-50">
        <summary class="px-5 py-2.5 text-xs font-medium text-slate-600 cursor-pointer hover:bg-slate-100">
          <i class="fas fa-code-branch"></i> Pipeline trace &amp; all ${(res.retrieved || []).length} retrieved passages
        </summary>
        <div class="px-5 pb-4">
          <div class="text-xs font-mono bg-slate-900 text-emerald-300 rounded p-3 mb-3 overflow-x-auto">
            ${(res.trace || []).map(t => `<div>→ ${escapeHtml(t)}</div>`).join('')}
          </div>
          <div class="text-xs text-slate-600 mb-2">
            <strong>Router:</strong> intent=<code>${res.route?.intent}</code>,
            companies=<code>${JSON.stringify(res.route?.companies)}</code>,
            subqueries=<code>${JSON.stringify(res.route?.subqueries)}</code>
          </div>
          ${retrHtml}
        </div>
      </details>
    </div>`;
}

/* ----------------------------------------------------------------- ask */
formEl.addEventListener('submit', async (e) => {
  e.preventDefault();
  const q = inputEl.value.trim();
  if (!q || busy) return;

  busy = true;
  sendEl.disabled = true;
  inputEl.value = '';

  bubble(`<div class="bg-emerald-600 text-white rounded-xl px-4 py-2.5 text-sm ml-auto max-w-xl shadow-sm">
            ${escapeHtml(q)}</div>`, 'flex');

  const pending = bubble(`<div class="bg-white rounded-xl p-4 border border-slate-200 text-sm text-slate-500 flex items-center gap-2">
      <span class="spinner"></span> routing → retrieving → reranking → generating → verifying…</div>`);

  try {
    const res = await fetch('/api/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question: q,
        strategy: document.getElementById('strategy').value,
        mode: document.getElementById('mode').value,
        rerank: document.getElementById('rerank').checked,
      }),
    }).then(r => r.json());

    pending.innerHTML = res.error
      ? `<div class="bg-red-50 border border-red-200 rounded-xl p-4 text-sm text-red-800">
           <strong>Error:</strong> ${escapeHtml(res.error)}</div>`
      : renderResult(res);
  } catch (err) {
    pending.innerHTML = `<div class="bg-red-50 border border-red-200 rounded-xl p-4 text-sm text-red-800">
      <strong>Request failed:</strong> ${escapeHtml(err.message)}</div>`;
  } finally {
    busy = false;
    sendEl.disabled = false;
    chatEl.scrollTop = chatEl.scrollHeight;
    inputEl.focus();
  }
});

boot();
