'use strict';
(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const LS_KEY = 'credoZoo.v1';
  const VIEWS = ['orig', 'stretch', 'log', 'neg'];
  const VIEW_KEYS = { q: 'orig', w: 'stretch', e: 'log', r: 'neg' };
  const TAG_KEYS = { 6: 'ui_frame', 7: 'bright_bg', 8: 'very_faint', 9: 'multi_track' };
  const KEYS_4 = { 1: 'dots', 2: 'tracks', 3: 'worms', 4: 'artefacts', 5: 'uncertain', ' ': 'uncertain' };
  const KEYS_BIN = { a: 'artefacts', ArrowLeft: 'artefacts', s: 'signal', ArrowRight: 'signal', ' ': 'uncertain', 5: 'uncertain' };
  const LABELS = {
    dots: { t: 'Dot', c: 'var(--c-dots)' }, tracks: { t: 'Track', c: 'var(--c-tracks)' },
    worms: { t: 'Worm', c: 'var(--c-worms)' }, artefacts: { t: 'Artefakt', c: 'var(--c-artefacts)' },
    signal: { t: 'Sygnał (bin.)', c: 'var(--c-signal)' }, uncertain: { t: 'Niepewny', c: 'var(--c-uncertain)' },
  };
  const PRED_TITLES = { artefacts: 'Artefakt', dots: 'Dot', tracks: 'Track', worms: 'Worm' };
  const QUEUE_TARGET = 5;
  const NAME_RE = /^[\p{L}\p{N}_.\- ]{1,40}$/u;

  const state = {
    config: null, source: '', folder: '', regime: 'all', year: '', order: 'random', seed: '', annotator: '',
    task: '4class', view: 'orig', hideFrame: false, audit: false, statsScope: 'filter', statsWho: 'me',
    queue: [], current: null, lastNext: null, tags: new Set(), aiRevealed: false, busy: false,
    recent: [], loadToken: 0, examplesSeed: 0, session: Math.random().toString(36).slice(2, 10),
  };
  let readyResolve;
  const ready = new Promise((r) => { readyResolve = r; });

  const fmtInt = (n) => (n == null ? '–' : n.toLocaleString('pl-PL'));
  const pct = (x, d = 1) => (x == null ? '–' : `${(100 * x).toFixed(d).replace('.', ',')}%`);
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const effectiveSeed = () => state.seed.trim() || state.annotator || 'credo';
  const imgUrl = (id, view = state.view, hide = state.hideFrame) =>
    `/api/image?id=${encodeURIComponent(id)}&view=${view}&hide_frame=${hide ? 1 : 0}`;

  async function api(path, params = {}) {
    const url = new URL(path, location.origin);
    for (const [k, v] of Object.entries(params)) {
      if (Array.isArray(v)) v.forEach((x) => url.searchParams.append(k, x));
      else if (v !== undefined && v !== null && v !== '') url.searchParams.set(k, v);
    }
    const r = await fetch(url, { cache: 'no-store' });
    const j = await r.json().catch(() => ({ ok: false, error: `HTTP ${r.status}` }));
    if (!r.ok) throw new Error(j.error || `HTTP ${r.status}`);
    return j;
  }
  async function post(path, body) {
    const r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const j = await r.json().catch(() => ({ ok: false, error: `HTTP ${r.status}` }));
    if (!r.ok || j.ok === false) throw new Error(j.error || `HTTP ${r.status}`);
    return j;
  }

  let toastTimer;
  function toast(msg, kind = 'info', ms = 2600) {
    const t = $('#toast');
    t.textContent = msg;
    t.className = `toast show ${kind}`;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { t.className = 'toast'; }, ms);
  }

  function save() {
    const keep = ['source', 'folder', 'regime', 'year', 'order', 'seed', 'annotator', 'task', 'view', 'hideFrame', 'audit', 'statsScope', 'statsWho'];
    try { localStorage.setItem(LS_KEY, JSON.stringify(Object.fromEntries(keep.map((k) => [k, state[k]])))); } catch (e) {}
  }
  function load() {
    let s = {};
    try { s = JSON.parse(localStorage.getItem(LS_KEY) || '{}') || {}; } catch (e) { s = {}; }
    for (const k of Object.keys(s)) if (k in state && typeof s[k] === typeof state[k]) state[k] = s[k];
    const u = new URLSearchParams(location.search);
    if (u.get('annotator') !== null) state.annotator = cleanName(u.get('annotator'));
    if (u.get('source') && u.get('source') !== state.source) { state.source = u.get('source'); state.folder = ''; state.regime = 'all'; state.year = ''; }
    for (const k of ['folder', 'regime', 'year', 'view', 'order', 'seed', 'task']) if (u.get(k) !== null) state[k] = u.get(k);
    if (!VIEWS.includes(state.view)) state.view = 'orig';
    if (!['4class', 'binary'].includes(state.task)) state.task = '4class';
  }
  const cleanName = (s) => (s || '').trim().replace(/\s+/g, ' ');
  const src = () => state.config.sources.find((s) => s.key === state.source);
  const queryParams = () => ({ source: state.source, folder: state.folder, regime: state.regime, year: state.year,
    order: state.order, seed: effectiveSeed(), annotator: state.annotator });

  function fillSelect(sel, options, value) {
    sel.innerHTML = options.map((o) => `<option value="${esc(o.v)}">${esc(o.t)}</option>`).join('');
    sel.value = options.some((o) => o.v === value) ? value : (options[0] ? options[0].v : '');
    return sel.value;
  }
  function renderSourceControls() {
    const s = src();
    fillSelect($('#source'), state.config.sources.map((x) => ({ v: x.key, t: `${x.title} (${fmtInt(x.n)})` })), state.source);
    $('#source-desc').textContent = s.description + (s.n_broken ? ` · pominięto ${s.n_broken} nieczytelnych plików` : '');
    state.folder = fillSelect($('#folder'), [{ v: '', t: `wszystkie foldery (${fmtInt(s.n)})` },
      ...s.folders.map((f) => ({ v: f.name, t: `${f.name} (${fmtInt(f.n)})` }))], state.folder);
    state.regime = fillSelect($('#regime'), s.regimes.map((r) => ({ v: r.key, t: `${r.label} (${fmtInt(r.n)})` })), state.regime);
    $('#row-year').hidden = !s.years.length;
    state.year = s.years.length ? fillSelect($('#year'), [{ v: '', t: 'wszystkie lata' },
      ...s.years.map((y) => ({ v: y.year, t: `${y.year} (${fmtInt(y.n)})` }))], state.year) : '';
    $('#order').value = state.order;
    $('#seed').value = state.seed;
    $('#seed').placeholder = state.annotator ? `= ${state.annotator}` : '= nazwa klasyfikującego';
    $('#row-seed').style.opacity = state.order === 'random' ? 1 : 0.45;
    $('#seed').disabled = state.order !== 'random';
    const hasPred = s.n_predictions > 0;
    $('#audit').disabled = !hasPred;
    $('#audit').closest('label').title = hasPred ? '' : 'Brak pliku ../results/pred_*.csv dla tego źródła';
  }

  async function reloadQueue() {
    const token = ++state.loadToken;
    state.queue = [];
    showCurrent(null, true);
    try {
      const res = await api('/api/next', { ...queryParams(), count: QUEUE_TARGET });
      if (token !== state.loadToken) return;
      state.lastNext = res;
      state.queue = res.items;
      showCurrent(state.queue[0] || null);
      preload();
    } catch (e) { toast(e.message, 'error'); }
  }
  async function refill() {
    if (state.queue.length >= QUEUE_TARGET) { refreshProgress(); return; }
    const token = state.loadToken;
    try {
      const res = await api('/api/next', { ...queryParams(), count: QUEUE_TARGET - state.queue.length, exclude: state.queue.map((x) => x.id) });
      if (token !== state.loadToken) return;
      state.lastNext = res;
      const have = new Set(state.queue.map((x) => x.id));
      for (const it of res.items) if (!have.has(it.id)) state.queue.push(it);
      if (!state.current && state.queue.length) showCurrent(state.queue[0]);
      refreshProgress();
      preload();
    } catch (e) { toast(e.message, 'error'); }
  }
  function preload() {
    for (const it of state.queue.slice(1)) {
      new Image().src = imgUrl(it.id);
      new Image().src = imgUrl(it.id, 'orig', false);
    }
  }

  function showCurrent(item, loading = false) {
    state.current = item;
    state.tags = new Set();
    state.aiRevealed = false;
    $('#ai-box').hidden = true;
    renderTags();
    renderImage(loading);
    renderMeta();
    refreshProgress();
    updateButtons();
  }
  function renderImage(loading = false) {
    const it = state.current;
    const main = $('#img-main'), one = $('#img-1x'), orig = $('#img-orig'), empty = $('#empty');
    if (!it) {
      [main, one, orig].forEach((im) => { im.removeAttribute('src'); im.style.visibility = 'hidden'; });
      empty.hidden = false;
      empty.innerHTML = loading ? '<div>Wczytywanie…</div>'
        : '<div><b>Brak nieocenionych zdjęć w tym widoku</b>Wszystko ocenione. Zmień filtr, źródło lub seed.</div>';
      return;
    }
    empty.hidden = true;
    const box = $('#viewer').clientWidth || 412;
    const side = Math.max(it.width, it.height);
    const scale = Math.max(1, Math.floor((box - 20) / side));
    main.style.width = `${it.width * scale}px`;
    main.style.height = `${it.height * scale}px`;
    one.style.width = `${it.width}px`; one.style.height = `${it.height}px`;
    orig.style.width = `${it.width * 2}px`; orig.style.height = `${it.height * 2}px`;
    [main, one, orig].forEach((im) => { im.style.visibility = 'visible'; });
    const url = imgUrl(it.id);
    if (main.getAttribute('src') !== url) {
      $('#viewer').classList.add('loading');
      main.onload = main.onerror = () => $('#viewer').classList.remove('loading');
      main.src = url;
    }
    one.src = url;
    orig.src = imgUrl(it.id, 'orig', false);
  }
  function renderMeta() {
    const it = state.current;
    const meta = $('#meta'), badges = $('#badges');
    if (!it) { meta.innerHTML = ''; badges.innerHTML = ''; return; }
    const s = state.config.sources.find((x) => x.key === it.source);
    const where = [s ? s.title : it.source, it.folder !== '.' ? it.folder : '', it.year ? `rok ${it.year}` : ''].filter(Boolean).join(' · ');
    meta.innerHTML = `<span class="fn">${esc(it.filename)}</span>
      <span>${esc(where)}</span>
      <span>${it.width}×${it.height} · ${esc(it.img_mode)} · min/med/max <b>${it.gray_min}/${Math.round(it.gray_median)}/${it.gray_max}</b>
      <span class="dim">· średnia ${Number(it.gray_mean).toFixed(1).replace('.', ',')}</span></span>`;
    const b = [];
    if (it.has_frame) b.push(`<span class="badge warn" title="${it.frame_px} pikseli w kolorze RGB(255,200,200)"><svg><use href="#i-frame"/></svg>Wykryto ramkę UI</span>`);
    if (it.regime === 'faint') b.push('<span class="badge info">bardzo słaby (max &lt; 40)</span>');
    if (it.regime === 'bright') b.push('<span class="badge info">jasne tło (średnia &gt; 50)</span>');
    if (it.source !== state.source) b.push('<span class="badge info">z innego źródła</span>');
    badges.innerHTML = b.join('');
  }
  function refreshProgress() {
    const p = $('#progress'), r = state.lastNext;
    if (!r) { p.textContent = ''; return; }
    const pos = state.current && state.current.position ? `Pozycja <b>#${fmtInt(state.current.position)}</b> · ` : '';
    const who = state.annotator ? 'przez Ciebie' : '(podaj nazwę, aby liczyć postęp)';
    p.innerHTML = `${pos}W tym widoku <b>${fmtInt(r.total)}</b> zdjęć · ocenione ${who}: <b>${fmtInt(r.done)}</b> · pozostało: <b>${fmtInt(r.remaining)}</b>`;
  }
  function updateButtons() {
    const can = !!state.current && !!state.annotator;
    $$('.answer').forEach((b) => { b.disabled = !can; });
    $('#need-name').hidden = !!state.annotator;
    $('#annotator-wrap').classList.toggle('missing', !state.annotator);
    $('#btn-undo').disabled = !state.annotator;
    $('#btn-reveal').hidden = !state.audit;
    $('#btn-reveal').disabled = !state.current;
  }
  function renderTags() {
    const tags = state.config ? state.config.tags : [];
    const keyOf = Object.fromEntries(Object.entries(TAG_KEYS).map(([k, v]) => [v, k]));
    $('#tags').innerHTML = tags.map((t) => `<button type="button" class="chip" data-tag="${t.key}" aria-pressed="${state.tags.has(t.key)}">${esc(t.title)} <kbd>${keyOf[t.key] || ''}</kbd></button>`).join('');
  }
  function setTask(task) {
    state.task = task;
    $$('#taskmode button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.task === task)));
    $('#answers-4class').hidden = task !== '4class';
    $('#answers-binary').hidden = task !== 'binary';
    $('#question').textContent = task === '4class' ? 'Co widać na tym obrazie?' : 'Czy to prawdziwy ślad cząstki?';
    save();
  }
  function setView(view) {
    if (!VIEWS.includes(view)) return;
    state.view = view;
    $$('#views button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.view === view)));
    renderImage();
    preload();
    if (!$('#dlg-help').open) return save();
    renderExamples();
    save();
  }
  function setHideFrame(v) {
    state.hideFrame = v;
    $('#hide-frame').checked = v;
    renderImage();
    preload();
    save();
  }
  function toggleTag(tag) {
    if (!state.current) return;
    if (state.tags.has(tag)) state.tags.delete(tag); else state.tags.add(tag);
    renderTags();
  }
  function flash(label) {
    const f = $('#flash');
    f.textContent = LABELS[label] ? LABELS[label].t : label;
    f.style.setProperty('--fc', LABELS[label] ? LABELS[label].c : 'var(--line-2)');
    f.classList.remove('show'); void f.offsetWidth; f.classList.add('show');
    const btn = $(`#answers-${state.task} .answer[data-label="${label}"]`);
    if (btn) { btn.classList.remove('hit'); void btn.offsetWidth; btn.classList.add('hit'); }
  }

  async function label(lbl) {
    if (state.busy) return;
    if (!state.annotator) { toast('Najpierw wpisz nazwę w polu „Klasyfikujący”.', 'warn'); $('#annotator').focus(); return; }
    if (!state.current) return;
    const allowed = state.task === '4class' ? ['dots', 'tracks', 'worms', 'artefacts', 'uncertain'] : ['artefacts', 'signal', 'uncertain'];
    if (!allowed.includes(lbl)) return;
    state.busy = true;
    const cur = state.current;
    try {
      const res = await post('/api/annotate', {
        annotator: state.annotator, image_id: cur.id, label: lbl, task_mode: state.task, tags: [...state.tags],
        view: state.view, hide_frame: state.hideFrame, ai_revealed: state.aiRevealed, order: state.order,
        seed: state.order === 'random' ? effectiveSeed() : '', session: state.session,
      });
      flash(lbl);
      if (res.replaced) toast(`Poprawiono decyzję: ${cur.filename} → ${LABELS[lbl].t}`);
      state.recent = res.recent;
      renderRecent();
      state.queue = state.queue.filter((x) => x.id !== cur.id);
      if (state.lastNext && !res.replaced && cur.source === state.source) { state.lastNext.done += 1; state.lastNext.remaining = Math.max(0, state.lastNext.remaining - 1); }
      showCurrent(state.queue[0] || null);
      refill();
      refreshStats();
    } catch (e) {
      toast(e.message, 'error', 6000);
    } finally {
      state.busy = false;
    }
  }
  async function undo() {
    if (state.busy || !state.annotator) return;
    state.busy = true;
    try {
      const res = await post('/api/undo', { annotator: state.annotator });
      if (!res.removed) { toast('Brak decyzji do cofnięcia.'); return; }
      state.recent = res.recent;
      renderRecent();
      if (res.item) {
        state.queue = state.queue.filter((x) => x.id !== res.item.id);
        state.queue.unshift(res.item);
        showCurrent(res.item);
        state.tags = new Set((res.removed.tags || '').split(';').filter(Boolean));
        renderTags();
      }
      toast(`Cofnięto: ${LABELS[res.removed.label] ? LABELS[res.removed.label].t : res.removed.label} · ${res.removed.image_id.split('/').pop()}`);
      refill();
      refreshStats();
    } catch (e) {
      toast(e.message, 'error', 6000);
    } finally {
      state.busy = false;
    }
  }
  async function reopen(imageId) {
    try {
      const { item } = await api('/api/info', { id: imageId });
      state.queue = state.queue.filter((x) => x.id !== item.id);
      state.queue.unshift(item);
      showCurrent(item);
      toast('Wybierz nową etykietę: zastąpi poprzednią decyzję.');
    } catch (e) { toast(e.message, 'error'); }
  }
  async function reveal() {
    if (!state.audit || !state.current) return;
    const it = state.current;
    try {
      const p = await api('/api/prediction', { id: it.id });
      if (state.current !== it) return;
      state.aiRevealed = true;
      const box = $('#ai-box');
      box.hidden = false;
      if (!p.available) { box.innerHTML = '<span>Brak predykcji starego modelu dla tego obrazu.</span>'; return; }
      const probs = p.probs || {};
      const rows = Object.keys(PRED_TITLES).filter((k) => probs[k] != null).map((k) =>
        `<span>${PRED_TITLES[k]}</span><span class="bars"><span class="track" style="display:block"><i style="width:${(100 * probs[k]).toFixed(1)}%;background:${LABELS[k].c}"></i></span></span><span>${pct(probs[k])}</span>`).join('');
      const nf = (it.has_frame && p.pred_noframe)
        ? `<span>Po usunięciu ramki UI: <b>${PRED_TITLES[p.pred_noframe] || esc(p.pred_noframe)}</b> (${pct(p.conf_noframe)})</span>` : '';
      box.innerHTML = `<span class="ai-main">Stary model: <b>${PRED_TITLES[p.pred] || esc(p.pred)}</b> · pewność ${pct(p.conf)} · p(sygnał) ${p.p_signal != null ? p.p_signal.toFixed(2).replace('.', ',') : '–'}</span>
        <div class="probs">${rows}</div>${nf}
        <span class="note">${esc(p.note || '')} Decyzja dla tego zdjęcia zostanie zapisana z <code>ai_revealed=1</code>.</span>`;
    } catch (e) { toast(e.message, 'error'); }
  }

  let statsToken = 0;
  async function refreshStats() {
    const token = ++statsToken;
    try {
      const s = await api('/api/stats', { source: state.source, folder: state.folder, regime: state.regime, year: state.year,
        annotator: state.annotator, scope: state.statsScope, compare: state.audit ? 1 : 0 });
      if (token === statsToken) renderStats(s);
    } catch (e) { $('#stats').textContent = e.message; }
  }
  function renderStats(s) {
    const who = state.statsWho;
    const b = who === 'me' ? s.me : s.team;
    const el = $('#stats');
    const scopeTxt = s.scope === 'filter' ? 'bieżący filtr' : 'całe źródło';
    const whoTxt = who === 'me' ? (state.annotator ? `Ty (${esc(state.annotator)})` : 'Ty (brak nazwy)') : `zespół, osób: ${b.annotators}`;
    if (!b.n) {
      el.innerHTML = `<p class="stat-line">Brak ocen: ${whoTxt}, ${scopeTxt} (${fmtInt(s.total_images)} zdjęć).</p>`;
      return;
    }
    const ci = b.ci95 && b.ci95[0] != null ? `95% CI ${pct(b.ci95[0])}–${pct(b.ci95[1])}` : '';
    const order = ['dots', 'tracks', 'worms', 'signal', 'artefacts', 'uncertain'];
    const bars = order.filter((k) => k !== 'signal' || b.counts.signal).map((k) => {
      const n = b.counts[k] || 0, f = b.n ? n / b.n : 0;
      return `<li><span class="sw" style="background:${LABELS[k].c}"></span><span>${LABELS[k].t}</span>
        <span class="track"><i style="width:${(100 * f).toFixed(1)}%;background:${LABELS[k].c}"></i></span><span class="v">${fmtInt(n)} · ${pct(f, 0)}</span></li>`;
    }).join('');
    let html = `<div class="hero"><span class="big">${pct(b.artefact_frac)}</span>
        <span class="lbl">artefaktów<small>${ci}</small><small>n = ${fmtInt(b.decisive)} rozstrzygniętych · niepewne: ${fmtInt(b.counts.uncertain)}</small></span></div>
      <ul class="bars" aria-label="Rozkład decyzji">${bars}</ul>
      <p class="stat-line">${whoTxt} · ${scopeTxt}: <b>${fmtInt(b.n_images)}</b> z ${fmtInt(s.total_images)} zdjęć ocenionych</p>`;
    if (!s.is_representative || state.order === 'sequential') {
      html += '<p class="warnline">Aktywny filtr lub kolejność sekwencyjna: ten odsetek opisuje tylko oglądany podzbiór, nie całą paczkę.</p>';
    }
    const ai = who === 'me' ? s.ai_me : s.ai_team;
    if (state.audit && ai) {
      html += ai.n ? `<div class="ai-cmp"><h3>Porównanie ze starym modelem</h3>
        <table><thead><tr><th>na tych samych zdjęciach (n = ${fmtInt(ai.n)})</th><th class="num">człowiek</th><th class="num">model</th></tr></thead>
        <tbody><tr><td>% artefaktów</td><td class="num">${pct(ai.human_artefact_frac)}</td><td class="num">${pct(ai.ai_artefact_frac)}</td></tr></tbody></table>
        <p class="stat-line">Zgodność binarna (sygnał/artefakt): <b>${pct(ai.agree_binary)}</b>${ai.n4 ? ` · 4-klasowa: <b>${pct(ai.agree_4class)}</b> (n = ${fmtInt(ai.n4)})` : ''}</p>
        <p class="stat-line">Decyzje po podejrzeniu predykcji: ${fmtInt(ai.n_ai_revealed)}</p></div>`
        : '<div class="ai-cmp"><p class="stat-line">Brak rozstrzygniętych ocen z dostępną predykcją modelu.</p></div>';
    }
    el.innerHTML = html;
  }

  async function refreshRecent() {
    if (!state.annotator) { state.recent = []; return renderRecent(); }
    try { state.recent = (await api('/api/recent', { annotator: state.annotator, n: 5 })).items; } catch (e) { state.recent = []; }
    renderRecent();
  }
  function renderRecent() {
    const ol = $('#recent');
    if (!state.recent.length) { ol.innerHTML = '<li class="empty-li">Brak decyzji w tej sesji.</li>'; return; }
    ol.innerHTML = state.recent.map((r) => {
      const L = LABELS[r.label] || { t: r.label, c: 'var(--muted)' };
      const t = (r.timestamp || '').slice(11, 19);
      const tags = r.tags && r.tags.length ? ` · ${r.tags.length} tag.` : '';
      return `<li><button type="button" data-reopen="${esc(r.image_id)}" ${r.available ? '' : 'disabled'} title="Popraw decyzję">
        <img src="${imgUrl(r.image_id, 'orig', false)}" alt="" width="40" height="40">
        <span><span class="lab"><span class="dot" style="background:${L.c}"></span>${esc(L.t)}${r.task_mode === 'binary' && r.label !== 'signal' ? ' <span class="dim">(tryb bin.)</span>' : ''}${tags}</span>
        <span class="fn">${esc(r.filename)}</span></span><time>${esc(t)}</time></button></li>`;
    }).join('');
  }

  const SKIP_TXT = {
    only_uncertain: 'tylko głosy „niepewny”', only_binary_signal_votes: 'tylko „sygnał” z trybu binarnego (brak podtypu)',
    tie: 'remis', not_unanimous: 'brak jednomyślności', below_min_agree: 'za mało zgodnych głosów (< K)', missing_file: 'brak pliku źródłowego',
  };
  async function doExport() {
    const f = $('#form-export');
    const fd = new FormData(f);
    const body = {
      layout: fd.get('layout'), min_agree: Number(fd.get('min_agree') || 1), unanimous: fd.get('unanimous') === 'on',
      sources: fd.get('scope') === 'current' ? [state.source] : [],
      annotators: fd.get('who') === 'me' ? [state.annotator] : [],
    };
    if (body.annotators.length && !state.annotator) { toast('Podaj nazwę klasyfikującego.', 'warn'); return; }
    const out = $('#export-result');
    out.textContent = 'Eksportuję…';
    $('#btn-do-export').disabled = true;
    try {
      const { summary: s } = await post('/api/export', body);
      const cls = Object.entries(s.per_class).map(([k, v]) => `<tr><td>${esc(k)}/</td><td><b>${fmtInt(v)}</b></td></tr>`).join('');
      const sk = Object.entries(s.skipped).map(([k, v]) => `<tr><td>${esc(SKIP_TXT[k] || k)}</td><td>${fmtInt(v)}</td></tr>`).join('');
      out.innerHTML = `<p>Wyeksportowano <b>${fmtInt(s.n_exported)}</b> z ${fmtInt(s.n_images_annotated)} ocenionych zdjęć do:</p>
        <div class="path">${esc(s.out_dir)}</div><table>${cls}</table>
        ${sk ? `<p class="hint" style="margin-top:8px">Pominięte:</p><table>${sk}</table>` : ''}
        <p class="hint" style="margin-top:8px">W katalogu są też <code>metadata.csv</code> i <code>export_summary.json</code>.</p>`;
    } catch (e) {
      out.textContent = e.message;
    } finally {
      $('#btn-do-export').disabled = false;
    }
  }
  async function renderExamples() {
    const el = $('#examples');
    if (!state.config.reference_available) { el.innerHTML = '<p class="hint">Brak katalogu hit-images: przykłady niedostępne.</p>'; return; }
    try {
      const { classes } = await api('/api/examples', { n: 6, seed: state.examplesSeed });
      el.innerHTML = ['dots', 'tracks', 'worms', 'artefacts'].filter((c) => classes[c]).map((c) => `<div class="ex-col">
        <h4><span class="sw" style="background:${LABELS[c].c}"></span>${LABELS[c].t}</h4>
        <div class="ex-grid">${classes[c].map((id) => `<img src="${imgUrl(id, state.view, state.hideFrame)}" alt="${LABELS[c].t}" loading="lazy">`).join('')}</div></div>`).join('');
    } catch (e) { el.textContent = e.message; }
  }
  function openHelp() { const d = $('#dlg-help'); if (!d.open) { d.showModal(); renderExamples(); } }

  function onSettingsChanged({ queue = true, stats = true, recent = false } = {}) {
    save();
    renderSourceControls();
    updateButtons();
    if (queue) reloadQueue();
    if (stats) refreshStats();
    if (recent) refreshRecent();
  }
  function bind() {
    $('#source').addEventListener('change', (e) => { state.source = e.target.value; state.folder = ''; state.regime = 'all'; state.year = ''; e.target.blur(); onSettingsChanged(); });
    $('#folder').addEventListener('change', (e) => { state.folder = e.target.value; e.target.blur(); onSettingsChanged(); });
    $('#regime').addEventListener('change', (e) => { state.regime = e.target.value; e.target.blur(); onSettingsChanged(); });
    $('#year').addEventListener('change', (e) => { state.year = e.target.value; e.target.blur(); onSettingsChanged(); });
    $('#order').addEventListener('change', (e) => { state.order = e.target.value; e.target.blur(); onSettingsChanged({ stats: true }); });
    $('#seed').addEventListener('change', (e) => { state.seed = e.target.value.trim(); onSettingsChanged({ stats: false }); });
    $('#annotator').addEventListener('change', (e) => {
      const name = cleanName(e.target.value);
      if (name && !NAME_RE.test(name)) { toast('Nazwa: litery, cyfry, _ . - i spacje (maks. 40 znaków).', 'warn'); e.target.value = state.annotator; return; }
      e.target.value = name;
      state.annotator = name;
      onSettingsChanged({ recent: true });
    });
    $$('#taskmode button').forEach((b) => b.addEventListener('click', () => setTask(b.dataset.task)));
    $$('#views button').forEach((b) => b.addEventListener('click', () => setView(b.dataset.view)));
    $('#hide-frame').addEventListener('change', (e) => setHideFrame(e.target.checked));
    $$('.answer').forEach((b) => b.addEventListener('click', () => label(b.dataset.label)));
    $('#tags').addEventListener('click', (e) => { const b = e.target.closest('[data-tag]'); if (b) toggleTag(b.dataset.tag); });
    $('#btn-undo').addEventListener('click', undo);
    $('#recent').addEventListener('click', (e) => { const b = e.target.closest('[data-reopen]'); if (b) reopen(b.dataset.reopen); });
    $('#audit').addEventListener('change', (e) => { state.audit = e.target.checked; if (!state.audit) $('#ai-box').hidden = true; save(); updateButtons(); refreshStats(); });
    $('#btn-reveal').addEventListener('click', reveal);
    $$('#stats-who button').forEach((b) => b.addEventListener('click', () => {
      state.statsWho = b.dataset.who; $$('#stats-who button').forEach((x) => x.setAttribute('aria-pressed', String(x === b))); save(); refreshStats();
    }));
    $$('#stats-scope button').forEach((b) => b.addEventListener('click', () => {
      state.statsScope = b.dataset.scope; $$('#stats-scope button').forEach((x) => x.setAttribute('aria-pressed', String(x === b))); save(); refreshStats();
    }));
    $('#btn-export').addEventListener('click', () => { $('#export-result').innerHTML = ''; $('#dlg-export').showModal(); });
    $('#btn-do-export').addEventListener('click', doExport);
    $('#form-export').addEventListener('submit', (e) => { if (!e.submitter || e.submitter.value !== 'cancel') { e.preventDefault(); doExport(); } });
    $('#btn-help').addEventListener('click', openHelp);
    $('#btn-help-close').addEventListener('click', () => $('#dlg-help').close());
    $('#btn-more-examples').addEventListener('click', () => { state.examplesSeed += 1; renderExamples(); });
    // bez tego Spacja "klika" ponownie ostatnio użyty przycisk zamiast oznaczać zdjęcie
    document.addEventListener('click', (e) => {
      const t = e.target.closest('button, input[type=checkbox], input[type=radio]');
      if (t && !t.closest('dialog')) setTimeout(() => t.blur(), 0);
    });
    window.addEventListener('resize', () => renderImage());
    document.addEventListener('keydown', onKey);
  }
  function onKey(e) {
    if ($('#dlg-export').open || $('#dlg-help').open) return;
    const t = e.target;
    const typing = t && ((t.tagName === 'INPUT' && !['checkbox', 'radio'].includes(t.type)) || t.tagName === 'SELECT' || t.tagName === 'TEXTAREA');
    if (typing) { if (e.key === 'Escape' || (e.key === 'Enter' && t.tagName === 'INPUT')) t.blur(); return; }
    if ((e.ctrlKey || e.metaKey) && !e.altKey && e.key.toLowerCase() === 'z') { e.preventDefault(); undo(); return; }
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    const labelMap = state.task === '4class' ? KEYS_4 : KEYS_BIN;
    let handled = true;
    if (k in labelMap) { if (!e.repeat) label(labelMap[k]); }
    else if (state.task === 'binary' && ['1', '2', '3', '4'].includes(k)) toast('Tryb binarny: A / ← artefakt, S / → sygnał (B przełącza na 4 klasy).', 'warn');
    else if (state.task === '4class' && ['a', 's', 'ArrowLeft', 'ArrowRight'].includes(k)) toast('Tryb 4-klasowy: klawisze 1–5 (B przełącza na tryb binarny).', 'warn');
    else if (k in VIEW_KEYS) setView(VIEW_KEYS[k]);
    else if (k === 'v') setView(VIEWS[(VIEWS.indexOf(state.view) + 1) % VIEWS.length]);
    else if (k === 'h') setHideFrame(!state.hideFrame);
    else if (k in TAG_KEYS) toggleTag(TAG_KEYS[k]);
    else if (k === 'z') { if (!e.repeat) undo(); }
    else if (k === 'p') reveal();
    else if (k === 'b') setTask(state.task === '4class' ? 'binary' : '4class');
    else if (k === '?') openHelp();
    else handled = false;
    if (handled) e.preventDefault();
  }

  async function init() {
    load();
    try {
      state.config = await api('/api/config');
    } catch (e) {
      document.body.innerHTML = `<p style="padding:24px">Nie można połączyć się z serwerem CREDO Zoo: ${esc(e.message)}</p>`;
      return;
    }
    if (!state.config.sources.some((s) => s.key === state.source)) state.source = state.config.sources[0].key;
    $('#annotator').value = state.annotator;
    $('#hide-frame').checked = state.hideFrame;
    $('#audit').checked = state.audit;
    $$('#stats-who button').forEach((x) => x.setAttribute('aria-pressed', String(x.dataset.who === state.statsWho)));
    $$('#stats-scope button').forEach((x) => x.setAttribute('aria-pressed', String(x.dataset.scope === state.statsScope)));
    renderSourceControls();
    if (state.audit && $('#audit').disabled) { state.audit = false; $('#audit').checked = false; }
    setTask(state.task);
    setView(state.view);
    bind();
    updateButtons();
    renderRecent();
    await Promise.all([reloadQueue(), refreshStats(), refreshRecent()]);
    if (!state.annotator) $('#annotator').focus();
    readyResolve();
    const openParam = new URLSearchParams(location.search).get('open');
    if (openParam === 'help') openHelp();
    if (openParam === 'export') $('#btn-export').click();
    if (new URLSearchParams(location.search).has('selftest')) {
      const s = document.createElement('script');
      s.src = '/static/selftest.js';
      document.body.appendChild(s);
    }
  }

  window.CredoZoo = { state, ready, label, undo, setView, setTask, setHideFrame, reveal, refreshStats, reloadQueue };
  init();
})();
