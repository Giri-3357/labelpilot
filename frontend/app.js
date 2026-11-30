/* LabelPilot frontend – plain JavaScript, no build step.
 * Views: projects list → project (upload / export / stats) → annotator (canvas).
 */
'use strict';

// ------------------------------------------------------------------ utils
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const api = async (path, opts = {}) => {
  const o = { ...opts };
  if (o.body && !(o.body instanceof FormData)) { o.headers = { 'Content-Type': 'application/json' }; o.body = JSON.stringify(o.body); }
  const r = await fetch('/api' + path, o);
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch (_) {} throw new Error(typeof m === 'string' ? m : JSON.stringify(m)); }
  return r.headers.get('content-type')?.includes('json') ? r.json() : r;
};
const toast = (msg, err = false) => {
  const t = $('#toast'); t.textContent = msg; t.className = 'toast' + (err ? ' err' : '');
  clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.add('hidden'), 2600);
};
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const store = {
  get(k, d) { try { const v = localStorage.getItem('lp.' + k); return v === null ? d : JSON.parse(v); } catch (_) { return d; } },
  set(k, v) { try { localStorage.setItem('lp.' + k, JSON.stringify(v)); } catch (_) {} },
};
const PALETTE = ['#2f6bff', '#e5484d', '#30a46c', '#f5a623', '#8e4ec6', '#12a594', '#d6409f', '#6e56cf', '#978365', '#0091ff', '#e54d2e', '#46a758'];
function colorFor(label) {
  const i = S.project ? S.project.classes.indexOf(label) : -1;
  if (i >= 0) return PALETTE[i % PALETTE.length];
  let h = 0; for (const c of label) h = (h * 31 + c.charCodeAt(0)) >>> 0;
  return `hsl(${h % 360} 65% 50%)`;
}

// ------------------------------------------------------------------ state
const S = {
  project: null, images: [], idx: -1, image: null, img: null,
  anns: [], sugg: [], sel: -1, tool: 'select', cls: 0,
  mode: store.get('mode', 'assisted'),
  view: { scale: 1, ox: 0, oy: 0 },
  undo: [], redo: [], dirty: false, t0: 0, m: null,
  drag: null, poly: null, sam: null, hover: -1,
};
let uid = 1;
const newMetrics = () => ({ n_actions: 0, n_created: 0, n_edited: 0, n_deleted: 0, n_accepted: 0, n_suggestions: 0 });

// ------------------------------------------------------------------ router
window.addEventListener('hashchange', route);
async function route() {
  const h = location.hash.slice(1) || '/';
  const parts = h.split('/').filter(Boolean);
  $$('.view').forEach(v => v.classList.add('hidden'));
  try {
    if (parts[0] === 'p' && parts[2] === 'i') { await openAnnotator(+parts[1], +parts[3]); }
    else if (parts[0] === 'p') { await openProject(+parts[1]); }
    else { await openProjects(); }
  } catch (e) { toast(e.message, true); console.error(e); }
}
function crumbs(items) {
  $('#crumbs').innerHTML = items.map(([t, href]) => href ? `<a href="${href}">${esc(t)}</a> /` : `<span>${esc(t)}</span>`).join(' ');
}

// ------------------------------------------------------------------ projects view
async function openProjects() {
  $('#view-projects').classList.remove('hidden'); crumbs([['Projects']]);
  const ps = await api('/projects');
  $('#project-list').innerHTML = ps.length ? ps.map(p => {
    const pct = p.n_images ? Math.round(100 * (p.n_done || 0) / p.n_images) : 0;
    return `<div class="pcard" data-id="${p.id}"><h4>${esc(p.name)}</h4>
      <div class="hint">${p.n_images} images · ${p.n_done || 0} done · ${p.classes.length} classes</div>
      <div class="cbar"><i style="width:${pct}%"></i></div></div>`;
  }).join('') : '<p class="hint">No projects yet – create one above.</p>';
  $$('.pcard').forEach(el => el.onclick = () => location.hash = `#/p/${el.dataset.id}`);
}
$('#new-project').onsubmit = async e => {
  e.preventDefault();
  const f = new FormData(e.target);
  const p = await api('/projects', { method: 'POST', body: { name: f.get('name'), classes: f.get('classes').split(',') } });
  e.target.reset(); location.hash = `#/p/${p.id}`;
};

// ------------------------------------------------------------------ project view
async function openProject(pid) {
  $('#view-project').classList.remove('hidden');
  S.project = await api(`/projects/${pid}`);
  crumbs([['Projects', '#/'], [S.project.name]]);
  $('#p-title').textContent = S.project.name;
  $('#p-classes').innerHTML = S.project.classes.map(c => `<span class="chip" style="background:${colorFor(c)}">${esc(c)}</span>`).join('') || '<span class="hint">No classes defined – model labels will be used as-is.</span>';
  $('#sort').value = store.get('sort', 'id');
  await refreshImages(); await refreshStats(); pollTraining();
}
// ------------------------------------------------------------------ in-app training
async function pollTraining() {
  if (!S.project || $('#view-project').classList.contains('hidden')) return;
  const pid = S.project.id;
  let st; try { st = await api(`/projects/${pid}/train`); } catch (_) { return; }
  const el = $('#train-status'), b = $('#btn-train');
  const running = st.state === 'preparing' || st.state === 'training';
  b.disabled = running;
  if (running) {
    el.innerHTML = `🧠 Training on ${st.n_train ?? st.n_images} images (${st.n_boxes ?? '…'} boxes) – epoch ${st.epoch || 0}/${st.epochs}` +
      (st.mAP50 ? ` · validation mAP@.5 ${st.mAP50.toFixed(2)}` : '') + ' – you can keep labelling.';
    clearTimeout(pollTraining._t); pollTraining._t = setTimeout(() => { if (S.project?.id === pid) pollTraining(); }, 4000);
  } else if (st.state === 'done') {
    el.innerHTML = `✅ Model <b>${esc(st.model)}</b> trained on ${st.n_train + st.n_val} images (validation mAP@.5 ${(st.mAP50 ?? 0).toFixed(2)}). It is now suggested automatically for this project.`;
    S.models = null;
  } else if (st.state === 'error') el.textContent = '⚠ Training failed: ' + st.error;
  else if (st.state === 'interrupted') el.textContent = 'Last training run was interrupted (app restarted). Press Train again.';
  else el.textContent = st.n_labelled < st.min_images ? `Mark at least ${st.min_images} images as done to train a project model (now ${st.n_labelled}).` : '';
}
$('#btn-train').onclick = async () => {
  const ep = prompt('Training epochs. Small projects are raised automatically to about 300 training steps (roughly 15–30 min on a laptop CPU; it runs in the background):', '30');
  if (ep === null) return;
  try {
    await api(`/projects/${S.project.id}/train`, { method: 'POST', body: { epochs: Math.max(1, parseInt(ep) || 30) } });
    toast('Training started'); store.set('model.' + S.project.id, null); pollTraining();
  } catch (e) { toast(e.message, true); }
};
async function refreshImages() {
  S.images = await api(`/projects/${S.project.id}/images?order=${$('#sort').value}`);
  $('#image-grid').innerHTML = S.images.map(im => `
    <div class="thumb" data-id="${im.id}"><img loading="lazy" src="/api/images/${im.id}/file">
      <span class="st ${im.status}">${im.status.replace('_', ' ')}</span>
      <div class="meta"><span>${esc(im.filename.slice(0, 22))}</span><span>${im.n_annotations} obj${im.uncertainty != null ? ' · u=' + im.uncertainty.toFixed(2) : ''}</span></div></div>`).join('')
    || '<p class="hint">Upload images to start.</p>';
  $$('.thumb').forEach(el => el.onclick = () => location.hash = `#/p/${S.project.id}/i/${el.dataset.id}`);
}
async function refreshStats() {
  const s = await api(`/projects/${S.project.id}/stats`);
  try { renderDashboard(s); } catch (e) { console.error(e); }
  const by = Object.fromEntries(s.sessions.map(x => [x.mode, x]));
  const src = Object.fromEntries(s.by_source.map(x => [x.source, x.n]));
  const total = s.by_source.reduce((a, b) => a + b.n, 0);
  const aiKept = (src.yolo || 0) + (src.sam || 0), aiEdited = (src.yolo_edited || 0) + (src.sam_edited || 0);
  const cell = (v, l) => `<div class="stat"><b>${v ?? '–'}</b><span>${l}</span></div>`;
  $('#stats').innerHTML = [
    cell(`${s.images.done || 0}/${s.images.n}`, 'images done'),
    cell(total, 'annotations'),
    cell(total ? Math.round(100 * aiKept / total) + '%' : '–', 'AI-made, unchanged'),
    cell(total ? Math.round(100 * aiEdited / total) + '%' : '–', 'AI-made, corrected'),
    cell(by.manual?.sec_per_object, 's / object (manual)'),
    cell(by.assisted?.sec_per_object, 's / object (assisted)'),
    cell(by.manual?.actions_per_object, 'actions / object (manual)'),
    cell(by.assisted?.actions_per_object, 'actions / object (assisted)'),
    cell(s.time_saving_pct != null ? s.time_saving_pct + '%' : '–', 'time saved by AI'),
    cell(by.assisted?.acceptance_rate != null ? Math.round(100 * by.assisted.acceptance_rate) + '%' : '–', 'suggestions accepted'),
  ].join('') + `<div class="stat"><a href="/api/projects/${S.project.id}/sessions.csv">⬇ sessions.csv</a><br><span>raw timing log for evaluation</span></div>`;
}
// ------------------------------------------------------------------ dashboard (hand-written SVG charts)
const C = { manual: '#eb6834', assisted: '#2a78d6', ai: '#2a78d6', aiEdit: '#1baf7a', sam: '#eda100', hand: '#9a9890', grid: '#e6e5e0' };
const fmtS = v => v == null ? '–' : v >= 100 ? Math.round(v) + ' s' : v.toFixed(1) + ' s';
const fmtDur = s => s == null ? '–' : s < 60 ? Math.round(s) + ' s' : s < 3600 ? (s / 60).toFixed(1) + ' min' : (s / 3600).toFixed(1) + ' h';
function ring(frac, color) {
  const r = 22, c = 2 * Math.PI * r, f = Math.max(0, Math.min(1, frac || 0));
  return `<svg width="56" height="56" viewBox="0 0 56 56"><circle cx="28" cy="28" r="${r}" fill="none" stroke="${C.grid}" stroke-width="6"/>
    <circle cx="28" cy="28" r="${r}" fill="none" stroke="${color}" stroke-width="6" stroke-linecap="round" stroke-dasharray="${c * f} ${c}" transform="rotate(-90 28 28)"/>
    <text x="28" y="32" text-anchor="middle" font-size="12" font-weight="700" fill="#0b0b0b">${Math.round(f * 100)}%</text></svg>`;
}
function hbars(rows, { unit = '', max } = {}) {
  // rows: [{label, value, color, tip}]
  rows = rows.filter(r => r.value != null);
  if (!rows.length) return '<div class="empty-chart">No data yet</div>';
  const W = 320, rowH = 30, lab = 92, H = rows.length * rowH + 4, mx = max || Math.max(...rows.map(r => r.value)) || 1;
  return `<svg viewBox="0 0 ${W} ${H}">` + rows.map((r, i) => {
    const w = Math.max(2, (W - lab - 52) * r.value / mx), y = i * rowH + 4;
    return `<text x="${lab - 8}" y="${y + 15}" text-anchor="end">${esc(r.label)}</text>
      <rect class="cbar" x="${lab}" y="${y}" width="${w}" height="20" rx="4" fill="${r.color}"><title>${esc(r.tip || r.label + ': ' + r.value + unit)}</title></rect>
      <text class="val" x="${lab + w + 6}" y="${y + 15}">${r.text ?? r.value + unit}</text>`;
  }).join('') + '</svg>';
}
function donut(parts) {
  const tot = parts.reduce((a, p) => a + p.value, 0);
  if (!tot) return '<div class="empty-chart">No annotations yet</div>';
  const R = 52, r = 32, cx = 70, cy = 64; let a0 = -Math.PI / 2, out = '';
  parts.filter(p => p.value).forEach(p => {
    const a1 = a0 + 2 * Math.PI * p.value / tot - 1e-6, big = a1 - a0 > Math.PI ? 1 : 0;
    const P = (rad, a) => `${cx + rad * Math.cos(a)} ${cy + rad * Math.sin(a)}`;
    out += `<path class="seg" d="M ${P(R, a0)} A ${R} ${R} 0 ${big} 1 ${P(R, a1)} L ${P(r, a1)} A ${r} ${r} 0 ${big} 0 ${P(r, a0)} Z" fill="${p.color}" stroke="#fff" stroke-width="2"><title>${esc(p.label)}: ${p.value} (${Math.round(100 * p.value / tot)}%)</title></path>`;
    a0 = a1;
  });
  const legend = parts.map(p => `<div><i style="background:${p.color}"></i>${esc(p.label)} <b>${p.value}</b> <span class="hint">(${Math.round(100 * p.value / tot)}%)</span></div>`).join('');
  return `<div style="display:flex;gap:12px;align-items:center"><svg viewBox="0 0 140 128" style="max-width:150px">${out}
    <text x="${cx}" y="${cy + 2}" text-anchor="middle" font-size="18" font-weight="700" fill="#0b0b0b">${tot}</text>
    <text x="${cx}" y="${cy + 16}" text-anchor="middle">objects</text></svg><div class="legend" style="flex-direction:column;gap:4px">${legend}</div></div>`;
}
function timelineChart(tl) {
  tl = tl.filter(t => t.sec_per_object != null);
  if (!tl.length) return '<div class="empty-chart">Label images with “Done” to see the timeline</div>';
  const W = 900, H = 190, L = 40, B = 26, T = 10, n = tl.length, mx = Math.max(...tl.map(t => t.sec_per_object)) * 1.1;
  const bw = Math.min(36, (W - L - 10) / n * 0.7), step = (W - L - 10) / n, y = v => T + (H - T - B) * (1 - v / mx);
  let g = '';
  for (let k = 0; k <= 4; k++) { const v = mx * k / 4; g += `<line x1="${L}" x2="${W}" y1="${y(v)}" y2="${y(v)}" stroke="${C.grid}"/><text x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${Math.round(v)}</text>`; }
  const bars = tl.map((t, i) => {
    const x = L + i * step + (step - bw) / 2, h = (H - T - B) - (y(t.sec_per_object) - T);
    return `<rect class="cbar" x="${x}" y="${y(t.sec_per_object)}" width="${bw}" height="${Math.max(1, h)}" rx="3" fill="${C[t.mode]}"><title>${esc(t.filename)} · ${t.mode} · ${t.sec_per_object} s/object · ${t.n_final} objects · ${Math.round(t.duration_s)} s</title></rect>
      <text class="val" x="${x + bw / 2}" y="${y(t.sec_per_object) - 4}" text-anchor="middle">${t.sec_per_object < 10 ? t.sec_per_object.toFixed(1) : Math.round(t.sec_per_object)}</text>
      <text x="${x + bw / 2}" y="${H - 10}" text-anchor="middle">${i + 1}</text>`;
  }).join('');
  const avg = m => { const r = tl.filter(t => t.mode === m); if (!r.length) return '';
    const v = r.reduce((a, t) => a + t.duration_s, 0) / r.reduce((a, t) => a + t.n_final, 0);
    return `<line x1="${L}" x2="${W}" y1="${y(v)}" y2="${y(v)}" stroke="${C[m]}" stroke-dasharray="5 4" stroke-width="1.5"/>`; };
  const avgLbl = m => { const r = tl.filter(t => t.mode === m); if (!r.length) return '';
    const v = r.reduce((a, t) => a + t.duration_s, 0) / r.reduce((a, t) => a + t.n_final, 0);
    return `<span><i style="background:${C[m]}"></i>${m === 'manual' ? 'Manual' : 'AI-assisted'} · avg ${v.toFixed(1)} s / object</span>`; };
  return `<svg viewBox="0 0 ${W} ${H}">${g}${bars}${avg('manual')}${avg('assisted')}<text x="${L}" y="${H}" >image #</text></svg>
    <div class="legend">${avgLbl('manual')}${avgLbl('assisted')}<span class="hint">dashed lines = averages</span></div>`;
}
function renderDashboard(s) {
  const by = Object.fromEntries(s.sessions.map(x => [x.mode, x]));
  const src = Object.fromEntries(s.by_source.map(x => [x.source, x.n]));
  const total = s.by_source.reduce((a, b) => a + b.n, 0);
  const done = s.images.done || 0, n = s.images.n || 0;
  const aiKept = src.yolo || 0, aiEdit = src.yolo_edited || 0, sam = (src.sam || 0) + (src.sam_edited || 0), hand = src.manual || 0;
  const acc = by.assisted?.acceptance_rate;
  $('#kpis').innerHTML = `
    <div class="kpi hero"><div><div class="num">${s.time_saving_pct != null ? s.time_saving_pct + '%' : '–'}</div><div class="lbl">time saved by AI</div>
      <div class="sub">${by.manual?.sec_per_object != null && by.assisted?.sec_per_object != null ? `${fmtS(by.manual.sec_per_object)} → ${fmtS(by.assisted.sec_per_object)} per object` : 'label some images in both modes'}</div></div></div>
    <div class="kpi">${ring(n ? done / n : 0, '#1baf7a')}<div><div class="num">${done}/${n}</div><div class="lbl">images done</div></div></div>
    <div class="kpi"><div><div class="num">${total}</div><div class="lbl">annotations</div><div class="sub">${s.objects_per_image != null ? s.objects_per_image + ' per image · ' : ''}${s.by_class.length} classes</div></div></div>
    <div class="kpi">${ring(acc ?? 0, C.assisted)}<div><div class="num">${acc != null ? Math.round(acc * 100) + '%' : '–'}</div><div class="lbl">AI suggestions accepted</div></div></div>
    <div class="kpi"><div><div class="num">${fmtDur(s.labelling_time_s)}</div><div class="lbl">total labelling time</div><div class="sub">${s.time_without_ai_s ? 'without AI ≈ ' + fmtDur(s.time_without_ai_s) : ''}</div></div></div>`;
  $('#ch-speed').innerHTML = hbars([
    { label: 'Manual', value: by.manual?.sec_per_object, color: C.manual, text: fmtS(by.manual?.sec_per_object) },
    { label: 'AI-assisted', value: by.assisted?.sec_per_object, color: C.assisted, text: fmtS(by.assisted?.sec_per_object) },
  ]) + hbars([
    { label: 'actions (man.)', value: by.manual?.actions_per_object, color: C.manual, text: by.manual?.actions_per_object, tip: 'clicks / key presses per object, manual' },
    { label: 'actions (AI)', value: by.assisted?.actions_per_object, color: C.assisted, text: by.assisted?.actions_per_object, tip: 'clicks / key presses per object, AI-assisted' },
  ]);
  $('#ch-source').innerHTML = donut([
    { label: 'AI, unchanged', value: aiKept, color: C.ai }, { label: 'AI, corrected', value: aiEdit, color: C.aiEdit },
    { label: 'SAM smart click/box', value: sam, color: C.sam }, { label: 'drawn by hand', value: hand, color: C.hand }]);
  $('#ch-class').innerHTML = hbars(s.by_class.map(c => ({ label: c.label, value: c.n, color: colorFor(c.label) })));
  $('#ch-timeline').innerHTML = timelineChart(s.timeline || []);
  $('#dash-note').textContent = s.timeline?.length ? `${s.timeline.length} timed images · hover the charts for details` : '';
}
$('#sort').onchange = () => { store.set('sort', $('#sort').value); refreshImages(); };
async function uploadFiles(files) {
  files = [...files].filter(f => f.type.startsWith('image/') || /\.(jpe?g|png|bmp|webp|tiff?)$/i.test(f.name));
  if (!files.length) return;
  const chunk = 20; let done = 0;
  for (let i = 0; i < files.length; i += chunk) {
    const fd = new FormData(); files.slice(i, i + chunk).forEach(f => fd.append('files', f));
    $('#upload-progress').textContent = `Uploading ${done}/${files.length}…`;
    await api(`/projects/${S.project.id}/images`, { method: 'POST', body: fd });
    done += Math.min(chunk, files.length - i);
  }
  $('#upload-progress').textContent = `Uploaded ${done} images.`;
  await refreshImages(); await refreshStats();
}
$('#upload').onchange = e => uploadFiles(e.target.files);
const drop = $('#drop');
['dragenter', 'dragover'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', e => uploadFiles(e.dataTransfer.files));
$('#btn-export').onclick = () => {
  location.href = `/api/projects/${S.project.id}/export?format=${$('#exp-format').value}&only_done=${$('#exp-done').checked}`;
};
$('#btn-autolabel').onclick = async () => {
  const b = $('#btn-autolabel'); b.disabled = true; b.textContent = '✨ Labelling… (can take a while)';
  try {
    const r = await api(`/projects/${S.project.id}/autolabel`, { method: 'POST', body: await (async () => { const m = await api(`/models?project_id=${S.project.id}`); const model = store.get('model.' + S.project.id, null) || m.recommended; return { model, conf: m.default_conf?.[model] ?? 0.4 }; })() });
    toast(`Pre-labelled ${r.images_processed} images, ${r.annotations_added} boxes`);
  } catch (e) { toast(e.message, true); }
  b.disabled = false; b.textContent = '✨ Auto-label new images';
  refreshImages(); refreshStats();
};
$('#btn-delete-project').onclick = async () => {
  if (!confirm(`Delete project “${S.project.name}” and all its images?`)) return;
  await api(`/projects/${S.project.id}`, { method: 'DELETE' }); location.hash = '#/';
};
$('#btn-settings').onclick = () => {
  const f = $('#settings-form');
  f.name.value = S.project.name; f.classes.value = S.project.classes.join(', ');
  f.label_map.value = JSON.stringify(S.project.label_map, null, 1);
  $('#settings-dlg').showModal();
};
$('#settings-dlg').addEventListener('close', async () => {
  if ($('#settings-dlg').returnValue !== 'ok') return;
  const f = $('#settings-form'); let lm = {};
  try { lm = f.label_map.value.trim() ? JSON.parse(f.label_map.value) : {}; } catch (_) { return toast('Label map is not valid JSON', true); }
  S.project = await api(`/projects/${S.project.id}`, { method: 'PUT', body: { name: f.name.value, classes: f.classes.value.split(','), label_map: lm } });
  openProject(S.project.id);
});

// ------------------------------------------------------------------ annotator: loading
const cv = $('#canvas'), ctx = cv.getContext('2d');

async function openAnnotator(pid, iid) {
  $('#view-annotate').classList.remove('hidden');
  if (!S.project || S.project.id !== pid) S.project = await api(`/projects/${pid}`);
  if (!S.images.length || !S.images.find(i => i.id === iid)) S.images = await api(`/projects/${pid}/images?order=${store.get('sort', 'id')}`);
  if (!S.models || S.modelsFor !== pid) await loadModels();
  S.idx = S.images.findIndex(i => i.id === iid);
  const data = await api(`/images/${iid}/annotations`);
  S.image = data.image;
  crumbs([['Projects', '#/'], [S.project.name, `#/p/${pid}`], [`${S.idx + 1} / ${S.images.length}`]]);
  $('#img-name').textContent = S.image.filename;
  S.anns = data.annotations.map(a => ({ ...a, _id: uid++ }));
  S.sugg = []; S.sel = -1; S.undo = []; S.redo = []; S.dirty = false; S.poly = null; S.sam = null;
  S.m = newMetrics(); S.t0 = performance.now();
  renderClassList(); renderLists(); setMode(S.mode, false);
  S.img = await new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = `/api/images/${iid}/file`; });
  fit(); draw();
  if (S.mode === 'assisted' && $('#auto-detect').checked && !S.anns.length) detect();
  status('');
}
async function loadModels() {
  // per-project choice; otherwise the model that covers most of the project's classes
  const m = await api(`/models?project_id=${S.project.id}`); S.models = m; S.modelsFor = S.project.id;
  let cur = store.get('model.' + S.project.id, null);
  if (!m.detection.includes(cur)) cur = m.recommended || m.default;
  const n = S.project.classes.length;
  $('#model-select').innerHTML = m.detection.map(x => {
    const c = m.coverage?.[x];
    const kind = m.open_vocab.includes(x) ? ' · open vocabulary (any label)' : x.endsWith(`_p${S.project.id}.pt`) ? ' · trained on this project' : '';
    const tip = c && !m.open_vocab.includes(x) ? ` (${c.length}/${n} classes)` : '';
    return `<option value="${esc(x)}" ${x === cur ? 'selected' : ''}>${esc(x)}${kind}${tip}${x === m.recommended ? ' ★' : ''}</option>`;
  }).join('');
  setConfFor(cur);
}
function setConfFor(model) {
  // each model kind has its own default threshold (chosen on validation data, report §5.3 / §5.6)
  const c = store.get(`conf.${S.project.id}.${model}`, S.models?.default_conf?.[model] ?? 0.4);
  $('#conf').value = c; $('#conf-v').textContent = (+c).toFixed(2);
  $('#use-examples').disabled = !S.models?.open_vocab?.includes(model);
}
$('#model-select').onchange = e => { store.set('model.' + S.project.id, e.target.value); setConfFor(e.target.value); if (S.sugg.length) detect(); };
$('#conf').oninput = e => { $('#conf-v').textContent = (+e.target.value).toFixed(2); store.set(`conf.${S.project.id}.${$('#model-select').value}`, +e.target.value); };
$('#use-examples').checked = store.get('useExamples', true);
$('#use-examples').onchange = e => { store.set('useExamples', e.target.checked); if (S.sugg.length) detect(); };
$('#conf').onchange = () => { if (S.sugg.length) detect(); };
$('#auto-detect').checked = store.get('autodetect', true);
$('#auto-detect').onchange = e => store.set('autodetect', e.target.checked);
$('#sam-as-box').checked = store.get('samBox', false);
$('#sam-as-box').onchange = e => store.set('samBox', e.target.checked);

function setMode(mode, persist = true) {
  S.mode = mode; if (persist) store.set('mode', mode);
  $$('#mode-toggle button').forEach(b => b.classList.toggle('on', b.dataset.mode === mode));
  const manual = mode === 'manual';
  $$('.ai').forEach(b => b.disabled = manual);
  if (manual) { S.sugg = []; if (['sam', 'sambox'].includes(S.tool)) setTool('select'); renderLists(); draw(); }
}
$$('#mode-toggle button').forEach(b => b.onclick = () => setMode(b.dataset.mode));

// ------------------------------------------------------------------ class list
function renderClassList() {
  const cls = S.project.classes;
  $('#class-list').innerHTML = cls.map((c, i) => `<div class="cls ${i === S.cls ? 'on' : ''}" data-i="${i}"><i style="background:${colorFor(c)}"></i>${esc(c)}<kbd>${i < 9 ? i + 1 : ''}</kbd></div>`).join('')
    || '<p class="hint">Add at least one class.</p>';
  $$('.cls').forEach(el => el.onclick = () => chooseClass(+el.dataset.i));
}
function chooseClass(i) {
  if (i >= S.project.classes.length) return;
  S.cls = i;
  if (S.sel >= 0) {
    const a = S.anns[S.sel], label = S.project.classes[i];
    if (a.label !== label) { snapshot(); a.label = label; markEdited(a); act(); }
  }
  renderClassList(); renderLists(); draw();
}
$('#add-class').onsubmit = async e => {
  e.preventDefault(); const v = e.target.querySelector('input').value.trim(); if (!v) return;
  S.project = await api(`/projects/${S.project.id}`, { method: 'PUT', body: { ...S.project, classes: [...S.project.classes, v] } });
  e.target.reset(); S.cls = S.project.classes.length - 1; renderClassList();
};
const curLabel = () => S.project.classes[S.cls] || 'object';

// ------------------------------------------------------------------ lists
function renderLists() {
  $('#ann-count').textContent = `(${S.anns.length})`;
  $('#ann-list').innerHTML = S.anns.map((a, i) => `<div class="ann ${i === S.sel ? 'on' : ''}" data-i="${i}">
     <i style="background:${colorFor(a.label)}"></i>${esc(a.label)} <span class="src">${a.type === 'polygon' ? '⬠ ' : ''}${a.source}${a.score != null ? ' ' + a.score.toFixed(2) : ''}</span>
     <button class="x" data-del="${i}" title="Delete">✕</button></div>`).join('') || '<p class="hint">Nothing yet.</p>';
  $$('#ann-list .ann').forEach(el => el.onclick = e => {
    if (e.target.dataset.del !== undefined) { removeAnn(+e.target.dataset.del); return; }
    S.sel = +el.dataset.i; renderLists(); draw();
  });
  const vis = visibleSugg();
  $('#sugg-panel').classList.toggle('hidden', !S.sugg.length);
  $('#sugg-count').textContent = `(${vis.length}${vis.length !== S.sugg.length ? ' of ' + S.sugg.length : ''})`;
  $('#sugg-list').innerHTML = vis.map(s => `<div class="ann sugg ${s.mapped ? '' : 'unmapped'}" data-k="${s._id}">
     <i style="background:${colorFor(s.label)}"></i>${s.polygon ? '⬠ ' : ''}${esc(s.label)}${s.mapped ? '' : ' <small>(not a project class)</small>'}
     <span class="src">${s.score.toFixed(2)}</span><button class="x" data-rej="${s._id}" title="Reject">✕</button></div>`).join('');
  $$('#sugg-list .ann').forEach(el => el.onclick = e => {
    const k = +(e.target.dataset.rej || el.dataset.k);
    if (e.target.dataset.rej) rejectSugg(k); else acceptSugg(k);
  });
}
const visibleSugg = () => S.sugg.filter(s => s.mapped || !$('#hide-unmapped').checked);
$('#hide-unmapped').onchange = () => { renderLists(); draw(); };

// ------------------------------------------------------------------ editing primitives
function snapshot() { S.undo.push(JSON.stringify({ anns: S.anns, sugg: S.sugg })); if (S.undo.length > 100) S.undo.shift(); S.redo = []; }
function restore(from, to) {
  if (!from.length) return; to.push(JSON.stringify({ anns: S.anns, sugg: S.sugg }));
  const st = JSON.parse(from.pop()); S.anns = st.anns; S.sugg = st.sugg; S.sel = -1; act(); renderLists(); draw();
}
function act() { S.m.n_actions++; S.dirty = true; }
function markEdited(a) {
  if (a._counted) return;
  if (a.source === 'yolo' || a.source === 'sam') { a.source += '_edited'; S.m.n_edited++; if (a._accepted) S.m.n_accepted--; }
  else if (a.source === 'manual' && a.id) S.m.n_edited++;
  a._counted = true;
}
function addAnn(a, counted = true) {
  snapshot(); a._id = uid++; S.anns.push(a); S.sel = S.anns.length - 1;
  if (counted) S.m.n_created++;
  act(); renderLists(); draw();
}
function removeAnn(i) {
  if (i < 0) return; snapshot(); S.anns.splice(i, 1); S.sel = -1; S.m.n_deleted++; act(); renderLists(); draw();
}
// a suggestion from a segmentation model carries an outline -> accept it as a polygon
const fromSugg = s => ({ _id: uid++, label: s.label, type: s.polygon ? 'polygon' : 'bbox', bbox: s.bbox,
  points: s.polygon ? s.polygon.map(p => [p[0], p[1]]) : null, source: 'yolo', score: s.score, _accepted: true });
function acceptSugg(k) {
  const i = S.sugg.findIndex(s => s._id === k); if (i < 0) return;
  const s = S.sugg[i]; snapshot(); S.sugg.splice(i, 1);
  S.anns.push(fromSugg(s));
  S.m.n_accepted++; S.sel = S.anns.length - 1; act(); renderLists(); draw();
}
function acceptAll() {
  const vis = visibleSugg(); if (!vis.length) return; snapshot();
  vis.forEach(s => { S.anns.push(fromSugg(s)); S.m.n_accepted++; });
  S.sugg = S.sugg.filter(s => !vis.includes(s)); act(); renderLists(); draw();
}
function rejectSugg(k) { snapshot(); S.sugg = S.sugg.filter(s => s._id !== k); act(); renderLists(); draw(); }
function rejectAll() { if (!S.sugg.length) return; snapshot(); S.sugg = []; act(); renderLists(); draw(); }
$('#btn-accept-all').onclick = acceptAll;
$('#btn-reject-all').onclick = rejectAll;
$('#btn-undo').onclick = () => restore(S.undo, S.redo);
$('#btn-redo').onclick = () => restore(S.redo, S.undo);

// ------------------------------------------------------------------ AI calls
const busy = on => $('#busy').classList.toggle('hidden', !on);
async function detect() {
  if (S.mode !== 'assisted') return;
  busy(true); status('Running detector…');
  try {
    const t = performance.now();
    const r = await api(`/images/${S.image.id}/predict`, { method: 'POST', body: { model: $('#model-select').value, conf: +$('#conf').value, tta: $('#tta').checked, use_examples: $('#use-examples').checked } });
    // drop suggestions that duplicate existing annotations (IoU > 0.7, same label)
    S.sugg = r.suggestions.filter(s => !S.anns.some(a => a.label === s.label && iou(a.bbox, s.bbox) > 0.7)).map(s => ({ ...s, _id: uid++ }));
    S.m.n_suggestions += S.sugg.filter(s => s.mapped).length;
    const ex = Object.entries(r.examples || {});
    const learned = ex.length ? ` · learned from your labels: ${ex.map(([c, k]) => `${c} (${k} img)`).join(', ')}` : (S.models?.open_vocab?.includes(r.model) ? ' · zero-shot from label names' : '');
    status(`${S.sugg.length} suggestions from ${r.model}${learned} in ${((performance.now() - t) / 1000).toFixed(1)} s – click a dashed box or press Ctrl+Enter to accept all.`);
    renderLists(); draw();
  } catch (e) { toast('Detection failed: ' + e.message, true); }
  busy(false);
}
$('#btn-detect').onclick = detect;
async function samRun() {
  const s = S.sam; if (!s) return;
  busy(true);
  try {
    const body = s.box ? { box: s.box } : { points: s.points.map(p => [p[0], p[1]]), labels: s.points.map(p => p[2]) };
    const r = await api(`/images/${S.image.id}/segment`, { method: 'POST', body });
    s.result = r; status(`SAM: object found (${r.polygon.length} vertices). Enter = accept · Shift+click = exclude area · click = add area · Esc = cancel`);
    if (s.box) samAccept();   // box prompt is unambiguous → accept immediately
  } catch (e) { s.result = null; status('SAM: ' + e.message); }
  busy(false); draw();
}
function samAccept() {
  const r = S.sam?.result; if (!r) { S.sam = null; draw(); return; }
  const asBox = $('#sam-as-box').checked;
  S.sam = null;
  addAnn({ label: curLabel(), type: asBox ? 'bbox' : 'polygon', bbox: r.bbox, points: asBox ? null : r.polygon, source: 'sam', score: null });
  status('SAM object added.');
}

// ------------------------------------------------------------------ geometry
function iou(a, b) {
  const x1 = Math.max(a[0], b[0]), y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[0] + a[2], b[0] + b[2]), y2 = Math.min(a[1] + a[3], b[1] + b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  return inter / (a[2] * a[3] + b[2] * b[3] - inter || 1);
}
const polyBBox = pts => {
  const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
  const x = Math.min(...xs), y = Math.min(...ys); return [x, y, Math.max(...xs) - x, Math.max(...ys) - y];
};
function pointInPoly(x, y, pts) {
  let inside = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const [xi, yi] = pts[i], [xj, yj] = pts[j];
    if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}
const inBox = (x, y, b) => x >= b[0] && x <= b[0] + b[2] && y >= b[1] && y <= b[1] + b[3];
function hitAnn(x, y) {
  let best = -1, bestArea = Infinity;
  S.anns.forEach((a, i) => {
    const hit = a.type === 'polygon' && a.points ? pointInPoly(x, y, a.points) : inBox(x, y, a.bbox);
    const area = a.bbox[2] * a.bbox[3];
    if (hit && area < bestArea) { best = i; bestArea = area; }
  });
  return best;
}
function hitSugg(x, y) {
  let best = null, bestArea = Infinity;
  visibleSugg().forEach(s => {
    const ar = s.bbox[2] * s.bbox[3];
    const hit = s.polygon ? pointInPoly(x, y, s.polygon) : inBox(x, y, s.bbox);
    if (hit && ar < bestArea) { best = s; bestArea = ar; }
  });
  return best;
}
function handles(a) {
  if (a.type === 'polygon' && a.points) return a.points.map((p, k) => ({ k, x: p[0], y: p[1] }));
  const [x, y, w, h] = a.bbox;
  return [['nw', x, y], ['n', x + w / 2, y], ['ne', x + w, y], ['e', x + w, y + h / 2], ['se', x + w, y + h], ['s', x + w / 2, y + h], ['sw', x, y + h], ['w', x, y + h / 2]]
    .map(([k, hx, hy]) => ({ k, x: hx, y: hy }));
}
function hitHandle(x, y) {
  if (S.sel < 0) return null;
  const r = 7 / S.view.scale;
  return handles(S.anns[S.sel]).find(h => Math.abs(h.x - x) < r && Math.abs(h.y - y) < r) || null;
}

// ------------------------------------------------------------------ view transform
function resize() {
  const r = cv.parentElement.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  cv.width = r.width * dpr; cv.height = r.height * dpr; draw();
}
window.addEventListener('resize', resize);
function fit() {
  resize(); if (!S.img) return;
  const r = cv.parentElement.getBoundingClientRect();
  const s = Math.min(r.width / S.img.width, r.height / S.img.height) * 0.96;
  S.view = { scale: s, ox: (r.width - S.img.width * s) / 2, oy: (r.height - S.img.height * s) / 2 }; draw();
}
$('#btn-zoomfit').onclick = fit;
const toImg = e => {
  const r = cv.getBoundingClientRect();
  return [(e.clientX - r.left - S.view.ox) / S.view.scale, (e.clientY - r.top - S.view.oy) / S.view.scale];
};
cv.addEventListener('wheel', e => {
  e.preventDefault();
  const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  const f = Math.exp(-e.deltaY * 0.0015), ns = Math.min(Math.max(S.view.scale * f, 0.05), 30);
  S.view.ox = mx - (mx - S.view.ox) * ns / S.view.scale; S.view.oy = my - (my - S.view.oy) * ns / S.view.scale; S.view.scale = ns; draw();
}, { passive: false });

// ------------------------------------------------------------------ drawing
function draw() {
  const dpr = window.devicePixelRatio || 1;
  ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, cv.width, cv.height);
  if (!S.img) return;
  const { scale, ox, oy } = S.view;
  ctx.setTransform(dpr * scale, 0, 0, dpr * scale, dpr * ox, dpr * oy);
  ctx.imageSmoothingEnabled = scale < 2;
  ctx.drawImage(S.img, 0, 0);
  const lw = 2 / scale, fs = 12 / scale;
  ctx.font = `600 ${fs}px Inter, system-ui, sans-serif`;
  const tag = (text, x, y, col) => {
    const w = ctx.measureText(text).width + 6 / scale;
    ctx.fillStyle = col; ctx.fillRect(x, y - fs - 4 / scale, w, fs + 4 / scale);
    ctx.fillStyle = '#fff'; ctx.fillText(text, x + 3 / scale, y - 3 / scale);
  };
  // suggestions
  visibleSugg().forEach(s => {
    const [x, y, w, h] = s.bbox, col = colorFor(s.label);
    ctx.setLineDash([6 / scale, 4 / scale]); ctx.lineWidth = lw; ctx.strokeStyle = col;
    if (s.polygon) {
      ctx.beginPath(); s.polygon.forEach((p, k) => k ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.closePath();
      ctx.globalAlpha = 0.12; ctx.fillStyle = col; ctx.fill(); ctx.globalAlpha = 1; ctx.stroke();
    } else ctx.strokeRect(x, y, w, h);
    ctx.setLineDash([]); ctx.globalAlpha = s.mapped ? 0.85 : 0.5; tag(`${s.label} ${s.score.toFixed(2)} ?`, x, y, col); ctx.globalAlpha = 1;
  });
  // annotations
  S.anns.forEach((a, i) => {
    const col = colorFor(a.label), sel = i === S.sel, hov = i === S.hover;
    ctx.lineWidth = (sel ? 3 : 2) / scale; ctx.strokeStyle = col; ctx.fillStyle = col;
    ctx.globalAlpha = sel ? 0.28 : hov ? 0.2 : 0.12;
    ctx.beginPath();
    if (a.type === 'polygon' && a.points) { a.points.forEach((p, k) => k ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.closePath(); }
    else ctx.rect(...a.bbox);
    ctx.fill(); ctx.globalAlpha = 1; ctx.stroke();
    tag(a.label + (a.source.startsWith('yolo') || a.source.startsWith('sam') ? ' ✦' : ''), a.bbox[0], a.bbox[1], col);
    if (sel) handles(a).forEach(h => { const r = 4 / scale; ctx.fillStyle = '#fff'; ctx.fillRect(h.x - r, h.y - r, 2 * r, 2 * r); ctx.strokeRect(h.x - r, h.y - r, 2 * r, 2 * r); });
  });
  // in-progress shapes
  const d = S.drag;
  if (d && (d.kind === 'newbox' || d.kind === 'sambox')) {
    ctx.setLineDash([4 / scale, 3 / scale]); ctx.strokeStyle = d.kind === 'sambox' ? '#8a4dff' : colorFor(curLabel()); ctx.lineWidth = lw;
    ctx.strokeRect(Math.min(d.x0, d.x1), Math.min(d.y0, d.y1), Math.abs(d.x1 - d.x0), Math.abs(d.y1 - d.y0)); ctx.setLineDash([]);
  }
  if (S.poly) {
    ctx.strokeStyle = colorFor(curLabel()); ctx.lineWidth = lw; ctx.beginPath();
    S.poly.pts.forEach((p, k) => k ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]));
    if (S.poly.cursor) ctx.lineTo(...S.poly.cursor); ctx.stroke();
    S.poly.pts.forEach((p, k) => { ctx.fillStyle = k ? '#fff' : '#ffd400'; ctx.beginPath(); ctx.arc(p[0], p[1], 4 / scale, 0, 7); ctx.fill(); });
  }
  if (S.sam) {
    if (S.sam.result) {
      ctx.fillStyle = 'rgba(138,77,255,.35)'; ctx.strokeStyle = '#8a4dff'; ctx.lineWidth = lw; ctx.beginPath();
      S.sam.result.polygon.forEach((p, k) => k ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.closePath(); ctx.fill(); ctx.stroke();
    }
    (S.sam.points || []).forEach(p => { ctx.fillStyle = p[2] ? '#30d158' : '#ff453a'; ctx.beginPath(); ctx.arc(p[0], p[1], 5 / scale, 0, 7); ctx.fill(); ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5 / scale; ctx.stroke(); });
  }
}

// ------------------------------------------------------------------ mouse
function setTool(t) {
  if (S.mode === 'manual' && (t === 'sam' || t === 'sambox')) return;
  if (S.poly) S.poly = null; if (S.sam && t !== 'sam') S.sam = null;
  S.tool = t; $$('.tools [data-tool]').forEach(b => b.classList.toggle('on', b.dataset.tool === t));
  cv.style.cursor = t === 'select' ? 'default' : 'crosshair';
  status({ select: 'Select: click to select, drag to move, handles to resize. Click a dashed suggestion to accept it.',
    box: 'Box: drag to draw.', polygon: 'Polygon: click to add points, click the first point / Enter / double-click to close.',
    sam: 'Smart click: click on an object; add more clicks to refine (Shift-click excludes). Enter accepts.',
    sambox: 'Smart box: drag a rough box around an object – SAM snaps the outline.' }[t]);
  draw();
}
$$('.tools [data-tool]').forEach(b => b.onclick = () => setTool(b.dataset.tool));
cv.addEventListener('contextmenu', e => e.preventDefault());

cv.addEventListener('mousedown', e => {
  if (!S.img) return;
  const [x, y] = toImg(e);
  if (e.button === 1 || (e.button === 0 && e.altKey)) { S.drag = { kind: 'pan', sx: e.clientX, sy: e.clientY, ox: S.view.ox, oy: S.view.oy }; return; }
  const t = S.tool;
  if (t === 'select') {
    const h = hitHandle(x, y);
    if (h) { snapshot(); S.drag = { kind: 'handle', h, i: S.sel, moved: false }; return; }
    const i = hitAnn(x, y);
    if (i >= 0) { S.sel = i; snapshot(); S.drag = { kind: 'move', i, x0: x, y0: y, orig: JSON.parse(JSON.stringify(S.anns[i])), moved: false }; renderLists(); draw(); return; }
    const s = hitSugg(x, y);
    if (s) { acceptSugg(s._id); return; }
    S.sel = -1; renderLists(); S.drag = { kind: 'pan', sx: e.clientX, sy: e.clientY, ox: S.view.ox, oy: S.view.oy }; draw(); return;
  }
  if (t === 'box' || t === 'sambox') { S.drag = { kind: t === 'box' ? 'newbox' : 'sambox', x0: x, y0: y, x1: x, y1: y }; return; }
  if (t === 'polygon') {
    if (!S.poly) S.poly = { pts: [] };
    const p0 = S.poly.pts[0];
    if (p0 && S.poly.pts.length >= 3 && Math.hypot(p0[0] - x, p0[1] - y) < 8 / S.view.scale) { closePoly(); return; }
    S.poly.pts.push([x, y]); draw(); return;
  }
  if (t === 'sam') {
    const neg = e.shiftKey || e.button === 2;
    if (!S.sam) S.sam = { points: [] };
    S.sam.points.push([x, y, neg ? 0 : 1]); samRun(); draw();
  }
});
window.addEventListener('mousemove', e => {
  if (!S.img || $('#view-annotate').classList.contains('hidden')) return;
  const [x, y] = toImg(e), d = S.drag;
  if (!d) {
    if (S.poly) { S.poly.cursor = [x, y]; draw(); }
    else if (S.tool === 'select' && e.target === cv) {
      const h = hitHandle(x, y), i = hitAnn(x, y);
      cv.style.cursor = h ? (typeof h.k === 'number' ? 'pointer' : h.k + '-resize') : i >= 0 ? 'move' : hitSugg(x, y) ? 'copy' : 'default';
      if (i !== S.hover) { S.hover = i; draw(); }
    }
    return;
  }
  if (d.kind === 'pan') { S.view.ox = d.ox + e.clientX - d.sx; S.view.oy = d.oy + e.clientY - d.sy; draw(); return; }
  if (d.kind === 'newbox' || d.kind === 'sambox') { d.x1 = Math.min(Math.max(x, 0), S.img.width); d.y1 = Math.min(Math.max(y, 0), S.img.height); draw(); return; }
  if (d.kind === 'move') {
    const a = S.anns[d.i], dx = x - d.x0, dy = y - d.y0; d.moved = true;
    a.bbox = [d.orig.bbox[0] + dx, d.orig.bbox[1] + dy, d.orig.bbox[2], d.orig.bbox[3]];
    if (a.points) a.points = d.orig.points.map(p => [p[0] + dx, p[1] + dy]);
    draw(); return;
  }
  if (d.kind === 'handle') {
    const a = S.anns[d.i]; d.moved = true;
    if (typeof d.h.k === 'number') { a.points[d.h.k] = [x, y]; a.bbox = polyBBox(a.points); }
    else {
      let [bx, by, bw, bh] = a.bbox; let x2 = bx + bw, y2 = by + bh;
      if (d.h.k.includes('w')) bx = x; if (d.h.k.includes('e')) x2 = x;
      if (d.h.k.includes('n')) by = y; if (d.h.k.includes('s')) y2 = y;
      a.bbox = [Math.min(bx, x2), Math.min(by, y2), Math.abs(x2 - bx), Math.abs(y2 - by)];
    }
    draw();
  }
});
window.addEventListener('mouseup', () => {
  const d = S.drag; S.drag = null; if (!d) return;
  if (d.kind === 'newbox') {
    const b = [Math.min(d.x0, d.x1), Math.min(d.y0, d.y1), Math.abs(d.x1 - d.x0), Math.abs(d.y1 - d.y0)];
    if (b[2] > 3 && b[3] > 3) addAnn({ label: curLabel(), type: 'bbox', bbox: b, points: null, source: 'manual', score: null });
    draw(); return;
  }
  if (d.kind === 'sambox') {
    const b = [Math.min(d.x0, d.x1), Math.min(d.y0, d.y1), Math.max(d.x0, d.x1), Math.max(d.y0, d.y1)];
    if (b[2] - b[0] > 5 && b[3] - b[1] > 5) { S.sam = { box: b, points: [] }; samRun(); }
    draw(); return;
  }
  if (d.kind === 'move' || d.kind === 'handle') {
    if (d.moved) { markEdited(S.anns[d.i]); act(); renderLists(); }
    else S.undo.pop();   // click without movement: no undo entry
  }
});
cv.addEventListener('dblclick', () => { if (S.poly) closePoly(); });
function closePoly() {
  const pts = S.poly.pts; S.poly = null;
  // a double-click adds a duplicate last point; remove near-duplicates
  const clean = pts.filter((p, k) => !k || Math.hypot(p[0] - pts[k - 1][0], p[1] - pts[k - 1][1]) > 1);
  if (clean.length >= 3) addAnn({ label: curLabel(), type: 'polygon', bbox: polyBBox(clean), points: clean, source: 'manual', score: null });
  draw();
}

// ------------------------------------------------------------------ keyboard
window.addEventListener('keydown', e => {
  if ($('#view-annotate').classList.contains('hidden')) return;
  // a drop-down (model, sort) keeps the keyboard focus after a click: release it so shortcuts such as
  // Ctrl+Enter keep working (otherwise they silently went to the drop-down)
  if (document.activeElement.tagName === 'SELECT') document.activeElement.blur();
  if (['INPUT', 'TEXTAREA'].includes(document.activeElement.tagName) && !['checkbox', 'range'].includes(document.activeElement.type)) return;
  const k = e.key, ctrl = e.ctrlKey || e.metaKey;
  if (ctrl && k.toLowerCase() === 'z') { e.preventDefault(); restore(S.undo, S.redo); return; }
  if (ctrl && k.toLowerCase() === 'y') { e.preventDefault(); restore(S.redo, S.undo); return; }
  if (ctrl && k.toLowerCase() === 's') { e.preventDefault(); save(); return; }
  if (ctrl && k === 'Enter') { e.preventDefault(); acceptAll(); return; }
  if (k === 'Enter') {
    e.preventDefault();
    if (S.poly) closePoly(); else if (S.sam) samAccept(); else done();
    return;
  }
  if (k === 'Escape') {
    if (S.poly) S.poly = null; else if (S.sam) S.sam = null; else if (S.sugg.length) rejectAll(); else S.sel = -1;
    renderLists(); draw(); return;
  }
  if ((k === 'Delete' || k === 'Backspace') && !ctrl) {
    e.preventDefault();
    if (S.poly && S.poly.pts.length) { S.poly.pts.pop(); draw(); } else removeAnn(S.sel);
    return;
  }
  if (k === ' ') { e.preventDefault(); detect(); return; }
  if (/^[1-9]$/.test(k)) { chooseClass(+k - 1); return; }
  const map = { v: 'select', b: 'box', p: 'polygon', s: 'sam', r: 'sambox' };
  if (map[k.toLowerCase()] && !ctrl) { setTool(map[k.toLowerCase()]); return; }
  if (k.toLowerCase() === 'f') fit();
  if (k === 'ArrowRight' || k.toLowerCase() === 'd') go(1);
  if (k === 'ArrowLeft' || k.toLowerCase() === 'a') go(-1);
});

// ------------------------------------------------------------------ save / navigate
async function save(statusValue) {
  if (S.sam?.result) samAccept();
  const body = { annotations: S.anns.map(a => ({ label: a.label, type: a.type, bbox: a.bbox, points: a.points, source: a.source, score: a.score })) };
  if (statusValue) body.status = statusValue;
  const r = await api(`/images/${S.image.id}/annotations`, { method: 'PUT', body });
  S.dirty = false; S.image.status = r.image.status;
  const li = S.images[S.idx]; if (li) { li.status = r.image.status; li.n_annotations = r.annotations.length; }
  toast(`Saved ${r.annotations.length} annotations`);
  return r;
}
async function done() {
  const dur = (performance.now() - S.t0) / 1000;
  // safeguards found in the user study (report §5.4): un-accepted suggestions and empty "done" images
  const pending = visibleSugg().length;
  if (pending && !S.anns.length) {
    if (!confirm(`${pending} AI suggestion(s) are not accepted yet (dashed boxes).\nOK = accept them all and save · Cancel = go back and check them`)) return;
    acceptAll();
  } else if (pending && !confirm(`${pending} AI suggestion(s) are still dashed and will be discarded.\nOK = save without them · Cancel = go back`)) return;
  if (!S.anns.length && !confirm('This image has no annotations. Mark it as done anyway (= no objects in this image)?')) return;
  await save('done');
  await api('/sessions', { method: 'POST', body: { image_id: S.image.id, mode: S.mode, duration_s: +dur.toFixed(2), n_final: S.anns.length, ...S.m } });
  go(1, true);
}
$('#btn-save').onclick = () => save();
$('#btn-done').onclick = done;
async function go(delta, skipCheck = false) {
  if (!skipCheck && S.dirty && !confirm('You have unsaved changes. Leave this image anyway?')) return;
  const n = S.idx + delta;
  if (n < 0 || n >= S.images.length) { toast(delta > 0 ? 'Last image reached 🎉' : 'First image'); if (delta > 0) location.hash = `#/p/${S.project.id}`; return; }
  location.hash = `#/p/${S.project.id}/i/${S.images[n].id}`;
}
$('#btn-prev').onclick = () => go(-1);
$('#btn-next').onclick = () => go(1);
window.addEventListener('beforeunload', e => { if (S.dirty) { e.preventDefault(); e.returnValue = ''; } });

function status(t) { $('#statusbar').textContent = t; }
setInterval(() => { if (!$('#view-annotate').classList.contains('hidden') && S.t0) $('#timer').textContent = ((performance.now() - S.t0) / 1000).toFixed(1) + ' s'; }, 100);

// ------------------------------------------------------------------ boot
(async () => {
  try { const h = await api('/health'); $('#health').textContent = `${h.models.length} detectors + ${h.sam} · ${h.device}`; }
  catch (_) { $('#health').textContent = 'backend offline'; }
  setTool('select'); route();
})();
