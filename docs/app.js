'use strict';
{
const $ = id => document.getElementById(id);
const EXEMPLES = [['bouteille', 'Bouteille en plastique'], ['canette', 'Canette dans l’herbe'], ['gobelets', 'Gobelets en plastique'],
  ['canettes-rochers', 'Canettes entre des rochers'], ['sachet', 'Emballage plastique'], ['brique', 'Brique de boisson et pailles']];
const nf = new Intl.NumberFormat('fr-FR', { maximumFractionDigits: 1 });
const pct = v => `${Math.round(v * 100)} %`;
const toile = $('toile'), ctx = toile.getContext('2d', { willReadFrequently: true });
let desc, worker, photo = null, resultat = null, id = 0, demande = 0;

const classe = nom => desc.classes[nom] || { label: nom, color: [120, 120, 120] };
const rgb = (c, a = 1) => `rgba(${c.join(',')},${a})`;

function etat(texte, avance = null) {
  $('etat').hidden = !texte;
  $('message').textContent = texte || '';
  $('avance').hidden = avance === null;
  if (avance !== null) $('avance').value = avance;
}

function dessiner() {
  const { w, h, dets } = resultat, t = Math.max(w, h) / 640;
  ctx.putImageData(resultat.image, 0, 0);
  const calque = document.createElement('canvas'), c2 = calque.getContext('2d');
  for (const d of dets) if (d.mask && d.mask.w && d.mask.h) {
    const m = d.mask, im = c2.createImageData(calque.width = m.w, calque.height = m.h), col = classe(d.name).color;
    for (let i = 0; i < m.data.length; i++) if (m.data[i]) im.data.set([...col, 115], i * 4);
    c2.putImageData(im, 0, 0); ctx.drawImage(calque, m.x, m.y);
  }
  ctx.font = `600 ${15 * t}px Instrument, system-ui, sans-serif`; ctx.textBaseline = 'middle';
  for (const d of [...dets].reverse()) {
    const [x0, y0, x1, y1] = d.box, c = classe(d.name), txt = `${c.label} ${pct(d.score)}`;
    ctx.lineWidth = 3 * t; ctx.strokeStyle = rgb(c.color); ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    const lw = ctx.measureText(txt).width + 12 * t, lh = 23 * t;
    const lx = Math.max(0, Math.min(x0 - 1.5 * t, w - lw)), ly = y0 > lh ? y0 - lh : y0;
    ctx.fillStyle = rgb(c.color); ctx.fillRect(lx, ly, lw, lh);
    ctx.fillStyle = (c.color[0] * .3 + c.color[1] * .59 + c.color[2] * .11) > 125 ? '#000' : '#fff';
    ctx.fillText(txt, lx + 6 * t, ly + lh / 2);
  }
}

function bilan() {
  const { dets, covered, ms } = resultat, compte = {};
  for (const d of dets) compte[d.name] = (compte[d.name] || 0) + 1;
  $('nombre').textContent = dets.length;
  $('unite').textContent = dets.length > 1 ? 'déchets trouvés' : 'déchet trouvé';
  $('liste').replaceChildren(...Object.entries(compte).sort((a, b) => b[1] - a[1]).map(([nom, n]) => {
    const li = document.createElement('li'), i = document.createElement('i'), b = document.createElement('b');
    i.style.background = rgb(classe(nom).color); b.textContent = n; li.append(i, classe(nom).label, b); return li;
  }));
  const infos = [];
  if (!dets.length) infos.push('Baissez la certitude minimale pour voir les hypothèses plus fragiles.');
  else if (covered !== null) infos.push(`${nf.format(covered * 100)} % de la photo couverte.`);
  infos.push(`Analyse en ${nf.format(ms / 1000)} s sur votre appareil.`);
  $('mesures').textContent = infos.join(' ');
  toile.setAttribute('aria-label', `Photo analysée : ${dets.length} ${$('unite').textContent}`);
}

function recu({ data: m }) {
  if (m.type === 'progress') return etat('Chargement du modèle', m.value);
  if (m.id !== id) return;
  if (m.type === 'running') return etat('Analyse en cours');
  if (m.type === 'error') { console.error(m.message); $('telecharger').disabled = true; return etat('L’analyse a échoué. Rechargez la page ou essayez une autre photo.'); }
  resultat = { ...m, image: m.image ? new ImageData(m.image, m.w, m.h) : resultat.image };
  etat(''); $('telecharger').disabled = false;
  dessiner(); bilan();
}

const reglages = () => ({ conf: +$('conf').value, iou: desc.iou });
function analyser() {
  if (!photo) return;
  const key = $('modele').value;
  resultat = null; $('telecharger').disabled = true;
  etat('Analyse en cours');
  worker.postMessage({ type: 'run', id: ++id, key, model: desc.models[key], rgba: photo.data, w: photo.width, h: photo.height, condition: $('condition').value, ...reglages() });
}

async function ouvrir(source, exemple = null) {
  const moi = ++demande;
  try {
    const img = new Image(), url = typeof source === 'string' ? source : URL.createObjectURL(source);
    img.src = url;
    try { await img.decode(); } finally { if (url !== source) URL.revokeObjectURL(url); }
    if (moi !== demande) return;
    const k = Math.min(1, desc.max_side / Math.max(img.naturalWidth, img.naturalHeight));
    toile.width = Math.round(img.naturalWidth * k); toile.height = Math.round(img.naturalHeight * k);
    ctx.imageSmoothingQuality = 'high'; ctx.drawImage(img, 0, 0, toile.width, toile.height);
    photo = ctx.getImageData(0, 0, toile.width, toile.height);
    document.querySelectorAll('#exemples button').forEach(b => b.setAttribute('aria-pressed', b.dataset.nom === exemple));
    analyser();
  } catch (e) {
    console.error(e);
    if (moi === demande) etat('Cette image ne s’ouvre pas. Essayez une photo JPG ou PNG.');
  }
}

function barres(cible, lignes) {
  $(cible).replaceChildren(...lignes.map(([nom, v]) => {
    const d = document.createElement('div'), s = document.createElement('span'), b = document.createElement('b');
    s.style.width = `${v * 100}%`; b.textContent = pct(v); d.append(nom, s, b); return d;
  }));
}

function scores() {
  const m = desc.models[$('modele').value].metrics;
  if (!m) return;
  $('phrase').textContent = `Mesuré sur ${m.n_images} photos jamais vues pendant l’entraînement : ${pct(m.precision)} des déchets annoncés sont corrects, et ${pct(m.recall)} des déchets présents sont retrouvés.`;
  barres('ap', Object.entries(m.ap50).sort((a, b) => b[1] - a[1]).map(([c, v]) => [classe(c).label, v]));
  barres('tailles', [['Grands', 'large'], ['Moyens', 'medium'], ['Petits', 'small']].map(([l, k]) => [l, m.recall_by_size[k]]));
}

async function demarrer() {
  const r = await fetch('model/model.json');
  if (!r.ok) throw new Error('model.json : HTTP ' + r.status);
  desc = await r.json();
  worker = new Worker('worker.js'); worker.onmessage = recu;
  worker.onerror = e => { console.error(e.message); etat('Votre navigateur ne peut pas lancer le modèle. Essayez une version récente de Chrome, Firefox ou Safari.'); };
  $('conf').value = desc.conf;
  const voirConf = () => { $('confv').textContent = pct(+$('conf').value); };
  voirConf();
  $('modele').append(...Object.entries(desc.models).map(([k, m]) => new Option(m.label, k, k === desc.default, k === desc.default)));
  $('choixmodele').hidden = Object.keys(desc.models).length < 2;
  scores();
  $('exemples').append(...EXEMPLES.map(([nom, alt]) => {
    const b = document.createElement('button'), i = new Image();
    b.type = 'button'; b.dataset.nom = nom; i.src = `exemples/${nom}.jpg`; i.alt = alt; b.append(i);
    b.onclick = () => ouvrir(i.src, nom); return b;
  }));
  $('conf').oninput = () => { voirConf(); if (resultat) worker.postMessage({ type: 'decode', id, ...reglages() }); };
  $('condition').onchange = analyser;
  $('modele').onchange = () => { scores(); analyser(); };
  for (const f of ['fichier', 'camera']) $(f).onchange = e => { if (e.target.files[0]) ouvrir(e.target.files[0]); e.target.value = ''; };
  addEventListener('paste', e => { const f = [...e.clipboardData.files].find(f => f.type.startsWith('image/')); if (f) ouvrir(f); });
  const scene = $('scene');
  addEventListener('dragover', e => { e.preventDefault(); scene.classList.add('survol'); });
  addEventListener('dragleave', e => { if (!e.relatedTarget) scene.classList.remove('survol'); });
  addEventListener('drop', e => { e.preventDefault(); scene.classList.remove('survol'); const f = e.dataTransfer.files[0]; if (f) ouvrir(f); });
  $('telecharger').onclick = () => toile.toBlob(b => {
    const a = document.createElement('a'); a.href = URL.createObjectURL(b); a.download = 'ecovision.jpg'; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }, 'image/jpeg', .92);
  ouvrir(`exemples/${EXEMPLES[0][0]}.jpg`, EXEMPLES[0][0]);
}
demarrer().catch(e => { console.error(e); etat('Le modèle ne se charge pas. Rechargez la page.'); });
}
