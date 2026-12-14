/* Smart Waste-Sorting Assistant - in-browser inference with ONNX Runtime Web.
   Models are read from ../models/ (deploy_config.json + .onnx files), or from ?models=<folder url>,
   or loaded by hand with the file picker shown when they are missing. */
(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const ORT_VERSION = '1.20.1';
  ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
  ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 1);

  const BINS = {
    paper:   { state: 'paper',   name: 'Paper and cardboard container', tip: 'Clean, dry paper and flattened boxes. Greasy or food-stained paper goes to mixed waste.' },
    plastic: { state: 'pack',    name: 'Plastic and metal packaging container', tip: 'Empty bottles, containers, bags and film. Rinse them if they are dirty.' },
    metal:   { state: 'pack',    name: 'Plastic and metal packaging container', tip: 'Cans, tins, foil and metal lids, emptied first.' },
    glass:   { state: 'glass',   name: 'Glass container', tip: 'Bottles and jars only. No window glass, mirrors, ceramics or light bulbs.' },
    e_waste: { state: 'battery', name: 'Battery collection box', tip: 'Never put batteries in a household bin. Shops and waste sites have collection boxes.' },
    organic: { state: 'bio',     name: 'Food and bio waste container', tip: 'Food scraps, peels and coffee grounds, without plastic bags.' },
    general: { state: 'mixed',   name: 'Mixed municipal waste', tip: 'Dirty, mixed-material or non-recyclable items.' },
    reject:  { state: 'none',    name: 'This doesn’t look like a waste item', tip: 'Take a closer photo of a single item on a plain background.' },
  };
  const LABEL = { paper: 'Paper', plastic: 'Plastic', metal: 'Metal', glass: 'Glass', e_waste: 'Battery (e-waste)',
                  organic: 'Organic', general: 'Mixed waste', reject: 'Not a waste item' };

  let cfg = null, specs = [], files = null;           // files: Map name -> File when loaded by hand
  const sessions = new Map();
  let currentImage = null;

  const params = new URLSearchParams(location.search);
  const base = (params.get('models') || '../models/').replace(/\/?$/, '/');

  function setStatus(text, error = false) {
    $('status').textContent = text;
    $('status').classList.toggle('error', error);
  }

  async function loadConfig() {
    try {
      const r = await fetch(base + 'deploy_config.json', { cache: 'no-cache' });
      if (!r.ok) throw new Error(r.status);
      useConfig(await r.json());
    } catch (e) {
      setStatus('Model files not found.', true);
      $('loader').hidden = false;
      $('model').innerHTML = '<option>No models loaded</option>';
    }
  }

  function useConfig(c) {
    cfg = c;
    specs = (c.models && c.models.length) ? c.models
      : [{ name: 'Final model', file: 'waste_clip_int8.onnx', input_size: c.input_size, threshold: c.threshold }];
    if (files) specs = specs.filter((s) => files.has(s.file));
    const sel = $('model');
    sel.innerHTML = specs.map((s, i) => `<option value="${i}">${s.name.replace(/ - final$/, '')}</option>`).join('');
    sel.disabled = specs.length < 2;
    setStatus(specs.length ? 'Ready. Add a photo to start.' : 'No model files match deploy_config.json.', !specs.length);
    if (specs.length) getSession(specs[0]).catch(() => {});     // warm up the default model
  }

  async function getSession(spec) {
    if (sessions.has(spec.file)) return sessions.get(spec.file);
    const src = files ? new Uint8Array(await files.get(spec.file).arrayBuffer()) : base + spec.file;
    const p = ort.InferenceSession.create(src, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    sessions.set(spec.file, p);
    try { return await p; } catch (e) { sessions.delete(spec.file); throw e; }
  }

  /* same preprocessing as training: short side -> 256, centre crop 256, resize to input size, [0,1] NCHW */
  function toTensor(img, size) {
    const S = 256;
    const w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
    const side = Math.min(w, h);
    const c1 = document.createElement('canvas'); c1.width = c1.height = S;
    const x1 = c1.getContext('2d'); x1.imageSmoothingEnabled = true; x1.imageSmoothingQuality = 'high';
    x1.drawImage(img, (w - side) / 2, (h - side) / 2, side, side, 0, 0, S, S);
    const c2 = document.createElement('canvas'); c2.width = c2.height = size;
    const x2 = c2.getContext('2d'); x2.imageSmoothingEnabled = true; x2.imageSmoothingQuality = 'high';
    x2.drawImage(c1, 0, 0, size, size);
    const px = x2.getImageData(0, 0, size, size).data;
    const n = size * size, out = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) {
      out[i] = px[i * 4] / 255; out[n + i] = px[i * 4 + 1] / 255; out[2 * n + i] = px[i * 4 + 2] / 255;
    }
    return new ort.Tensor('float32', out, [1, 3, size, size]);
  }

  async function classify() {
    if (!currentImage || !specs.length) return;
    const spec = specs[+$('model').value || 0];
    setStatus('Thinking…');
    try {
      const session = await getSession(spec);
      const t0 = performance.now();
      const out = await session.run({ image: toTensor(currentImage, spec.input_size) });
      const ms = performance.now() - t0;
      const probs = Array.from(out.probs.data);
      showAnswer(probs, spec, ms);
      setStatus('Done. Try another photo or switch the model.');
    } catch (e) {
      console.error(e);
      setStatus('The model could not run on this photo. Try another image or reload the page.', true);
    }
  }

  function showAnswer(probs, spec, ms) {
    const classes = cfg.classes;
    const order = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
    const [bestP, bestI] = order[0];
    const best = classes[bestI];
    const answer = $('answer');
    if (bestP < spec.threshold) {
      answer.dataset.state = 'unsure';
      $('bin-name').textContent = 'I’m not sure';
      $('bin-tip').textContent = `My best guess is ${LABEL[best].toLowerCase()}, at ${(bestP * 100).toFixed(0)} % confidence. ` +
        'Try a closer, brighter photo of one item, or check your local rules.';
    } else {
      const b = BINS[best];
      answer.dataset.state = b.state;
      $('bin-name').textContent = b.name;
      $('bin-tip').textContent = b.tip;
    }
    $('top3').innerHTML = order.slice(0, 3).map(([p, i]) =>
      `<li><span class="lbl">${LABEL[classes[i]]}</span><span class="pct">${(p * 100).toFixed(1)} %</span>` +
      `<span class="bar" aria-hidden="true"><span style="width:${(p * 100).toFixed(1)}%"></span></span></li>`).join('');
    $('meta').textContent = `Model: ${spec.name.replace(/ - final$/, '')}. Answers only above ${(spec.threshold * 100).toFixed(0)} % confidence. Took ${ms.toFixed(0)} ms on this device.`;
    $('scores').hidden = false;
  }

  function loadFile(file) {
    if (!file || !file.type.startsWith('image/')) { setStatus('That file is not an image. Choose a JPG, PNG or HEIC photo.', true); return; }
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      currentImage = img;
      $('preview').src = url; $('preview').hidden = false; $('preview').alt = 'Your photo';
      $('drop').classList.add('has-image');
      classify();
    };
    img.onerror = () => setStatus('This browser cannot open that image format. Try a JPG or PNG.', true);
    img.src = url;
  }

  // input wiring
  $('file').addEventListener('change', (e) => loadFile(e.target.files[0]));
  const drop = $('drop');
  drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('file').click(); } });
  ['dragenter', 'dragover'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
  drop.addEventListener('drop', (e) => loadFile(e.dataTransfer.files[0]));
  window.addEventListener('paste', (e) => {
    const item = [...(e.clipboardData || {}).items || []].find((i) => i.type.startsWith('image/'));
    if (item) loadFile(item.getAsFile());
  });
  $('model').addEventListener('change', classify);
  $('model-files').addEventListener('change', async (e) => {
    files = new Map([...e.target.files].map((f) => [f.name, f]));
    const conf = files.get('deploy_config.json');
    if (!conf) { setStatus('Include deploy_config.json in the selection.', true); return; }
    sessions.clear();
    useConfig(JSON.parse(await conf.text()));
    $('loader').hidden = !!specs.length;
    if (currentImage) classify();
  });

  // optional: external-test numbers written by the pipeline (models/external_results.json)
  fetch(base + 'external_results.json').then((r) => (r.ok ? r.json() : null)).then((j) => {
    if (!j) return;
    document.querySelectorAll('[data-ext]').forEach((td) => {
      const v = j[td.dataset.ext]; if (v != null) td.textContent = (+v).toFixed(3);
    });
  }).catch(() => {});

  loadConfig();
})();
