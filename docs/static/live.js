// Runs Python boxes in the page with Pyodide, inside a web worker so that Stop always works.
(() => {
  const menu = document.getElementById('menu');
  menu.onclick = () => menu.setAttribute('aria-expanded', String(document.body.classList.toggle('nav-open')));

  const version = document.body.dataset.pyodide;
  if (!version) return;
  const status = document.getElementById('py-status');
  const cells = [];
  let worker = null, pending = null, chain = Promise.resolve(), generation = 0;

  function startWorker() {
    worker = new Worker('static/worker.js?v=' + version, {type: 'module'});
    worker.onmessage = ({data}) => {
      if (data.type === 'status') status.textContent = data.text;
      else if (data.type === 'done' && pending) { const p = pending; pending = null; p(data); }
    };
    worker.onerror = () => {
      worker = null;
      status.textContent = 'Python could not start.';
      if (pending) { const p = pending; pending = null;
        p({error: 'Python could not start. Check your connection and try again, or download the notebook.', items: []}); }
    };
  }

  function stopAll() {
    generation++;
    if (worker) worker.terminate();
    worker = null;
    cells.forEach(k => { k.ran = false; });
    status.textContent = 'Stopped. Variables were cleared.';
    if (pending) { const p = pending; pending = null; p({error: 'Stopped.', items: []}); }
  }

  function execute(code) {
    if (!worker) startWorker();
    return new Promise(res => { pending = res; worker.postMessage({code, version}); });
  }

  function show(cell, r) {
    cell.out.replaceChildren();
    for (const it of r.items) {
      if (it.kind === 'image') {
        const img = new Image(); img.src = 'data:image/png;base64,' + it.data;
        img.alt = 'Plot produced by the code above'; cell.out.append(img);
      } else {
        const pre = document.createElement('pre'); pre.textContent = it.data;
        cell.out.append(pre);
      }
    }
    if (r.error) {
      const pre = document.createElement('pre'); pre.className = 'err'; pre.textContent = r.error;
      cell.out.append(pre);
      if (/NameError/.test(r.error) && !cell.error) {
        const p = document.createElement('p'); p.className = 'quiet';
        p.textContent = 'This box may use names from the boxes above it. Run those first, or use "Run all examples".';
        cell.out.append(p);
      }
    }
    if (!r.items.length && !r.error) {
      const p = document.createElement('p'); p.className = 'quiet'; p.textContent = 'Finished, with no output.';
      cell.out.append(p);
    }
    cell.ran = !r.error;
  }

  async function runOne(cell) {
    cell.box.classList.add('running');
    const r = await execute(cell.get());
    cell.box.classList.remove('running');
    show(cell, r);
    if (worker && !r.error) status.textContent = 'Python is ready.';
    return !r.error;
  }

  // Definitions earlier on the page run first if they have not run yet.
  function run(cell) {
    const g = generation;
    chain = chain.then(async () => {
      for (const s of cells) {
        if (s === cell || g !== generation) break;
        if (s.setup && !s.ran && !(await runOne(s))) return;
      }
      if (g === generation) await runOne(cell);
    });
    return chain;
  }

  function button(text, fn) {
    const b = document.createElement('button'); b.type = 'button'; b.textContent = text; b.onclick = fn; return b;
  }

  document.querySelectorAll('pre.live').forEach((pre, i) => {
    const original = pre.textContent.replace(/\n$/, '');
    const cell = {start: pre.classList.contains('start'), setup: pre.classList.contains('setup') || pre.classList.contains('start'), exercise: pre.classList.contains('exercise'),
                  check: pre.classList.contains('check'), error: pre.classList.contains('error'), ran: false};
    const box = cell.box = document.createElement('div');
    box.className = 'cell' + (cell.exercise ? ' exercise' : '') + (cell.check ? ' check' : '') + (cell.error ? ' error' : '');
    const bar = document.createElement('div'); bar.className = 'cellbar';
    const label = document.createElement('span');
    label.textContent = cell.exercise ? 'Your turn' : cell.check ? 'Check your work' : cell.start ? 'Start of your notebook' : cell.setup ? 'Setup' : 'Python';
    bar.append(label, button('Run', () => run(cell)), button('Stop', stopAll), button('Reset', () => {
      cell.set(original); cell.out.replaceChildren(); cell.ran = false; sliders.forEach(s => s.sync());
    }));
    bar.children[1].className = 'primary'; bar.children[2].className = 'stop';
    const host = document.createElement('div');
    cell.out = document.createElement('div'); cell.out.className = 'out'; cell.out.setAttribute('aria-live', 'polite');
    const saved = pre.nextElementSibling;             // output computed when the page was built
    if (saved && saved.classList.contains('saved')) { cell.out.append(...saved.childNodes); saved.remove(); }

    const sliders = [];
    const panel = document.createElement('div'); panel.className = 'sliders';
    const re = /^(\w+)(\s*=\s*)([-\d._]+)(\s*#@ slider )([-\d.]+) ([-\d.]+) ([-\d.]+)/gm;
    for (const m of original.matchAll(re)) {
      const [, name, , value, , lo, hi, step] = m;
      const lab = document.createElement('label'), inp = document.createElement('input'), val = document.createElement('output');
      inp.type = 'range'; inp.min = lo; inp.max = hi; inp.step = step; inp.value = value; val.textContent = value;
      const decimals = Math.max((value.split('.')[1] || '').length, (step.split('.')[1] || '').length);
      const line = new RegExp('^(' + name + '\\s*=\\s*)([-\\d._]+)(\\s*#@ slider )', 'm');
      inp.oninput = () => { val.textContent = Number(inp.value).toFixed(decimals); };
      inp.onchange = () => { cell.set(cell.get().replace(line, (_, a, b, d) => a + Number(inp.value).toFixed(decimals) + d)); run(cell); };
      sliders.push({sync: () => { inp.value = value; val.textContent = value; }});
      lab.append(name + ' ', inp, val); panel.append(lab);
    }

    box.append(bar); if (sliders.length) box.append(panel); box.append(host, cell.out);
    pre.replaceWith(box);
    if (window.CodeMirror) {
      const cm = CodeMirror(host, {value: original, mode: 'python', indentUnit: 4, viewportMargin: Infinity,
        extraKeys: {'Shift-Enter': () => run(cell), Tab: e => e.somethingSelected() ? e.indentMore() : e.execCommand('insertSoftTab'),
                    'Shift-Tab': 'indentLess', Esc: e => e.getInputField().blur()}});
      cm.getInputField().setAttribute('aria-label', label.textContent + ' code box ' + (i + 1) + '. Press Escape to leave the editor.');
      cell.get = () => cm.getValue(); cell.set = v => cm.setValue(v);
    } else {
      const ta = document.createElement('textarea'); ta.value = original; ta.rows = original.split('\n').length; ta.spellcheck = false;
      ta.setAttribute('aria-label', 'Code box ' + (i + 1));
      ta.onkeydown = e => { if (e.shiftKey && e.key === 'Enter') { e.preventDefault(); run(cell); } };
      host.append(ta); cell.get = () => ta.value; cell.set = v => { ta.value = v; };
    }
    cells.push(cell);
  });

  document.getElementById('run-all').onclick = () => cells.filter(k => !k.exercise && !k.check).forEach(run);
})();
