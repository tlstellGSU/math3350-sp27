// Step-through animations. Each figure is one SVG whose layers carry ids like
// NAME--anim-FIRST-LAST-i: the layer is visible from step FIRST to step LAST.
// The SVG is fetched only when the player comes near the screen, or on first use.
(() => {
  const typeset = el => window.MathJax && MathJax.typesetPromise ? MathJax.typesetPromise([el]).catch(() => {}) : null;
  const slow = matchMedia('(prefers-reduced-motion: reduce)').matches;

  function setup(box) {
    const caps = JSON.parse(box.dataset.caps), n = caps.length;
    const stage = box.querySelector('.stage'), range = box.querySelector('input[type=range]');
    const count = box.querySelector('.count'), cap = box.querySelector('.cap');
    const play = box.querySelector('[data-act=play]');
    let layers = null, loading = null, step = n - 1, timer = null;

    function load() {
      const tpl = box.querySelector('template.anim-svg');
      const source = () => tpl ? Promise.resolve(tpl.content.querySelector('svg'))   // inline: works from file:// too
        : fetch(box.dataset.src).then(r => {
            if (!r.ok) throw new Error(r.status);
            return r.text();
          }).then(text => new DOMParser().parseFromString(text, 'image/svg+xml').documentElement);
      if (!loading) loading = source().then(svg => {
        if (!svg) throw new Error('no SVG');
        if (svg.nodeName !== 'svg') throw new Error('not an SVG');
        const img = stage.querySelector('img');
        svg.setAttribute('role', 'img');
        if (img) svg.setAttribute('aria-label', img.alt);
        layers = [...svg.querySelectorAll('[id*="--anim-"]')].map(el => {
          const m = el.id.match(/--anim-(\d+)-(\d+)-/);
          return {el, a: +m[1], b: +m[2]};
        });
        stage.replaceChildren(document.importNode(svg, true));
        layers = layers.map(l => ({...l, el: stage.querySelector('#' + CSS.escape(l.el.id))}));
        box.classList.add('ready');
        draw();
      }).catch(() => { box.classList.add('failed'); cap.textContent = 'The animation could not be loaded. The picture shows its last step.'; });
      return loading;
    }

    function draw() {
      if (layers) for (const l of layers) l.el.style.display = (l.a <= step && step <= l.b) ? '' : 'none';
      range.value = step + 1;
      count.textContent = `${step + 1} / ${n}`;
      cap.innerHTML = caps[step];
      typeset(cap);
    }

    async function go(k) {
      await load();
      step = Math.max(0, Math.min(n - 1, k));
      draw();
    }

    function stop() { clearInterval(timer); timer = null; play.textContent = 'Play'; }

    async function toggle() {
      if (timer) return stop();
      await load();
      if (step >= n - 1) step = -1;
      play.textContent = 'Pause';
      const tick = () => { if (step >= n - 1) return stop(); step++; draw(); };
      tick();
      timer = setInterval(tick, slow ? 2600 : 1600);
    }

    box.addEventListener('click', e => {
      const act = e.target.closest('button')?.dataset.act;
      if (!act) return;
      if (act === 'play') return toggle();
      stop();
      go(act === 'first' ? 0 : act === 'prev' ? step - 1 : step + 1);
    });
    range.addEventListener('input', () => { stop(); go(range.value - 1); });
    box.addEventListener('keydown', e => {
      if (e.target === range) return;
      if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
        e.preventDefault(); stop(); go(step + (e.key === 'ArrowRight' ? 1 : -1));
      }
    });
    if ('IntersectionObserver' in window) {
      const io = new IntersectionObserver(es => { if (es.some(x => x.isIntersecting)) { io.disconnect(); load(); } }, {rootMargin: '400px'});
      io.observe(box);
    }
  }

  document.querySelectorAll('.player').forEach(setup);
})();
