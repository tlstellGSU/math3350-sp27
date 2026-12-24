// Print copies of the course pages as PDFs for the class page (iCollege).
// Needs: Node.js with the playwright package and its Chromium browser
//   (npm install playwright && npx playwright install chromium, in any folder;
//   point NODE_PATH at that folder's node_modules).
// Usage: python3 build.py, then serve docs/ locally (python3 -m http.server 8000 -d docs), then
//   NODE_PATH=<folder>/node_modules node print_pdfs.js class_pdfs [stem ...]
// With no stems, prints every chapter, assignment, appendix, the project page and the schedule.
// Proofs and hints are opened in place. Quiz answers and practice solutions are moved to an
// "Answers and solutions" section at the end, with a pointer left where each one was.
// Links are rewritten to the live site, because relative links are dead inside a PDF.
const {chromium} = require('playwright');
const fs = require('fs'), path = require('path');
const yaml = fs.readFileSync(path.join(__dirname, 'course.yml'), 'utf8');
const SITE = 'https://tlstellgsu.github.io/math3350-sp27/';
const BASE = 'http://localhost:8000/';

function pages() {
  const out = [];
  const ch = [...yaml.matchAll(/- \{n: (\d+), file: ([\w-]+), title: "([^"]+)"/g)];
  for (const m of ch) out.push({stem: m[2], name: `Ch${m[1].padStart(2, '0')}_${m[3]}`});
  for (let k = 0; k <= 8; k++) out.push({stem: `assignment-${k}`, name: `Assignment_${k}`});
  const groups = [['Mathematical Background', 'A'], ['Computing Tools', 'B'], ['Course Resources', 'C']];
  for (const [g, letter] of groups) {
    const i = yaml.indexOf(`title: "${g}"`);
    const block = yaml.slice(i).split(/\n    title: /)[0];
    [...block.matchAll(/- \{file: ([\w-]+), title: "([^"]+)"\}/g)].forEach((m, j) =>
      out.push({stem: m[1], name: `Appendix_${letter}${j + 1}_${m[2]}`}));
  }
  out.push({stem: 'project', name: 'Team_Project'}, {stem: 'schedule', name: 'Schedule'});
  return out.map(p => ({...p, file: 'Math3350_S27_' + p.name.replace(/[^A-Za-z0-9]+/g, '_').replace(/_+$/, '') + '.pdf'}));
}

const PRINT_CSS = `
  @page { size: Letter; margin: 0.7in 0.6in 0.75in 0.6in; }
  html, body { background: #fff !important; }
  .topbar, #sidebar, .toc, .toolbar, .cellbar, .sliders, .pager, .skip, .toplinks, .quiet,
  .player .controls, .player .count, .player .cap, button, input, .btn { display: none !important; }
  .layout { display: block !important; }
  #main { overflow: visible !important; max-width: none !important; margin: 0 !important; padding: 0 !important; }
  mjx-container[display="true"] { overflow: visible !important; max-width: 100% !important; }
  pre, code { white-space: pre-wrap !important; overflow-wrap: anywhere !important; overflow: visible !important; }
  pre { font-size: 8.5pt !important; }
  a { overflow-wrap: anywhere; }
  pre.printcode { background: #f6f6f6; border: 1px solid #ddd; padding: 6px 8px; margin: 6px 0; }
  .table, table { overflow: visible !important; }
  table { font-size: 9pt; }
  .figure, .callout, .theorem, .algorithm, table, .saved img, img { break-inside: avoid; }
  h1, h2, h3, h4 { break-after: avoid; }
  img { max-width: 100% !important; height: auto !important; }
  .printnote { font-size: 9pt; color: #444; border: 1px solid #bbb; padding: 4px 8px; margin: 0 0 12px 0; }
  .moved { font-size: 9.5pt; font-style: italic; color: #333; margin: 2px 0 8px 0; }
  .answers h3 { break-after: avoid; margin-top: 14px; }
  .answers details, .answers .moved-body { margin-left: 0; }
`;

(async () => {
  const outdir = process.argv[2];
  const want = process.argv.slice(3);
  fs.mkdirSync(outdir, {recursive: true});
  const list = pages().filter(p => !want.length || want.includes(p.stem));
  const browser = await chromium.launch();
  const page = await browser.newPage({viewport: {width: 900, height: 1200}});
  const report = [];
  for (const p of list) {
    const errs = [];
    page.removeAllListeners('console'); page.removeAllListeners('pageerror');
    page.on('console', m => { if (m.type() === 'error') errs.push(m.text()); });
    page.on('pageerror', e => errs.push(String(e)));
    await page.goto(BASE + p.stem + '.html', {waitUntil: 'networkidle'});
    await page.evaluate(() => window.MathJax && MathJax.startup && MathJax.startup.promise);
    await page.emulateMedia({media: 'print'});
    await page.setViewportSize({width: 701, height: 1000});
    await page.addStyleTag({content: PRINT_CSS});
    const info = await page.evaluate(({SITE, url}) => {
      const main = document.querySelector('#main') || document.body;
      // a note at the top
      const note = document.createElement('p'); note.className = 'printnote';
      note.innerHTML = `Print copy of <a href="${url}">${url}</a>. Code boxes show their saved output; sliders, animations and the Run buttons work only on the website.`;
      const h1 = main.querySelector('h1');
      (h1 ? h1.parentNode : main).insertBefore(note, h1 ? h1.nextSibling : main.firstChild);
      // code editors: print the code as plain, wrapped text
      let editors = 0;
      document.querySelectorAll('.CodeMirror').forEach(w => {
        const code = w.CodeMirror ? w.CodeMirror.getValue() : w.innerText;
        const pre = document.createElement('pre'); pre.className = 'printcode';
        const c = document.createElement('code'); c.textContent = code; pre.appendChild(c);
        w.parentNode.replaceChild(pre, w); editors++;
      });
      // images: load now
      document.querySelectorAll('img').forEach(i => { i.loading = 'eager'; });
      // proofs and hints open in place
      const all = [...document.querySelectorAll('details')];
      let opened = 0, moved = 0;
      const answers = document.createElement('section'); answers.className = 'answers';
      answers.innerHTML = '<h2>Answers and solutions</h2>';
      let quizNo = 0; const quizIndex = new Map();
      document.querySelectorAll('.callout.quiz').forEach(q => quizIndex.set(q, ++quizNo));
      for (const d of all) {
        const s = (d.querySelector('summary')?.textContent || '').trim();
        if (!/^(Answer|Answers|Solution)$/.test(s)) { d.open = true; opened++; continue; }
        moved++;
        // a label for the moved block
        let label = '';
        const quiz = d.closest('.callout.quiz');
        if (quiz) {
          let h = quiz; while (h && !/^H[23]$/.test(h.tagName)) h = h.previousElementSibling || h.parentElement;
          label = `Check yourself ${quizIndex.get(quiz)}` + (h ? ` (after "${h.textContent.trim()}")` : '');
        } else {
          let e = d.previousElementSibling, k = 0;
          while (e && k < 40) {
            const st = e.querySelector ? e.querySelector(':scope > strong:first-child, :scope > p > strong:first-child') : null;
            const t = (st || e).textContent.trim();
            if (st && /^\d+\.$/.test(st.textContent.trim())) { label = 'Question ' + st.textContent.trim().slice(0, -1); let hh = e; while (hh && !/^H[23]$/.test(hh.tagName)) hh = hh.previousElementSibling; if (hh) label += ', ' + hh.textContent.trim(); break; }
            if (/^Problem \d+/.test(t)) { const b = e.querySelector && e.querySelector('strong'); const tt = (b ? b.textContent : t).replace(/\s+/g, ' ').trim(); label = (tt.match(/^Problem \d+(?: \([^)]*\))?/) || [tt.slice(0, 60)])[0]; break; }
            if (e.tagName === 'OL' || e.tagName === 'LI') { label = 'Practice ' + (e.tagName === 'OL' ? (e.getAttribute('start') || '') : ''); }
            if (/^H[23]$/.test(e.tagName)) { label = label || e.textContent.trim(); break; }
            e = e.previousElementSibling; k++;
          }
          if (!label) {
            const li = d.closest('li');
            if (li) { const ol = li.parentElement; label = 'Question ' + ([...ol.children].indexOf(li) + 1 + (parseInt(ol.getAttribute('start') || '1') - 1)); }
          }
          if (!label) label = 'Item';
        }
        const ptr = document.createElement('p'); ptr.className = 'moved';
        ptr.textContent = `${s}: see "Answers and solutions" at the end, item ${moved}.`;
        d.parentNode.insertBefore(ptr, d);
        const h = document.createElement('h3'); h.textContent = `${moved}. ${s}: ${label}`;
        const body = document.createElement('div'); body.className = 'moved-body';
        [...d.childNodes].forEach(c => { if (c.nodeName !== 'SUMMARY') body.appendChild(c); });
        answers.appendChild(h); answers.appendChild(body);
        d.remove();
      }
      if (moved) main.appendChild(answers);
      // absolute links
      let rel = 0;
      document.querySelectorAll('a[href]').forEach(a => {
        const h = a.getAttribute('href');
        if (/^(https?:|mailto:)/.test(h)) return;
        if (h.startsWith('#')) return;            // in-page anchors stay internal
        a.setAttribute('href', new URL(h, SITE + 'x').href); rel++;
      });
      return {opened, moved, rel, editors, detailsTotal: all.length};
    }, {SITE, url: SITE + p.stem + '.html'});
    // wait for every image
    await page.waitForFunction(() => [...document.images].every(i => i.complete && i.naturalWidth > 0), null, {timeout: 30000}).catch(() => {});
    await page.waitForTimeout(500);
    // shrink display equations that are wider than the text column
    const zoomed = await page.evaluate(() => {
      const out = [];
      document.querySelectorAll('span.math.display').forEach(sp => {
        const c = sp.querySelector('mjx-container'); if (!c) return;
        const avail = document.querySelector('#main').getBoundingClientRect().right - sp.getBoundingClientRect().left, need = c.scrollWidth;
        if (need > avail + 1) { const z = Math.max(0.55, (avail - 4) / need); sp.style.zoom = z; let tex = ''; try { tex = MathJax.startup.document.getMathItemsWithin(sp)[0].math.slice(0, 70); } catch (e) {} out.push(z.toFixed(2) + ' ' + tex); }
      });
      return out;
    });
    const chk = await page.evaluate(() => {
      const broken = [...document.images].filter(i => !i.naturalWidth).length;
      const merr = document.querySelectorAll('mjx-merror').length;
      const untyped = [...document.querySelectorAll('span.math')].filter(e => !e.querySelector('mjx-container')).length;
      const R = document.querySelector('#main').getBoundingClientRect().right;
      const wide = [...document.querySelectorAll('#main *')].filter(e => !e.closest('mjx-assistive-mml') && e.getClientRects().length && e.getBoundingClientRect().right > R + (e.tagName === 'CODE' ? 10 : 1))   // a wrapped code span's end padding may poke a few px into the margin; nothing is cut
        .map(e => e.tagName + ': ' + e.textContent.trim().slice(0, 50) + ' [' + Math.round(e.getBoundingClientRect().right - R) + 'px]').slice(0, 5);
      return {broken, merr, untyped, wide};
    });
    const title = (await page.title()).replace(/\s*[–-]\s*MATH 3350\s*$/, '');
    await page.pdf({path: path.join(outdir, p.file), format: 'Letter', printBackground: true,
      tagged: true, outline: true, displayHeaderFooter: true,
      headerTemplate: `<div style="font-size:8px;width:100%;padding:0 0.6in;color:#555">MATH 3350 Scientific Computing, Spring 2027 &middot; ${title.replace(/&/g, '&amp;').replace(/</g, '&lt;')}</div>`,
      footerTemplate: `<div style="font-size:8px;width:100%;text-align:center;color:#555">page <span class="pageNumber"></span> of <span class="totalPages"></span></div>`,
      margin: {top: '0.7in', bottom: '0.75in', left: '0.6in', right: '0.6in'}});
    const line = {file: p.file, ...info, ...chk, zoomed, consoleErrors: errs.length};
    report.push(line); console.log(JSON.stringify(line));
    await page.emulateMedia({media: 'screen'});
    await page.setViewportSize({width: 900, height: 1200});
  }
  await browser.close();
  fs.writeFileSync(path.join(outdir, 'print_report.json'), JSON.stringify(report, null, 1));
})();
