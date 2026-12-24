#!/usr/bin/env python3
"""Build the course website (docs/), notebooks, starter kit and syllabus PDF.

    python3 build.py            everything
    python3 build.py --no-pdf   skip LaTeX

Needs: pandoc, latexmk, and the Python packages pyyaml, jinja2, nbformat.
"""
import tempfile
import base64
import datetime as dt
import hashlib
import html as htmllib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import jinja2
import nbformat
import yaml

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "docs"
c = yaml.safe_load((ROOT / "course.yml").read_text(encoding="utf-8"))


FILE = {x["n"]: x["file"] for x in c["chapters"]}
GROUPS = c["appendix_groups"]
APPX = [dict(x, letter=f"{g['letter']}.{k}", group=g["letter"]) for g in GROUPS for k, x in enumerate(g["items"], 1)]
ALABEL = {x["file"]: x["letter"] for x in APPX}            # file stem -> displayed label, e.g. "C-linear-algebra" -> "A.3"


def day(d):
    return f"{d:%a}, {d:%b} {d.day}".replace(" ", "\u00a0")   # keep dates on one line


# ---------- consistency checks: stop rather than publish a contradiction ----------
def validate():
    cal, s = c["calendar"], c["schedule"]
    dates = [r["d"] for r in s]
    expected, d = [], cal["classes_begin"]
    while d <= cal["classes_end"]:
        if d.weekday() in (1, 3) and not cal["break_start"] <= d <= cal["break_end"]:
            expected.append(d)
        d += dt.timedelta(1)
    assert dates == expected, f"schedule differs from calendar: {set(dates) ^ set(expected)}"
    w, sp, pp = c["weights"], c["split"], c["presentation_parts"]
    assert sum(w.values()) == 100
    assert sp["attendance"] + sp["vocal"] == w["participation"]
    assert 2 * sp["midterm_each"] == w["midterms"]
    assert sp["report"] + sp["presentation"] == w["project"]
    assert sum(pp.values()) == sp["presentation"]
    assert [r["due"] for r in s if "due" in r] == list(c["assignments"])
    ns = [x["n"] for x in c["chapters"]]
    assert [n for p in c["parts"] for n in p["chapters"]] == ns
    taught = [r["ch"] for r in s if r.get("ch") in ns]
    reading = {x["n"] for x in c["chapters"] if x.get("reading")}   # reading chapters have no class meeting
    assert taught == sorted(taught) and set(taught) == set(ns) - reading
    for k, a in c["assignments"].items():
        due = next(r["d"] for r in s if r.get("due") == k)
        for n in a["chapters"]:
            assert max(r["d"] for r in s if r.get("ch") == n) < due or k == len(c["assignments"]), f"A{k} due before Ch. {n} ends"
            text = (ROOT / "content" / f"{FILE[n]}.md").read_text(encoding="utf-8")
            assert f"(assignment-{k}.html)" in text, f"Chapter {n} does not link to Assignment {k}"
        assert (ROOT / "content" / f"assignment-{k}.md").exists(), f"no page for Assignment {k}"
    n = len(c["assignments"])
    word = "zero one two three four five six seven eight nine ten".split()[n]
    for t in ("syllabus.md.j2", "project.md.j2"):
        body = (ROOT / "content" / t).read_text(encoding="utf-8")
        assert f"of the {word} assignments" in body, f"{t} does not say there are {word} assignments"
    assert c["min_assignments"] / n >= 0.8 > (c["min_assignments"] - 1) / n
    assert c["setup_check_due"] <= cal["drop_add_ends"]
    assert c["setup_check_due"] < c["assignment0_due"] < next(r["d"] for r in s if r.get("due") == 1), "Assignment 0 dates"
    exams = [r for r in s if r.get("kind") == "exam"]
    assert exams[0]["d"] < cal["withdraw"]
    assert cal["finals_start"] <= c["report_due"] <= cal["finals_end"]


CONTRIBUTION = (
    "Each student confidentially rates each teammate's contribution as a percentage of a fair share, from 0% to 100%. "
    "If a member's average rating is below {a}%, that member's project grade is reduced by {x}% of its value. "
    "If it is below {b}%, the reduction is {y}% instead. The reduction applies only if the team's record of work "
    "(shared files, drafts and the slide on who did what) supports the ratings, and only after the student has had "
    "a chance to respond. Project grades are not raised by this adjustment.")


def context():
    s = c["schedule"]
    exams = []
    for r in s:
        if r.get("kind") == "exam":
            name, covers = re.match(r"(.*) \((.*)\)", r["t"]).groups()
            exams.append(dict(name=name, covers=covers, d=r["d"]))
    proj = [r["d"] for r in s if r.get("kind") == "project"]
    return dict(c=c, day=day, exams=exams, meetings=len(s), first_meeting=s[0]["d"],
                teams=next(r["d"] for r in s if "teams" in r.get("note", "")),
                midproject=proj[0], finals=proj[1:], contribution_rule=CONTRIBUTION.format(
                    a=c["modifier"][0][0], x=c["modifier"][0][1], b=c["modifier"][1][0], y=c["modifier"][1][1]))


def schedule_table(web):
    rows = ["| Date | Ch. | Topic | Due |", "|:-----|:---|:------------------|:-----------|"]
    cal, done_break, done_w = c["calendar"], False, False
    for r in c["schedule"]:
        if r["d"] > cal["withdraw"] and not done_w:
            rows.append(f"| {day(cal['withdraw'])} | | *Last day to withdraw without academic penalty* | |")
            done_w = True
        if r["d"] > cal["break_end"] and not done_break:
            rows.append(f"| {cal['break_start']:%b} {cal['break_start'].day}–{cal['break_end'].day} | | *Spring break, no class* | |")
            done_break = True
        ch = r.get("ch", "")
        if web and ch in FILE:
            ch = f"[{ch}]({FILE[ch]}.html)"
        elif web:
            ch = str(ch).replace("–", "\u2060–\u2060")       # no line break in "1–4"
        topic = f"**{r['t']}**" if r.get("kind") else r["t"]
        due = []
        if r["d"] == c["schedule"][1]["d"]:
            due.append(f"Assignment 0, Part A: Setup Check ({day(c['setup_check_due'])})")
        if r["d"] == c["assignment0_due"]:
            due.append("Assignment 0, Part B (11:59 PM)")
        if "due" in r:
            a = c["assignments"][r["due"]]
            name = f"Assignment {r['due']}"
            if web:
                name = f"[{name}](assignment-{r['due']}.html)"
            due.append(f"{name} (Ch. {'–'.join(map(str, a['chapters']))})")
        if "note" in r:
            due.append(r["note"])
        rows.append(f"| {day(r['d'])} | {ch} | {topic} | {'; '.join(due)} |")
    rows.append(f"| {day(c['report_due'])} | | *Finals week, no exam* | Final report, 11:59 PM |")
    return "\n".join(rows)


def topics_table():
    rows = ["| | Chapter | Model-driven example | Data-driven example | Starts |", "|:--|:---|:---|:---|:---|"]
    for x in c["chapters"]:
        first = next((r["d"] for r in c["schedule"] if r.get("ch") == x["n"]), None)
        when = f"{first:%b}\u00a0{first.day}" if first else "reading"
        rows.append(f"| {x['n']} | [{x['title']}]({x['file']}.html) | {x['model']} | {x['data']} | {when} |")
    return "\n".join(rows)


def jinja_md(path, web=True):
    env = jinja2.Environment(variable_start_string="<<", variable_end_string=">>",
                             block_start_string="<%", block_end_string="%>",
                             comment_start_string="<##", comment_end_string="##>",
                             trim_blocks=True, undefined=jinja2.StrictUndefined)
    return env.from_string(path.read_text(encoding="utf-8")).render(
        **context(), schedule_table=schedule_table(web), topics_table=topics_table())


def split_meta(text):
    if text.startswith("---\n"):
        _, head, body = text.split("---\n", 2)
        return yaml.safe_load(head), body
    return {}, text


def pandoc(text, *args):
    return subprocess.run(["pandoc", "-f", "markdown", *args], input=text, text=True,
                          capture_output=True, check=True, encoding="utf-8").stdout


# ---------- numbered equations, figures and algorithms ----------
#   $$ ... $$ {#eq:name}          ![caption](fig:name)          ::: {.algorithm #alg:name title="..."}
#   refer to any of them, from any chapter, with [[eq:name]], [[fig:name]], [[alg:name]]
EQ = re.compile(r"\$\$((?:(?!\$\$).)+)\$\$ *\{#eq:([\w-]+)\}", re.S)
FIG = re.compile(r"^!\[(.+?)\]\((fig|anim):([\w-]+)\)$", re.M)
ALG = re.compile(r'^::: \{\.algorithm #alg:([\w-]+) title="([^"]*)"\}\n(.*?)^:::$', re.S | re.M)
#   ::: {.theorem #thm:name title="..."}  holds the statement only; its proof follows it in <details class="proof">
THM = re.compile(r'^::: \{\.theorem #thm:([\w-]+) title="([^"]*)"\}\n(.*?)^:::$', re.S | re.M)
REF = re.compile(r"\[\[((?:eq|fig|alg|thm):[\w-]+)\]\]")
KEY = re.compile(r"(\$[^$]*\$)|\b(end if|else if|if|then|else|for each|for|down to|do|while|repeat|until|return|stop|fail)\b")
LABELS, USED = {}, {}


def tex_inline(text):
    """$...$ to \\(...\\), the inline delimiters MathJax is configured for."""
    return re.sub(r"\$([^$]+)\$", r"\\(\1\\)", text)


def player(name, img):
    """Controls for a step-through animation, with the tagged SVG inline in an inert <template>; static/anim.js shows it."""
    caps = [tex_inline(t) for t in json.loads((FIGS / f"{name}.json").read_text(encoding="utf-8"))]
    n = len(caps)
    data = htmllib.escape(json.dumps(caps, ensure_ascii=False), quote=True)
    return (f'<div class="player" data-src="figures/{name}.anim.svg" data-caps="{data}">'
            f'<div class="stage">{img}</div>'
            '<div class="controls" role="group" aria-label="Animation controls">'
            '<button type="button" data-act="first" aria-label="First step">&#x23EE;</button>'
            '<button type="button" data-act="prev" aria-label="Previous step">&#x25C0;</button>'
            '<button type="button" data-act="play" class="primary">Play</button>'
            '<button type="button" data-act="next" aria-label="Next step">&#x25B6;</button>'
            f'<input type="range" min="1" max="{n}" value="{n}" aria-label="Step">'
            f'<span class="count">{n} / {n}</span></div>'
            f'<p class="cap" aria-live="polite">{htmllib.escape(caps[-1], quote=False)}</p>'
            f'<template class="anim-svg">{prefixed_svg(name)}</template></div>')   # inline, so it also works from file://


def prefixed_svg(name):
    """The tagged SVG, with every id made unique to this figure so that several can share a page."""
    s = (FIGS / f"{name}.anim.svg").read_text(encoding="utf-8")
    s = re.sub(r"<\?xml.*?\?>\s*|<!DOCTYPE.*?>\s*", "", s, flags=re.S)
    p = name + "--"
    s = re.sub(r'\bid="([^"]+)"', lambda m: f'id="{p}{m[1]}"', s)
    s = re.sub(r'((?:xlink:)?href)="#([^"]+)"', lambda m: f'{m[1]}="#{p}{m[2]}"', s)
    s = re.sub(r"url\(#([^)]+)\)", lambda m: f"url(#{p}{m[1]})", s)
    return re.sub(r'(<svg[^>]*?) width="[^"]*" height="[^"]*"', r"\1", s, count=1)


def collect_labels():
    for x in c["chapters"] + APPX:
        text = (ROOT / "content" / f"{x['file']}.md").read_text(encoding="utf-8")
        for kind, names in [("eq", [m[2] for m in EQ.finditer(text)]), ("fig", [m[3] for m in FIG.finditer(text)]),
                            ("alg", [m[1] for m in ALG.finditer(text)]), ("thm", [m[1] for m in THM.finditer(text)])]:
            for k, name in enumerate(names, 1):
                assert f"{kind}:{name}" not in LABELS, f"duplicate label {kind}:{name}"
                LABELS[f"{kind}:{name}"] = (x["file"], f"{x.get('n', x.get('letter'))}.{k}")


def ref_text(key):
    num = LABELS[key][1]
    return {"eq": f"({num})", "fig": f"Figure {num}", "alg": f"Algorithm {num}", "thm": f"Theorem {num}"}[key[:key.index(":")]]


def algorithm(m, web):
    name, title, body = m.groups()
    head, lines = [], []
    for line in body.rstrip("\n").split("\n"):
        if re.match(r"(Input|Output):", line):
            head.append(re.sub(r"^(\w+:)", r"**\1**", line))
        elif line.startswith("    ") and not lines and head:
            head[-1] += " " + line.strip()
        elif line.strip():
            level = (len(line) - len(line.lstrip())) // 2
            code, _, note = line.strip().partition(" // ")
            code = KEY.sub(lambda k: k[1] or f"**{k[2]}**", code)
            lines.append((level, code, note))
    if web:
        out = [f"::: {{.algorithm #alg-{name}}}", f"[**{ref_text('alg:' + name)}** {title}]{{.alg-title}}", "", "\\\n".join(head), ""]
        out += [f"1. [{t}]{{.lv{lv}}}" + (f" [{note}]{{.note}}" if note else "") for lv, t, note in lines]
        return "\n".join(out + [":::"])
    out = [f"**{ref_text('alg:' + name)}: {title}**", "", "  \n".join(head), ""]
    return "\n".join(out + [f"{i}. {'&emsp;' * 2 * lv}{t}" + (f" &emsp;*({note})*" if note else "")
                            for i, (lv, t, note) in enumerate(lines, 1)])


def numbered(stem, text, web):
    tag = lambda m: f"$${m[1].rstrip()} \\tag{{{LABELS['eq:' + m[2]][1]}}}\n$$"
    text = EQ.sub((lambda m: f"[]{{#eq-{m[2]}}}" + tag(m)) if web else tag, text)
    text = ALG.sub(lambda m: algorithm(m, web), text)
    text = THM.sub(lambda m: (f"::: {{.theorem #thm-{m[1]}}}\n[**{ref_text('thm:' + m[1])}** ({m[2]}).]{{.thm-title}} {m[3].strip()}\n:::" if web
                              else f"**{ref_text('thm:' + m[1])} ({m[2]}).** {m[3].strip()}"), text)

    def figure(m):
        cap, kind, name = m.groups()
        USED[name] = kind
        label = ref_text("fig:" + name)
        if web:
            alt = htmllib.escape(re.sub(r"[$*`\\]|\[\[.*?\]\]", "", cap), quote=True)
            img = f'<img src="figures/{name}.svg" alt="{alt}" loading="lazy">'
            if kind == "anim":
                img, label = player(name, img), label + " (animation)"
            return f"::: {{.figure #fig-{name}}}\n```{{=html}}\n{img}\n```\n\n**{label}.** {cap}\n:::"
        data = base64.b64encode((FIGS / f"{name}.png").read_bytes()).decode()
        note = " The course website has this figure as an animation that steps through the method." if kind == "anim" else ""
        return f"![{label}](data:image/png;base64,{data})\n\n**{label}.** {cap}{note}"
    text = FIG.sub(figure, text)

    def ref(m):
        file, _ = LABELS[m[1]]
        target = ("" if file == stem else f"{file}.html") + "#" + m[1].replace(":", "-")
        return f"[{ref_text(m[1])}]({target})" if web else ref_text(m[1])
    return REF.sub(ref, text)


# ---------- figures and saved outputs (cached by content) ----------
CACHE = ROOT / ".cache"
FIGS = CACHE / "figures"
LIVE = re.compile(r"^```\{\.python \.live([^}]*)\}\n(.*?)^```\n", re.S | re.M)


def prelude():
    return re.search(r"const PRELUDE = `(.*?)`;", (ROOT / "static/worker.js").read_text(encoding="utf-8"), re.S)[1]


def build_figures():
    FIGS.mkdir(parents=True, exist_ok=True)
    common = (ROOT / "figures/common.py").read_bytes() + prelude().encode()
    for f in sorted(f for f in (ROOT / "figures").glob("*.py") if f.name != "common.py"):
        stamp, key = CACHE / f"{f.stem}.hash", hashlib.sha256(common + f.read_bytes()).hexdigest()
        if not stamp.exists() or stamp.read_text() != key:
            subprocess.run([sys.executable, f.name, str(FIGS)], cwd=f.parent, check=True)
            stamp.write_text(key)


RUNNER = """
import json, sys
src = json.load(sys.stdin)
exec(src["prelude"], globals())
json.dump([json.loads(_run(code)) for code in src["cells"]], sys.__stdout__)
"""


def saved_outputs(stem, text):
    """Run a chapter's example boxes once, as the browser would. Returns {box number: [html, ...]}."""
    cells = LIVE.findall(text)
    show = [i for i, (cls, _) in enumerate(cells) if not re.search(r"\.(exercise|check|error)", cls)]
    codes = [cells[i][1] for i in show]
    key = hashlib.sha256(json.dumps([prelude(), codes]).encode()).hexdigest()[:16]
    f = CACHE / "outputs" / f"{stem}-{key}.json"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        for old in f.parent.glob(f"{stem}-*.json"):
            old.unlink()
        with tempfile.TemporaryDirectory() as scratch:   # boxes that write files must not write into the project
            r = subprocess.run([sys.executable, "-c", RUNNER], cwd=scratch, input=json.dumps(dict(prelude=prelude(), cells=codes)),
                               capture_output=True, text=True, env={**os.environ, "PYTHONWARNINGS": "ignore"})
        assert r.returncode == 0, r.stderr[-2000:]
        f.write_text(r.stdout)
    out = {}
    (OUT / "outputs").mkdir(exist_ok=True)
    for i, res in zip(show, json.loads(f.read_text())):
        assert not res["error"], f"{stem} box {i}: {res['error']}"
        parts = []
        for k, it in enumerate(res["items"]):
            if it["kind"] == "image":
                name = f"{stem}-{i}-{k}.png"
                (OUT / "outputs" / name).write_bytes(base64.b64decode(it["data"]))
                parts.append(f'<img src="outputs/{name}" alt="Plot produced by the code above" loading="lazy">')
            elif it["data"].strip():
                parts.append(f"<pre>{htmllib.escape(it['data'])}</pre>")
        if parts:
            out[i] = parts
    return out


# ---------- HTML ----------
CALLOUT = re.compile(r'<div class="callout (\w+)"(.*?)>\n?(.*?)</div>', re.S)


def callout(m):
    kind, attrs, inner = m.groups()
    title = re.search(r'(?:data-)?title="([^"]*)"', attrs)
    title = title.group(1) if title else kind.capitalize()
    if 'collapse="true"' in attrs:
        return f'<details class="callout {kind}"><summary>{title}</summary>{inner}</details>'
    return f'<div class="callout {kind}"><p class="callout-title">{title}</p>{inner}</div>'


def render_body(md):
    tpl = ROOT / "templates" / ".toc.html"
    tpl.write_text("$toc$\n<!--SPLIT-->\n$body$")
    try:
        html = pandoc(md, "-t", "html5", "--mathjax", "--toc", "--toc-depth=3", "--columns=10000",
                      "--no-highlight", f"--template={tpl}", "--wrap=none")
    finally:
        tpl.unlink()
    toc, body = html.split("<!--SPLIT-->", 1)
    body = CALLOUT.sub(callout, body)
    body = re.sub(r"<table.*?</table>", lambda m: f'<div class="table">{m.group(0)}</div>', body, flags=re.S)
    body = re.sub(r'<thead>\s*<tr[^>]*>(\s*<th[^>]*></th>)+\s*</tr>\s*</thead>', "", body)
    return toc.strip(), body


def navigation():
    title = {x["n"]: x["title"] for x in c["chapters"]}
    parts = [dict(name=p["name"], items=[dict(text=f"{n}  {title[n]}", href=f"{FILE[n]}.html") for n in p["chapters"]])
             for p in c["parts"]]
    assign = [dict(text="Assignment Rubric", href="assignment-rubric.html"),
              dict(text="Assignment 0", href="assignment-0.html")] + [
        dict(text=f"Assignment {k}  (Ch. {'–'.join(map(str, a['chapters']))})", href=f"assignment-{k}.html") for k, a in c["assignments"].items()]
    return [dict(name="Course", items=[dict(text="Home", href="index.html"),
                                       dict(text="Syllabus", href="syllabus.html"),
                                       dict(text="Schedule", href="schedule.html")]),
            *parts, dict(name="Assignments", items=assign),
            dict(name="Project", items=[dict(text="Instructions", href="project.html"),
                                        dict(text="Q&amp;A Rubric", href="rubric.html")]),
            *[dict(name=f"Appendix {g['letter']}: {g['title']}",
                   items=[dict(text=f"{x['letter']}  {x['title']}", href=f"{x['file']}.html") for x in APPX if x["group"] == g["letter"]])
              for g in GROUPS]]


# ---------- notebooks, made from the same source as the page ----------
def notebook(stem, title, num, body):
    m = re.search(r"^## (.*?) \{#assignment\}$", body, re.M)
    if m:       # assignments are done in the student's own notebook, never in the chapter notebook
        body = body[:m.start()] + (f"## {m[1]}\n\nDo this assignment in a new notebook of your own, not in this one. "
                                   "The assignment, with the cell to start your notebook, has its own page on the course website. "
                                   f"Appendix {ALABEL['I-colab']} (Google Colab) explains how to set up the notebook.\n")
    body = re.sub(r'^::: \{\.callout.*?title="([^"]*)".*?\}\n(.*?)^:::\n',
                  lambda m: f"**{m.group(1)}.**\n\n{m.group(2)}", body, flags=re.S | re.M)
    body = re.sub(r"\[([^\]]+)\]\((?:files/|notebooks/|[\w-]+\.html)[^)]*\)", r"\1", body)
    body = re.sub(r"^(#+ .*?) \{#[\w-]+\}$", r"\1", body, flags=re.M)
    body = numbered(stem, body, web=False)
    cells = [nbformat.v4.new_markdown_cell(
        f"# {(f'Appendix {num}: ' if isinstance(num, str) else f'Chapter {num}: ') if num else ''}{title}\n\n{c['course']} {c['title']}, {c['term']}. {c['credit']}\n\n"
        "Run the cells from top to bottom. Comments of the form `#@ slider` only affect the website.")]
    body = re.sub(r"^```\{\.python \.live \.error\}\n(.*?)^```\n", r"Copy this into a new code cell and run it:\n\n```python\n\1```\n",
                  body, flags=re.S | re.M)      # deliberate errors must not stop "Run all"
    parts = re.split(r"^```\{\.python \.live[^}]*\}\n(.*?)^```\n", body, flags=re.S | re.M)
    for i, p in enumerate(parts):
        p = p.strip("\n")
        if p.strip():
            cells.append((nbformat.v4.new_code_cell if i % 2 else nbformat.v4.new_markdown_cell)(p))
    for k, cell in enumerate(cells):
        cell["id"] = f"{stem}-{k}"          # stable ids keep diffs small
    nb = nbformat.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    nbformat.validate(nb)
    (OUT / "notebooks").mkdir(exist_ok=True)
    nbformat.write(nb, OUT / "notebooks" / f"{stem}.ipynb")


def figure_code():
    """Appendix C.4: every figure script, shown as it is run, so the page can never go out of date."""
    files = sorted((ROOT / "figures").glob("*.py"), key=lambda f: (f.name != "common.py", not f.stem.startswith("ch"), f.stem))
    out = []
    for f in files:
        code = f.read_text(encoding="utf-8").rstrip()
        names = list(dict.fromkeys(re.findall(r'(?:save|Anim)\(\s*"([\w-]+)"|OUT / "([\w-]+)\.svg"', code)))
        names = [a or b for a, b in names]
        if f.stem == "common":
            head, intro = "The shared style: `common.py`", ("Every script starts with `from common import *`. This file sets the colors and fonts, "
                     "reads the plot style from `static/worker.js` (so that figures match the plots made by the example boxes), and defines "
                     "the helpers `panels`, `clean`, `note`, `box`, `arrow`, `save` and the `Anim` class for animations.")
        else:
            where = ("Chapter " + str(int(f.stem[2:]))) if f.stem.startswith("ch") else ("Appendix " + next(x["letter"] for x in APPX if x["file"].startswith(f.stem[3:] + "-")))
            num = lambda n: [int(x) if x.isdigit() else x for x in str(LABELS["fig:" + n][1]).split(".")]
            refs = [f"[[fig:{n}]]" for n in sorted((n for n in names if "fig:" + n in LABELS), key=num)]
            head = f"{where}: `{f.name}`"
            intro = "Makes " + (", ".join(refs[:-1]) + " and " + refs[-1] if len(refs) > 1 else refs[0]) + "." if refs else ""
        out += [f"### {head} {{#{f.stem}}}", "", intro, "", "~~~~ {.python}", code, "~~~~", ""]
    return "\n".join(out)


# ---------- Appendix C.3: index of worked examples, generated so it cannot drift from the chapters ----------
EXAMPLE = re.compile(r"^#{2,3} ((Model-driven|Data-driven|Model-driven and data-driven): (.*?))(?: \{#([\w-]+)\})?$", re.M)
PROBLEM = re.compile(r"^\*\*(?:Problem )?(\d+)\.? \(([^:).]+)(?::\s*([^)]*?))?\.?\)\.?\*\*", re.M)
FIELD = {"Geology": "Earth science", "Geophysics": "Earth science", "Earth science": "Earth science",
         "Biology": "Biology and ecology", "Ecology": "Biology and ecology", "Genetics": "Biology and ecology",
         "Chemistry": "Chemistry", "Chemical engineering": "Chemistry"}
FIELDS = {"Physics", "Engineering", "Neuroscience", "Astronomy", "Earth science", "Biology and ecology", "Chemistry"}


def anchor_problems(body):
    """Give each practice problem an id (#problem-n), on the website only, so the index can link to it."""
    i = body.find("{#practice}")
    return body if i < 0 else body[:i] + PROBLEM.sub(lambda m: f"[]{{#problem-{m[1]}}}{m[0]}", body[i:])


def examples_index():
    pages = [(x["file"], f"Chapter {x['n']}", f"[{x['n']}]({x['file']}.html)") for x in c["chapters"]] + \
            [(x["file"], f"Appendix {x['letter']}", f"[{x['letter']}]({x['file']}.html)") for x in APPX
             if (ROOT / "content" / f"{x['file']}.md").exists() and x["file"] != "X-examples"]
    rows, fields = [], {}
    for stem, name, short in pages:
        text = (ROOT / "content" / f"{stem}.md").read_text(encoding="utf-8")
        for m in EXAMPLE.finditer(text):
            assert m[4], f"{stem}: worked-example heading without an {{#anchor}}: {m[1]}"
            kind = {"Model-driven": "model", "Data-driven": "data"}.get(m[2], "both")
            rows.append(f"| {short} | [{m[3]}]({stem}.html#{m[4]}) | {kind} |")
        i = text.find("{#practice}")
        for m in PROBLEM.finditer(text, i if i >= 0 else len(text)):
            if not m[3] and m[2].strip() not in FIELD and m[2].strip() not in FIELDS:
                continue            # "(Off by one.)" names a topic, not a field
            field = FIELD.get(m[2].strip(), m[2].strip())
            title = (m[3] or "").strip().rstrip(".")
            if not title:           # "(Astronomy.)": use the problem's first sentence
                first = re.split(r"(?<=[.?])\s", text[m.end():m.end() + 400].strip(), maxsplit=1)[0]
                title = first if first.count("$") % 2 == 0 and len(first) < 160 else ""
            fields.setdefault(field, []).append(f"| [{name}, Problem {m[1]}]({stem}.html#problem-{m[1]}) | {title} |")
    out = ["## Worked examples in the chapters {#chapters}", "",
           "The chapters work through these examples in full, with code you can run. A model-driven example starts from equations for a mechanism; a data-driven one starts from measurements; some do both.", "",
           "| Chapter | Example | Kind |", "|:--|:--|:--|", *rows, "",
           "## Practice problems by field {#by-field}", "",
           "Practice problems with a stated field, grouped by field. Each takes about 10–15 minutes by hand, "
           "like an exam question, and has a hidden solution.", "",
           "| Field | Problems |", "|:--|--:|"]
    out += [f"| [{f}](#{re.sub(r'[^a-z]+', '-', f.lower())}) | {len(v)} |" for f, v in sorted(fields.items())]
    out += [f"| **Total** | **{sum(map(len, fields.values()))}** |", ""]
    for f, v in sorted(fields.items()):
        out += [f"### {f} {{#{re.sub(r'[^a-z]+', '-', f.lower())}}}", "", "| Where | Problem |", "|:--|:--|", *v, ""]
    return "\n".join(out)


def build_site():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    (OUT / ".nojekyll").touch()
    shutil.copytree(ROOT / "static", OUT / "static")
    collect_labels()
    build_figures()
    (OUT / "files").mkdir()
    notebook("00-setup", "Assignment 0, Part A: Setup Check", None, (ROOT / "content" / "00-setup.md").read_text(encoding="utf-8"))
    with zipfile.ZipFile(OUT / "files" / "starter-kit.zip", "w", zipfile.ZIP_DEFLATED) as z:
        base = ROOT / "content" / "starter"
        for f in sorted(base.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                z.write(f, Path("math3350-starter") / f.relative_to(base))
        z.write(OUT / "notebooks" / "00-setup.ipynb", "math3350-starter/setup_check.ipynb")
    page = jinja2.Environment(loader=jinja2.FileSystemLoader(ROOT / "templates"),
                              autoescape=False).get_template("page.html")
    last = {}                                   # chapter -> the assignments whose last chapter it is
    for k, a in c["assignments"].items():
        last.setdefault(a["chapters"][-1], []).append(k)
    pages = [("index", None), ("syllabus", None), ("schedule", None), ("assignment-rubric", None), ("assignment-0", None)] + \
            [p for x in c["chapters"] for p in [(x["file"], x["n"])] + [(f"assignment-{k}", None) for k in last.get(x["n"], [])]] + \
            [("project", None), ("rubric", None)] + \
            [(x["file"], x["letter"]) for x in APPX]
    sources = {}
    for stem, num in pages:
        src = ROOT / "content" / f"{stem}.md"
        text = src.read_text(encoding="utf-8") if src.exists() else jinja_md(src.with_suffix(".md.j2"))
        sources[stem] = split_meta(text)
    sources["K-figures"] = (sources["K-figures"][0], sources["K-figures"][1].replace("<!--FIGURE-CODE-->", figure_code()))
    sources["X-examples"] = (sources["X-examples"][0], sources["X-examples"][1].replace("<!--EXAMPLES-->", examples_index()))
    sources["syllabus"][0].update(title="Syllabus", subtitle=f"{c['course']} {c['title']}, {c['term']}")
    for i, (stem, num) in enumerate(pages):
        meta, body = sources[stem]
        if (k := re.fullmatch(r"assignment-([1-9])", stem)):
            a, k = c["assignments"][int(k[1])], int(k[1])
            due = next(r["d"] for r in c["schedule"] if r.get("due") == k)
            chs = ", ".join(f"[Chapter {n}]({FILE[n]}.html)" for n in a["chapters"])
            body = f"**Due** {day(due)}, at the start of class. **Covers** {chs}. Submit your `.ipynb` file in iCollege. Graded with the [assignment rubric](assignment-rubric.html).\n\n" + body
        toc, html = render_body(numbered(stem, anchor_problems(body), web=True))
        if ".live" in body:
            saved, k = saved_outputs(stem, body), iter(range(10**6))
            html = re.sub(r'<pre class="python live.*?</pre>', lambda m: m[0] + (
                f'<div class="saved">{"".join(saved[i])}<p class="quiet">Saved output. Press Run to compute it yourself.</p></div>'
                if (i := next(k)) in saved else ""), html, flags=re.S)
        link = lambda j: dict(href=f"{pages[j][0]}.html", text=sources[pages[j][0]][0]["title"])
        live = ".live" in body
        colab = ""
        if live and not stem.startswith("assignment-"):
            notebook(stem, meta["title"], num, body)
            if "github.com/" in c["repo_url"]:
                slug = c["repo_url"].split("github.com/")[1].strip("/")
                colab = f"https://colab.research.google.com/github/{slug}/blob/{c['branch']}/docs/notebooks/{stem}.ipynb"
        (OUT / f"{stem}.html").write_text(page.render(
            c=c, nav=navigation(), page=f"{stem}.html", stem=stem, num=num, toc=toc, body=html, live=live,
            nb=not stem.startswith("assignment-"),
            colab=colab, math="class=\"math" in html, title=meta["title"], subtitle=meta.get("subtitle", ""),
            prev=link(i - 1) if i else None, next=link(i + 1) if i + 1 < len(pages) else None),
            encoding="utf-8")
    (OUT / "figures").mkdir()
    for name, kind in USED.items():
        shutil.copy(FIGS / f"{name}.svg", OUT / "figures")
        if kind == "anim":
            (OUT / "figures" / f"{name}.anim.svg").write_text(prefixed_svg(name), encoding="utf-8")
    extra = {f.name.split(".")[0] for f in FIGS.glob("*.svg")} - set(USED)
    if extra:
        print("figures not used on any page:", ", ".join(sorted(extra)))
    return [p for p, _ in pages]


# ---------- syllabus and rubric PDFs ----------
def build_pdf(stem, doc, filename):
    _, md = split_meta(jinja_md(ROOT / "content" / f"{stem}.md.j2", web=False))
    # a PDF is read away from the site: point links to other pages at the live site
    md = re.sub(r"\]\((?!https?:|mailto:|#)([\w./-]+\.html(?:#[\w-]+)?)\)",
                lambda m: "](" + c["site_url"] + m.group(1) + ")", md)
    tex = (ROOT / "templates" / "document.tex").read_text(encoding="utf-8")
    for k, v in {"COURSE": c["course"], "TITLE": c["title"], "TERM": c["term"], "DOC": doc,
                 "BODY": pandoc(md, "-t", "latex", "--shift-heading-level-by=-1")}.items():
        tex = tex.replace(f"@@{k}@@", v)
    d = ROOT / stem
    d.mkdir(exist_ok=True)
    (d / f"{stem}.tex").write_text(tex, encoding="utf-8")
    r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"],
                       cwd=d, capture_output=True, text=True, errors="replace")
    if r.returncode:
        sys.exit(r.stdout[-3000:])
    log = (d / f"{stem}.log").read_text(errors="replace")
    for line in re.findall(r"^(?:Overfull|LaTeX Warning|Missing character).*", log, re.M):
        print(f"latex ({stem}):", line)
    subprocess.run(["latexmk", "-c", f"{stem}.tex"], cwd=d, capture_output=True)
    shutil.copy(d / f"{stem}.pdf", OUT / "files" / filename)


if __name__ == "__main__":
    validate()
    print("pages:", ", ".join(build_site()))
    if "--no-pdf" not in sys.argv:
        build_pdf("syllabus", "Syllabus", "Math3350_S27_Syllabus.pdf")
        build_pdf("rubric", r"Q\&A Rubric", "Math3350_S27_QA_Rubric.pdf")
        build_pdf("assignment-rubric", "Assignment Rubric", "Math3350_S27_Assignment_Rubric.pdf")
    todo = [f"{k}: {v[4:] or k}" for k, v in c.items() if isinstance(v, str) and v.startswith("TBD")]
    if not c["email"].startswith("TBD") and not c["email"].endswith("@gsu.edu"):
        print("WARNING: department policy section 8 requires an official @gsu.edu address; course.yml has", c["email"])
    print("still to fill in (course.yml):", "; ".join(todo) or "nothing")
