"use strict";
const $ = id => document.getElementById(id);
const SVG = new Set("svg path rect text g defs marker circle title".split(" "));
// Every recorded string goes in as text, never as HTML.
function h(tag, props, ...kids) {
  const [name, ...cls] = tag.split(".");
  const el = SVG.has(name) ? document.createElementNS("http://www.w3.org/2000/svg", name) : document.createElement(name || "div");
  if (cls.length) el.setAttribute("class", cls.join(" "));
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style") el.style.cssText = v;
    else if (k === "tip") { el.addEventListener("mousemove", e => tip(e, v)); el.addEventListener("mouseleave", () => $("tip").hidden = true); }
    else el.setAttribute(k, v === true ? "" : v);
  }
  el.append(...kids.flat(9).filter(x => x != null && x !== false));
  return el;
}
function tip(e, text) {
  const t = $("tip"); t.textContent = text; t.hidden = false;
  t.style.left = Math.min(e.clientX + 12, innerWidth - t.offsetWidth - 8) + "px";
  t.style.top = Math.max(4, e.clientY - t.offsetHeight - 10) + "px";
}
const ICON = {
  runs: "M4 6h16M4 12h10M4 18h13", usecases: "M4 4h7v7H4zM13 4h7v7h-7zM4 13h7v7H4zM13 13h7v7h-7z", evals: "M4 12l5 5L20 6", save: "M12 4v11m-5-5l5 5 5-5M5 20h14",
  llm: "M12 3l2.2 6.8L21 12l-6.8 2.2L12 21l-2.2-6.8L3 12l6.800-2.200z", tool: "M14.500 6.500a4 4 0 0 0-5.300 5L4 16.700 7.300 20l5.200-5.200a4 4 0 0 0 5-5.300L15 12l-3-3z",
  retriever: "M10.500 4a6.500 6.500 0 1 0 0 13 6.500 6.500 0 0 0 0-13zM15.500 15.500L20 20", step: "M8 5l7 7-7 7",
  loop: "M5 12a7 7 0 0 1 12-5l2 2m0-5v5h-5M19 12a7 7 0 0 1-12 5l-2-2m0 5v-5h5", fail: "M6 6l12 12M18 6L6 18", grow: "M4 19h16M6 15v1M11 11v5M16 5v11",
  stop: "M8 3h8l5 5v8l-5 5H8l-5-5V8zM8 12h8", tip: "M12 8v5m0 3v.1M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18z", ok: "M5 12.500l4.500 4.500L19 7.500", cut: "M4 7h16M4 12h9m3-2l4 4m0-4l-4 4", empty: "M10.500 4a6.500 6.500 0 1 0 0 13 6.500 6.500 0 0 0 0-13zM15.500 15.500L20 20M8 10.500h5",
};
const icon = (name, color) => h("svg", {viewBox: "0 0 24 24", fill: "none", stroke: color || "currentColor", "stroke-width": 2, "stroke-linecap": "round", "stroke-linejoin": "round", "aria-hidden": "true"}, h("path", {d: ICON[name]}));

const int = n => Math.round(n || 0).toLocaleString();
const money = x => x == null ? "unknown" : !x ? "$0" : "$" + (x >= 1 ? x.toFixed(2) : x >= .001 ? x.toFixed(4) : x.toFixed(6));
const cost = r => r.cost == null ? (r.unpriced ? "unknown" : "$0") : money(r.cost) + (r.unpriced ? "+" : "");
const secs = x => x == null ? "–" : x < 1 ? Math.round(x * 1000) + " ms" : x < 90 ? +x.toFixed(1) + " s" : (x / 60).toFixed(1) + " min";
const pct = x => x == null ? "–" : Math.round(x * 100) + "%";
const when = t => new Date(t * 1000).toLocaleString([], {month: "short", day: "numeric", hour: "2-digit", minute: "2-digit"});
const plural = (n, w) => `${int(n)} ${w}${n === 1 ? "" : "s"}`;
const STATUS = {ok: ["ok", "Finished"], error: ["bad", "Failed"], stopped: ["warn", "Stopped by guard"], stalled: ["bad", "Never finished"], running: ["", "Running"]};
const pill = ([cls, word]) => h("span.pill." + (cls || "x"), 0, word);
const status = s => pill(STATUS[s]);
const CAUSE = {ok: ["ok", "Passed"], retrieval: ["bad", "Retrieval"], generation: ["bad", "Generation"], hallucination: ["bad", "Made-up claim"]};
const KIND = {llm: "Model call", tool: "Tool", retriever: "Search", step: "Step"};
const RULE = {
  loop: ["Repeated calls", "loop"], retry_storm: ["Repeated failures", "fail"], hidden_error: ["Hidden failures", "fail"], error: ["Failures", "fail"],
  empty_retrieval: ["Searches that found nothing", "empty"], truncated: ["Cut-off output", "cut"], context_growth: ["Growing prompts", "grow"], no_cache: ["No prompt caching", "tip"],
  hotspot: ["One costly call", "tip"], unmeasured: ["Calls without a cost", "tip"], stopped: ["Stopped by a guard", "stop"], stalled: ["Never finished", "stop"],
};
const LEVEL = {critical: "bad", warning: "warn", info: ""};
const badge = (rule, severity) => h("span.badge." + (LEVEL[severity] || "x"), 0, icon(RULE[rule][1]));
const go = path => location.hash = "#/" + path;
const parse = t => { try { return JSON.parse(t); } catch { return undefined; } };
const pretty = t => { if (t == null) return null; const v = parse(t); return v === undefined || typeof v === "string" ? v ?? t : JSON.stringify(v, null, 2); };

const saved = JSON.parse($("data").textContent);   // set only in a saved report
const pick = new Set();                             // rows ticked for comparing
const ui = {q: "", status: "", evals: false, rule: null, sort: "started", down: true, span: null, lit: [], cause: null, tab: "timeline"};

const kpis = list => h("dl.kpis", 0, list.filter(Boolean).map(([k, v, note]) => h("div", 0, h("dt", 0, k), h("dd", 0, v, note && h("small", 0, note)))));
const head = (title, sub, crumb, save) => h("div.head", 0, h("div", 0, crumb && !saved && h("p.crumb", 0, h("a", {href: "#/" + crumb[0]}, crumb[1])), h("h1", 0, title), sub && h("p.soft", 0, sub)),
  save && !saved && h("a.button.main", {href: "/report/" + save, download: true}, icon("save"), "Save report"));
const card = (title, extra, ...body) => h("section.card", 0, h("header", 0, h("h2", 0, title), extra), body);
const cols = (...names) => h("thead", 0, h("tr", 0, names.map(n => n instanceof Node ? n : n.startsWith(">") ? h("th.r", 0, n.slice(1)) : h("th", 0, n))));

function compareButton(kind, all) {   // the older one comes first, as the baseline
  const at = id => { const x = all.find(x => x.id === id); return x?.started ?? x?.created ?? 0; };
  const b = h("button", {onclick: () => { const [x, y] = [...pick].sort((a, b) => at(a) - at(b)); pick.clear(); go(`${kind}/${x}/${y}`); }});
  b.update = () => { b.disabled = pick.size !== 2; b.textContent = pick.size === 2 ? "Compare the 2 selected" : "Select 2 to compare"; };
  b.update();
  return b;
}
const tick = (id, button, label) => h("td", {onclick: e => e.stopPropagation()}, h("input", {type: "checkbox", "aria-label": "Select " + label, checked: pick.has(id), onchange: e => { e.target.checked ? pick.add(id) : pick.delete(id); button.update(); }}));
const goRow = (path, cells) => h("tr.go", {onclick: e => { if (!e.target.closest("a")) go(path); }}, cells);

const views = {
  runs(d) {
    const runs = d.runs;
    if (!runs.length && !ui.evals) return h("div.card.empty", 0, h("h1", 0, "No runs yet"), h("p.soft", 0, "Add two lines to your agent and run it. It shows up here on its own."),
      h("pre", 0, 'from agentvitals.langgraph import AgentVitals\n\ngraph.invoke(state, config={"callbacks": [AgentVitals()]})'));
    const total = runs.reduce((s, r) => s + (r.cost || 0), 0), sick = runs.filter(r => r.findings.length).length;
    const times = runs.filter(r => r.ended).map(r => r.duration).sort((a, b) => a - b);
    const maxCost = Math.max(...runs.map(r => r.cost || 0)) || 1, maxTime = Math.max(...runs.map(r => r.duration)) || 1;
    const compare = compareButton("diff", runs), body = h("tbody"), headRow = h("tr"), issues = h("div");
    const VALUE = {started: r => r.started, duration: r => r.duration, tokens: r => r.input_tokens + r.output_tokens, cost: r => r.cost || 0};
    const sorter = (key, label) => h("th.r", {"aria-sort": ui.sort === key ? (ui.down ? "descending" : "ascending") : "none"}, h("button", {onclick: () => { ui.down = ui.sort === key ? !ui.down : true; ui.sort = key; fill(); }}, label, ui.sort === key ? h("span", {"aria-hidden": "true"}, ui.down ? "↓" : "↑") : null));
    const fill = () => {
      const q = ui.q.toLowerCase(), v = VALUE[ui.sort];
      headRow.replaceChildren(h("th"), h("th", 0, "Run"), h("th", 0, "Status"), h("th", 0, "Diagnosis"), sorter("duration", "Time"), sorter("tokens", "Tokens"), sorter("cost", "Cost"), sorter("started", "Started"));
      const shown = runs.filter(r => (!ui.status || r.status === ui.status) && (!ui.rule || r.findings.some(f => f.rule === ui.rule)) && (!q || [r.name, r.id, r.input, ...r.tags].join(" ").toLowerCase().includes(q)))
        .sort((a, b) => (v(b) - v(a)) * (ui.down ? 1 : -1));
      body.replaceChildren(...shown.map(r => goRow("run/" + r.id, [
        tick(r.id, compare, r.name),
        h("td", 0, h("a", {href: "#/run/" + r.id}, r.name), " ", r.tags.filter(t => t !== "eval" && t !== "usecase").map(t => [h("span.tag", 0, t), " "]), h("div.soft.cut", 0, r.input || "")),
        h("td", 0, status(r.status)),
        h("td", 0, r.findings.length ? [h("span", {style: `color:var(--${LEVEL[r.findings[0].severity]})`}, r.findings[0].title), r.findings.length > 1 ? h("span.soft", 0, ` and ${r.findings.length - 1} more`) : null] : h("span.soft", 0, r.status === "running" ? "Nothing so far" : "Healthy")),
        h("td.r", 0, secs(r.duration), h("div.meter", {style: `width:${r.duration / maxTime * 100}%;background:var(--step)`})),
        h("td.r", 0, int(r.input_tokens + r.output_tokens)),
        h("td.r", 0, cost(r), h("div.meter", {style: `width:${(r.cost || 0) / maxCost * 100}%`})),
        h("td.r.soft", 0, when(r.started))])));
      if (!shown.length) body.append(h("tr", 0, h("td.soft", {colspan: 8}, "No runs match.")));
      issues.replaceChildren(...problems(runs, fill));
    };
    fill();
    return [
      head("Runs", runs.length >= 200 ? "The latest 200 runs." : "New runs show up here while they are still going."),
      kpis([["Runs", int(runs.length)], ["Spent", money(total), runs.length && money(total / runs.length) + " per run"], ["With a problem", int(sick), pct(sick / (runs.length || 1)) + " of runs"],
        times.length && ["Typical time", secs(times[times.length >> 1])], times.length > 19 && ["Slowest 5%", "over " + secs(times[Math.floor(times.length * .95)])]]),
      h("div.cols.c32", 0, perDay(runs), h("section.card", 0, h("header", 0, h("h2", 0, "Needs attention"), h("span.soft.small", 0, "Select one to filter")), issues)),
      h("section.card", 0, h("div.tools", 0,
        h("input", {type: "search", placeholder: "Search name, input or tag", "aria-label": "Search runs", value: ui.q, id: "q", oninput: e => { ui.q = e.target.value; fill(); }}),
        h("select", {"aria-label": "Status", id: "st", onchange: e => { ui.status = e.target.value; fill(); }}, h("option", {value: ""}, "Any status"), Object.keys(STATUS).map(s => h("option", {value: s, selected: ui.status === s}, STATUS[s][1]))),
        h("label", 0, h("input", {type: "checkbox", id: "ev", checked: ui.evals, onchange: e => { ui.evals = e.target.checked; load(false); }}), "Include runs made by evals"), h("span.push"), compare),
        h("div.scroll", 0, h("table", 0, h("thead", 0, headRow), body))),
    ];
  },

  usecases(d) {
    if (!d.cases.length) return h("div.card.empty", 0, h("h1", 0, "No sample use cases here"), h("p.soft", 0, "They come with the sample data."), h("pre", 0, "agentvitals demo"));
    const change = (a, b, show) => a === b || show(a) === show(b) ? show(b) : `${show(a)} → ${show(b)}`;
    return [
      head("Use cases", `${d.cases.length} sample agents, each with something to fix. The companies and numbers are made up.`),
      h("div.cases", 0, d.cases.map(c => {
        const isEval = c.kind === "eval", a = c.before, b = c.after, f = !isEval && a.findings[0];
        const open = isEval ? "eval/" + a.id : "run/" + a.id, both = `${isEval ? "compare" : "diff"}/${a.id}/${b.id}`;
        return h("section.card.case", 0, h("div", 0, h("h2", 0, c.title), h("p.soft.small", 0, isEval ? `${a.name} and ${b.name}` : c.agent)),
          h("p", 0, c.story),
          isEval ? stack(a.summary) : h("p.found" + (f ? "." + LEVEL[f.severity] : ""), 0, f ? [badge(f.rule, f.severity), f.title] : [h("span.badge.ok", 0, icon("ok")), "No problem, but slow and costly"]),
          h("dl.facts", 0, h("dt", 0, "Shows"), h("dd", 0, c.lesson), h("dt", 0, "The fix"), h("dd", 0, c.fix),
            isEval ? [h("dt", 0, "Passed"), h("dd", 0, change(a.summary.pass_rate, b.summary.pass_rate, pct))] : [h("dt", 0, "Cost"), h("dd", 0, change(a.cost, b.cost, money)), h("dt", 0, "Time"), h("dd", 0, change(a.duration, b.duration, secs))]),
          h("div.go2", 0, h("a.button.main", {href: "#/" + open}, isEval ? "Open the eval" : "Open the run"), h("a.button", {href: "#/" + both}, "Compare with the fix")));
      })),
    ];
  },

  run(d) {
    const r = d.run, spans = r.spans, panel = h("section.card"), inspect = h("div.card.inspect"), grid = h("div.trace");
    const paint = () => {
      const s = spans.find(s => s.id === ui.span), focus = document.activeElement?.dataset?.id;
      grid.className = s ? "trace open" : "trace";
      const tabs = h("div.tabs", {role: "tablist"}, [["timeline", "Timeline"], ["flow", "Flow"], ["steps", "Totals"]].map(([k, n]) => h("button", {role: "tab", "aria-selected": String(ui.tab === k), onclick: () => { ui.tab = k; paint(); }}, n)));
      const key = h("div.key", 0, Object.keys(KIND).filter(k => spans.some(s => s.kind === k)).map(k => h("span", 0, h("i", {style: `background:var(--${k})`}), KIND[k])));
      panel.replaceChildren(h("header", 0, tabs, ui.tab !== "steps" && key), {timeline: () => timeline(r, paint), flow: () => flow(r, d.findings), steps: () => totals(d.steps)}[ui.tab]());
      grid.replaceChildren(panel, ...(s ? [inspect] : []));
      if (s) inspect.replaceChildren(...inspector(s, paint));
      if (focus) panel.querySelector(`[data-id="${focus}"]`)?.focus({preventScroll: true});
    };
    paint();
    return [
      head([r.name, " ", status(r.status)], [when(r.started), ", run ", r.id, "  ", r.tags.map(t => [h("span.tag", 0, t), " "])], ["runs", "Runs"], "run/" + r.id),
      kpis([["Cost", cost(r)], ["Time", secs(r.duration)], ["Model calls", int(r.llm_calls)], ["Tool calls", int(r.tool_calls)], ["Input tokens", int(r.input_tokens)], ["Output tokens", int(r.output_tokens)]]),
      (r.input || r.output || r.error) && h("div.cols.c2", 0, said("Input", r.input), r.error ? said("Error", r.error) : said("Output", r.output)),
      card("Diagnosis", d.findings.length > 0 && h("span.soft.small", 0, plural(d.findings.length, "finding")), d.findings.length ? d.findings.map(f => finding(f, paint)) :
        h("div.finding", 0, h("span.badge.ok", 0, icon("ok")), h("div", 0, h("h3", 0, r.status === "running" ? "Nothing looks wrong so far" : "This run looks healthy"), h("p.soft", 0, "No loops, failures, empty searches, cut-off output or runaway prompts.")))),
      grid, promptChart(spans),
    ];
  },

  diff(d) {
    const side = (r, n) => h("section.card.pad", 0, h("p.soft.small", 0, n), h("h2", {style: "margin:2px 0 4px;font-size:17px"}, h("a", saved ? 0 : {href: "#/run/" + r.id}, r.name), " ", status(r.status)), h("p.soft.small", 0, r.input || ""));
    const list = x => x.length ? x.map(k => [h("span.pill", 0, RULE[k][0]), " "]) : h("span.soft", 0, "None");
    const change = (a, b) => { if (a == null || b == null || !a) return "–"; const p = Math.round((b - a) / a * 100); return p ? (p > 0 ? "+" : "−") + Math.abs(p).toLocaleString() + "%" : "same"; };
    const line = (name, a, b, f) => h("tr", 0, h("td", 0, name), h("td.r", 0, a == null ? "–" : f(a)), h("td.r", 0, b == null ? "–" : f(b)), h("td.r.soft", 0, change(a, b)));
    const tokens = r => r.input_tokens + r.output_tokens;
    return [
      head("Compare two runs", "The older run is the first one.", ["runs", "Runs"], `diff/${d.a.id}/${d.b.id}`),
      h("div.cols.c2", 0, side(d.a, "First, " + when(d.a.started)), side(d.b, "Second, " + when(d.b.started))),
      card("Whole run", null, h("table", 0, cols("", ">First", ">Second", ">Change"), h("tbody", 0, line("Cost", d.a.cost, d.b.cost, money), line("Time", d.a.duration, d.b.duration, secs), line("Tokens", tokens(d.a), tokens(d.b), int), line("Model calls", d.a.llm_calls, d.b.llm_calls, int), line("Tool calls", d.a.tool_calls, d.b.tool_calls, int)))),
      h("div.cols.c2", 0, h("section.card.pad", 0, h("h2", {style: "margin-bottom:8px"}, "Problems only in the first"), list(d.fixed)), h("section.card.pad", 0, h("h2", {style: "margin-bottom:8px"}, "Problems only in the second"), list(d.new))),
      card("Cost by step", null, h("div.scroll", 0, h("table", 0, cols("Step", ">Calls, first", ">Calls, second", ">Cost, first", ">Cost, second", ">Change"),
        h("tbody", 0, d.steps.map(s => h("tr", 0, h("td", 0, s.name), h("td.r", 0, s.a ? int(s.a.calls) : "–"), h("td.r", 0, s.b ? int(s.b.calls) : "–"), h("td.r", 0, s.a ? money(s.a.cost) : "–"), h("td.r", 0, s.b ? money(s.b.cost) : "–"), h("td.r.soft", 0, change(s.a?.cost, s.b?.cost)))))))),
    ];
  },

  evals(d) {
    if (!d.evals.length) return h("div.card.empty", 0, h("h1", 0, "No evals yet"), h("p.soft", 0, "Score a set of questions to see whether search or the model is to blame for each wrong answer."),
      h("pre", 0, "agentvitals eval questions.jsonl --target my_app:answer"));
    const compare = compareButton("compare", d.evals);
    return [
      head("Evals", "Each one is a test set, scored answer by answer."),
      h("section.card", 0, h("div.tools", 0, causeKey(), h("span.push"), compare),
        h("div.scroll", 0, h("table", 0, cols("", "Eval", "Result", ">Passed", ">Faithful", ">Questions", "Judge", ">Scored"),
          h("tbody", 0, d.evals.map(e => goRow("eval/" + e.id, [tick(e.id, compare, e.name), h("td", 0, h("a", {href: "#/eval/" + e.id}, e.name), h("div.soft.cut", 0, e.dataset || "")), h("td", {style: "width:32%"}, stack(e.summary)),
            h("td.r", 0, h("b", 0, pct(e.summary.pass_rate))), h("td.r", 0, pct(e.summary.faithfulness)), h("td.r", 0, int(e.summary.items)), h("td", 0, e.judge), h("td.r.soft", 0, when(e.created))])))))),
    ];
  },

  eval(d) {
    const e = d.eval, s = d.summary, list = h("section.card");
    const WHY = {retrieval: ["Retrieval missed", "Search didn't return the fact the answer needed. Fix chunking, ranking or how many results you fetch."],
      generation: ["Generation missed", "The fact was in the search results, but the model left it out. Fix the prompt or the model."],
      hallucination: ["Made-up claim", "The answer has the facts, plus something the sources don't back. Tighten the grounding."]};
    const keys = Object.keys(WHY);
    const buttons = keys.map(k => h("button", {onclick: () => { ui.cause = ui.cause === k ? null : k; fill(); }}, h("b", 0, h("i.c-" + k), int(s.causes[k])), h("strong", 0, WHY[k][0]), h("span.soft.small", 0, WHY[k][1])));
    const fill = () => {
      buttons.forEach((b, i) => b.setAttribute("aria-pressed", ui.cause === keys[i]));
      const items = e.items.filter(i => !ui.cause || i.cause === ui.cause).sort((a, b) => (a.cause === "ok") - (b.cause === "ok"));
      list.replaceChildren(h("header", 0, h("h2", 0, ui.cause ? `${WHY[ui.cause][0]}: ${plural(items.length, "answer")}` : "Answers, problems first"), ui.cause ? h("button", {onclick: () => { ui.cause = null; fill(); }}, "Show all") : null), ...items.map(item));
    };
    fill();
    const measure = (name, v, text) => v == null ? null : h("div.measure", 0, h("span", 0, name), h("i", {style: `--at:${v * 100}%`}), h("b.r", 0, pct(v)), h("span.soft.small", 0, text));
    return [
      head(e.name, `${when(e.created)}, judged by ${e.judge}${e.dataset ? ", " + e.dataset : ""}`, ["evals", "Evals"], "eval/" + e.id),
      h("section.card.pad.score", 0, h("div.ring", {style: `--at:${(s.pass_rate || 0) * 100}%`}, h("div", 0, h("b", 0, pct(s.pass_rate)), h("span.soft.small", 0, `${s.causes.ok} of ${s.scored} passed`))),
        h("div.measures", 0, measure("Faithfulness", s.faithfulness, "Claims in the answers that the sources back up"), measure("Context recall", s.context_recall, "Needed facts that search returned"), measure("Completeness", s.completeness, "Needed facts that made it into the answer"),
          s.cost != null && h("p.soft.small", 0, `Each answer cost ${money(s.cost)} and took ${secs(s.seconds)} on average.`))),
      s.errors > 0 && h("div.card.pad", 0, `${plural(s.errors, "answer")} could not be scored and ${s.errors === 1 ? "is" : "are"} left out of these numbers.`),
      s.bad_quotes > 0 && h("div.card.pad", 0, `The judge gave ${plural(s.bad_quotes, "quote")} that ${s.bad_quotes === 1 ? "isn't" : "aren't"} in the sources. Those claims don't count as supported.`),
      card(s.scored === s.causes.ok ? "Nothing failed" : `Why ${s.scored - s.causes.ok} of ${s.scored} answers failed`, h("span.soft.small", 0, "Select one to filter"), h("div", {style: "padding:0 20px 14px"}, stack(s)), h("div.causes", 0, buttons)),
      list,
    ];
  },

  compare(d) {
    const V = {ok: ["ok", "Not worse"], worse: ["bad", "Worse"], unsure: ["warn", "Could be chance"], invalid: ["bad", "Not valid"]}[d.verdict];
    const why = {ok: "The pass rate held up within the allowed drop.", worse: "The drop is larger than allowed, and too large to be chance.", unsure: "The pass rate dropped, but too few answers changed to rule out chance. Add more questions to be sure.", invalid: "Too many answers could not be scored to trust a comparison."}[d.verdict];
    const list = (title, items, k) => card(title, h("span.soft.small", 0, plural(items.length, "answer")), h("table", 0, h("tbody", 0, items.length ? items.map(i => h("tr", 0, h("td", 0, i.question), h("td.r", 0, pill(CAUSE[i[k]])))) : h("tr", 0, h("td.soft", 0, "None")))));
    const points = Math.round((d.new_rate - d.base_rate) * 100);
    return [
      head([`${d.b.name} against ${d.a.name} `, pill(V)], why, ["evals", "Evals"], `compare/${d.a.id}/${d.b.id}`),
      kpis([["Pass rate", pct(d.new_rate), `was ${pct(d.base_rate)}`], ["Change", points ? (points > 0 ? "+" : "−") + Math.abs(points) + " points" : "None"], ["Got better", int(d.fixed.length)], ["Got worse", int(d.broke.length)], ["Shared questions", int(d.shared)]]),
      h("section.card.pad", 0, [d.a, d.b].map(e => h("div.pair", 0, h("span", {style: "overflow-wrap:anywhere"}, e.name), stack(e.summary), h("b.r", 0, pct(e.summary.pass_rate)))), causeKey()),
      h("div.cols.c2", 0, list("Got better, and what was wrong before", d.fixed, "was"), list("Got worse, and why", d.broke, "cause")),
    ];
  },
};

function problems(runs, refresh) {
  const by = {};
  for (const r of runs) for (const rule of new Set(r.findings.map(f => f.rule))) {
    const f = r.findings.find(f => f.rule === rule), g = by[rule] ??= {rule, n: 0, cost: 0, severity: "warning"};
    g.n++; if (rule === "loop") g.cost += f.cost || 0; if (f.severity === "critical") g.severity = "critical";
  }
  const list = Object.values(by).sort((a, b) => (a.severity === "warning") - (b.severity === "warning") || b.n - a.n).slice(0, 5);
  if (!list.length) return [h("div.finding", 0, h("span.badge.ok", 0, icon("ok")), h("div", 0, h("h3", 0, "All clear"), h("p.soft", 0, "No problems found in these runs.")))];
  return list.map(g => h("button.issue", {"aria-pressed": String(ui.rule === g.rule), onclick: () => { ui.rule = ui.rule === g.rule ? null : g.rule; refresh(); }}, badge(g.rule, g.severity),
    h("span", 0, h("strong", 0, RULE[g.rule][0]), g.cost > 0 && h("span.soft.small", {style: "display:block"}, money(g.cost) + " spent on repeats")), h("span.soft", 0, plural(g.n, "run"))));
}

function finding(f, paint) {
  const worth = {no_cache: "Could save about", loop: "Spent on repeats"}[f.rule];
  return h("div.finding", 0, h("span", 0, badge(f.rule, f.severity)), h("div", 0, h("h3", 0, f.title), h("p", 0, f.detail), h("p.soft.fix", 0, "Fix: " + f.fix)),
    h("div.side", 0, f.cost && worth && h("span", 0, worth + " ", h("b", 0, money(f.cost))),
      f.spans.length > 0 && h("button", {onclick: () => { ui.tab = "timeline"; ui.lit = f.spans; ui.span = f.spans.at(-1); paint(); document.querySelector(".row.on")?.scrollIntoView({block: "center", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth"}); }}, f.spans.length === 1 ? "Show step" : `Show ${f.spans.length} steps`)));
}

function said(title, text) {
  const v = parse(text), plain = text != null && (v === undefined || typeof v === "string");
  return h("section.card.pad", 0, h("h2", {style: "margin-bottom:8px"}, title), text == null ? h("p.soft", 0, "Not recorded") : plain ? h("div.said", 0, v ?? text) : content(text));
}

function ticks(total) {   // about five round steps along the time axis
  const raw = total / 5, base = 10 ** Math.floor(Math.log10(raw)), step = [1, 2, 5, 10].map(x => x * base).find(x => x >= raw);
  return Array.from({length: Math.floor(total / step) + 1}, (_, i) => i * step).filter(t => t / total < .97);
}

function timeline(r, paint) {
  const kids = {}, out = [], ids = new Set(r.spans.map(s => s.id));
  for (const s of r.spans) (kids[ids.has(s.parent_id) ? s.parent_id : ""] ??= []).push(s);
  const total = Math.max(r.duration, .001), marks = ticks(total);
  const walk = (parent, depth) => (kids[parent] || []).forEach(s => {
    const dur = (s.ended ?? r.started + r.duration) - s.started;
    const left = Math.min(99.5, Math.max(0, (s.started - r.started) / total * 100)), width = Math.min(100 - left, dur / total * 100);
    const bad = s.status === "error" || s.attrs.tool_error, busy = s.status === "running", late = left + width > 82;
    out.push(h("button.row" + (s.id === ui.span ? ".on" : "") + (ui.lit.includes(s.id) ? ".lit" : ""), {"data-id": s.id, "aria-pressed": String(s.id === ui.span), onclick: () => { ui.span = ui.span === s.id ? null : s.id; paint(); }},
      h("span.name", {style: `padding-left:${Math.min(depth, 8) * 15}px`}, icon(s.kind, `var(--${s.kind})`), h("span" + (bad ? ".fail" : ""), 0, s.name + (bad ? " (failed)" : busy ? " (running)" : ""))),
      h("span.lane", {tip: `${s.name}\n${secs(dur)}${s.input_tokens != null ? `\n${int(s.input_tokens)} tokens in, ${int(s.output_tokens)} out` : ""}${s.cost != null ? "\n" + money(s.cost) : ""}`},
        marks.map(t => h("u", {style: `left:${t / total * 100}%`})),
        h("i" + (bad ? ".failed" : "") + (busy ? ".busy" : ""), {style: `left:${left}%;width:${width}%;background:var(--${s.kind})`}), h("b", {style: late ? `right:${100 - left}%;margin-right:5px` : `left:${left + width}%;margin-left:5px`}, secs(dur)))));
    walk(s.id, depth + 1);
  });
  walk("", 0);
  if (!out.length) return h("p.soft", {style: "padding:4px 20px 18px"}, "No steps recorded yet.");
  return h("div.rows", {onkeydown: e => {
    const move = {ArrowDown: "nextElementSibling", ArrowUp: "previousElementSibling"}[e.key], next = move && document.activeElement[move];
    if (next?.dataset.id) { e.preventDefault(); next.focus(); if (ui.span) next.click(); }
  }}, h("div.ruler", 0, h("span"), h("div", 0, marks.map(t => h("span", {style: `left:${t / total * 100}%`}, t ? secs(t) : "0")))), out);
}

function flow(r, findings) {   // which step led to which, with a count on each arrow
  const parents = new Set(r.spans.map(s => s.parent_id)), seq = r.spans.filter(s => s.kind !== "step" || !parents.has(s.id));
  if (!seq.length) return h("p.soft", {style: "padding:4px 20px 18px"}, "No steps recorded yet.");
  const nodes = new Map(), edges = new Map(), looped = new Set(findings.filter(f => f.severity === "critical").flatMap(f => f.spans));
  let prev = null;
  for (const s of seq) {
    const n = nodes.get(s.name) ?? {i: nodes.size, name: s.name, kind: s.kind, calls: 0, time: 0, cost: 0, bad: false};
    n.calls++; n.time += (s.ended ?? s.started) - s.started; n.cost += s.cost || 0; n.bad ||= looped.has(s.id); nodes.set(s.name, n);
    if (prev) { const k = prev.i + "," + n.i; edges.set(k, (edges.get(k) || 0) + 1); }
    prev = n;
  }
  const W = 164, H = 66, GAP = 92, list = [...nodes.values()], x = i => 12 + i * (W + GAP);
  const far = Math.max(1, ...[...edges.keys()].map(k => { const [a, b] = k.split(",").map(Number); return Math.abs(a - b); }));
  const bend = 34 + far * 16, top = bend + 14, height = top * 2 + H, width = x(list.length) - GAP + 12;
  const arrow = ([key, n]) => {
    const [a, b] = key.split(",").map(Number), size = 1.4 + Math.min(4, Math.log2(n)); let d, tx, ty;
    if (b === a + 1) { d = `M${x(a) + W} ${top + H / 2}H${x(b) - 8}`; tx = x(b) - GAP / 2; ty = top + H / 2 - 9; }
    else if (a === b) { d = `M${x(a) + W * .3} ${top}c0 -34 ${W * .4} -34 ${W * .4} -7`; tx = x(a) + W / 2; ty = top - 31; }
    else { const down = b < a, y0 = down ? top + H : top, dip = (18 + Math.abs(a - b) * 16) * (down ? 1 : -1), x1 = x(a) + W * (down ? .4 : .6), x2 = x(b) + W * (down ? .6 : .4);
      d = `M${x1} ${y0}C${x1} ${y0 + dip * 1.3} ${x2} ${y0 + dip * 1.3} ${x2} ${y0 + (down ? 8 : -8)}`; tx = (x1 + x2) / 2; ty = y0 + dip + (down ? 17 : -8); }
    return [h("path", {d, "stroke-width": size, "marker-end": "url(#tip-arrow)"}), n > 1 && h("text.d", {x: tx, y: ty}, `${n} times`)];
  };
  const short = t => t.length > 20 ? t.slice(0, 19) + "…" : t;
  return h("div.flow", 0, h("svg", {width, height, viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": "Steps in the order they started: " + list.map(n => `${n.name}, ${n.calls} calls`).join("; ")},
    h("defs", 0, h("marker", {id: "tip-arrow", viewBox: "0 0 8 8", refX: 2, refY: 4, markerWidth: 9, markerHeight: 9, markerUnits: "userSpaceOnUse", orient: "auto"}, h("path", {d: "M0 0L8 4L0 8z", style: "fill:var(--soft);stroke:none"}))),
    [...edges].map(arrow),
    list.map(n => h("g", {tip: `${n.name}\n${plural(n.calls, "call")}, ${secs(n.time)}, ${money(n.cost)}`}, h("rect", {x: x(n.i), y: top, width: W, height: H, rx: 10, style: `stroke:var(--${n.bad ? "bad" : "line"})`}), h("rect", {x: x(n.i) + 12, y: top + 12, width: 10, height: 10, rx: 3, style: `fill:var(--${n.kind});stroke:none`}),
      h("text.t", {x: x(n.i) + W / 2 + 6, y: top + 27}, short(n.name)), h("text.d", {x: x(n.i) + W / 2, y: top + 48}, `${plural(n.calls, "call")}, ${n.cost ? money(n.cost) : secs(n.time)}`)))),
    h("p.soft.small", {style: "text-align:center"}, "Arrows follow the order in which steps started. A red outline marks a step with a critical finding."));
}

const totals = steps => h("div.scroll", 0, h("table", 0, cols("Step", ">Calls", ">Failed", ">Time", ">Tokens", ">Cost"),
  h("tbody", 0, steps.map(s => h("tr", 0, h("td", 0, s.name), h("td.r", 0, int(s.calls)), h("td.r", 0, int(s.errors)), h("td.r", 0, secs(s.seconds)), h("td.r", 0, int(s.tokens)), h("td.r", 0, money(s.cost)))))));

function content(text) {   // a chat history reads as messages, anything else as text
  const v = parse(text), list = Array.isArray(v) ? v : v?.messages;
  if (!Array.isArray(list) || !list.length || !list.every(m => m && typeof m === "object" && "role" in m)) return h("pre", 0, pretty(text) ?? "Not recorded");
  const ROLE = {human: "user", user: "user", ai: "ai", assistant: "ai", tool: "tool"}, NAME = {user: "User", ai: "Assistant", tool: "Tool result"};
  const show = m => { const k = ROLE[m.role]; return h("div.msg." + (k || "x"), 0, h("b", 0, NAME[k] || m.role), typeof m.content === "string" ? m.content : m.content == null ? "" : JSON.stringify(m.content, null, 2), (m.tool_calls || []).map(c => h("div.soft", 0, `Calls ${c.name ?? c.function?.name}(${JSON.stringify(c.args ?? c.function?.arguments ?? {})})`))); };
  const box = h("div.msgs"), early = list.length - 4;
  if (early > 0) box.append(h("button", {style: "justify-self:start", onclick: e => { e.target.replaceWith(...list.slice(0, early).map(show)); }}, `Show ${plural(early, "earlier message")}`));
  box.append(...list.slice(-4).map(show));
  return box;
}

function inspector(s, paint) {
  const facts = [["Kind", KIND[s.kind]], s.model && ["Model", s.model], ["Time", s.ended ? secs(s.ended - s.started) : "still running"],
    s.input_tokens != null && ["Input", int(s.input_tokens) + " tokens" + (s.cache_read ? `, ${int(s.cache_read)} from cache` : "")], s.output_tokens != null && ["Output", int(s.output_tokens) + " tokens"], s.kind === "llm" && ["Cost", money(s.cost)],
    ...Object.entries(s.attrs).map(([k, v]) => [k.replaceAll("_", " "), typeof v === "string" ? v : JSON.stringify(v)])].filter(Boolean);
  const copy = text => h("button", {onclick: async e => { try { await navigator.clipboard.writeText(pretty(text)); e.target.textContent = "Copied"; } catch { e.target.textContent = "Couldn't copy"; } }}, "Copy");
  const block = (name, text) => h("section", 0, h("div.label", 0, name, text != null && copy(text)), text == null ? h("p.soft", 0, "Not recorded") : content(text));
  return [h("header", 0, h("h2", 0, s.name), h("button", {onclick: () => { ui.span = null; ui.lit = []; paint(); }}, "Close")),
    h("section", 0, h("dl.facts", 0, facts.map(([k, v]) => [h("dt", 0, k), h("dd", 0, v)]))),
    s.error && block("Error", s.error), block("Input", s.input), block("Output", s.output)].filter(Boolean);
}

function bars(values, labels, max, format) {   // values: [{parts: [[height, color]], tip}]
  const every = Math.ceil(labels.length / 10);
  return h("div.plot", 0, h("div.y", 0, h("span", 0, format(max)), h("span", 0, format(max / 2)), h("span", 0, "0")),
    h("div.bars", 0, values.map(v => h("div", {tip: v.tip}, v.parts.filter(([n]) => n).map(([n, c]) => h("i", {style: `height:${n / max * 100}%;background:var(--${c})`}))))),
    h("div.x", 0, labels.map((l, i) => h("span", 0, i % every ? "" : l))));
}
const round = x => { const b = 10 ** Math.floor(Math.log10(x)); return [1, 1.2, 1.6, 2, 3, 4, 5, 6, 8, 10].map(m => m * b).find(v => v >= x * .9999); };

function promptChart(spans) {
  const calls = spans.filter(s => s.kind === "llm" && s.input_tokens);
  if (calls.length < 3) return null;
  const any = calls.some(s => s.cache_read), max = round(Math.max(...calls.map(s => s.input_tokens)));
  return card("Prompt size, call by call", any ? h("div.key", 0, h("span", 0, h("i", {style: "background:var(--llm)"}), "Full price"), h("span", 0, h("i", {style: "background:var(--step)"}), "Read from cache")) : h("span.soft.small", 0, "Input tokens"),
    bars(calls.map((s, i) => ({parts: [[s.input_tokens - (s.cache_read || 0), "llm"], [s.cache_read || 0, "step"]], tip: `Call ${i + 1}: ${s.name}\n${int(s.input_tokens)} input tokens${s.cache_read ? `\n${int(s.cache_read)} from cache` : ""}`})), calls.map((_, i) => String(i + 1)), max, int));
}

function perDay(runs) {
  const day = t => new Date(t * 1000).setHours(0, 0, 0, 0), sums = {}, days = [];
  for (const r of runs) { const s = sums[day(r.started)] ??= {cost: 0, n: 0}; s.cost += r.cost || 0; s.n++; }
  const keys = Object.keys(sums).map(Number).sort((a, b) => a - b), end = keys.at(-1) ?? new Date().setHours(0, 0, 0, 0);
  const d = new Date(end); d.setDate(d.getDate() - Math.min(29, Math.max(6, Math.round((end - (keys[0] ?? end)) / 864e5))));
  for (; d.getTime() <= end; d.setDate(d.getDate() + 1)) days.push(d.getTime());
  const top = Math.max(...days.map(d => sums[d]?.cost || 0)), name = d => new Date(d).toLocaleDateString([], {month: "short", day: "numeric"});
  const short = x => !x ? "0" : "$" + (x >= 10 ? x.toFixed(0) : x >= .1 ? x.toFixed(2) : x.toPrecision(2));
  return card("Cost per day", null, top ? bars(days.map(d => ({parts: [[sums[d]?.cost || 0, "llm"]], tip: `${name(d)}\n${money(sums[d]?.cost || 0)}, ${plural(sums[d]?.n || 0, "run")}`})), days.map(name), round(top), short) : h("p.soft", {style: "padding:0 20px 18px"}, "No priced model calls yet."));
}

function stack(s) {
  const text = Object.entries(s.causes).map(([k, n]) => `${CAUSE[k][1]}: ${n}`).join("\n");
  return h("div.stack", {tip: text, role: "img", "aria-label": text}, Object.entries(s.causes).filter(([, n]) => n).map(([k, n]) => h("i.c-" + k, {style: `flex:${n}`})));
}
const causeKey = () => h("div.key", 0, Object.entries(CAUSE).map(([k, [, n]]) => h("span", 0, h("i.c-" + k), n)));

function marked(answer, claims) {   // underline the parts the sources don't back, where the claim is a direct quote
  let out = [answer];
  for (const c of claims) if (c.verdict !== "supported" || !c.quote_ok) out = out.flatMap(t => {
    const at = typeof t === "string" && c.text ? t.indexOf(c.text) : -1;
    return at < 0 ? [t] : [t.slice(0, at), h("mark", 0, c.text), t.slice(at + c.text.length)];
  });
  return out;
}

function item(i) {
  if (i.error) return h("details.item", {"data-id": i.id}, h("summary", 0, h("span", 0, i.question), pill(["warn", "Not scored"])), h("div", 0, h("pre", 0, i.error)));
  const claim = c => c.verdict !== "supported" ? (c.verdict === "contradicted" ? ["bad", "Contradicted"] : ["bad", "Not in sources"]) : c.quote_ok ? ["ok", "Supported"] : ["warn", "Quote not real"];
  const fact = f => !f.in_context ? ["bad", "Not retrieved"] : f.in_answer ? ["ok", "In the answer"] : ["bad", "Left out"];
  const row = (p, text, quote) => h("div.check", 0, h("span", 0, pill(p)), h("div", 0, text, quote && h("q", 0, quote)));
  return h("details.item", {"data-id": i.id}, h("summary", 0, h("span", 0, i.question), pill(CAUSE[i.cause])), h("div", 0,
    h("div", 0, h("h3", 0, "Answer"), h("p", 0, marked(i.answer, i.claims)), i.run_id && !saved && h("p.small", {style: "margin-top:4px"}, h("a", {href: "#/run/" + i.run_id}, "See the run that produced it"))),
    i.facts.length > 0 && h("div", 0, h("h3", 0, "Facts it should have"), i.facts.map(f => row(fact(f), f.text, f.quote))),
    i.claims.length > 0 && h("div", 0, h("h3", 0, "Claims it made"), i.claims.map(c => row(claim(c), c.text, c.quote))),
    h("div", 0, h("h3", 0, `What search returned (${i.contexts.length})`), h("pre", 0, i.contexts.join("\n\n") || "Nothing"))));
}

function draw(d) {
  const at = document.activeElement?.id, open = new Set([...document.querySelectorAll("details[open]")].map(x => x.dataset.id));
  $("tip").hidden = true;
  $("main").replaceChildren(...[views[d.view](d)].flat().filter(Boolean));
  document.querySelectorAll("details.item").forEach(x => { x.open = open.has(x.dataset.id); });
  if (at) $(at)?.focus();
  document.title = {run: d.run?.name, eval: d.eval?.name, evals: "Evals", runs: "Runs", usecases: "Use cases", diff: "Compare runs", compare: "Compare evals"}[d.view] + " · AgentVitals";
  if (d.db) $("db").textContent = d.db;
}
const live = on => $("live").replaceChildren(h("span.dot" + (on ? "" : ".off")), on ? "Live" : "Not running. Start it again with: agentvitals ui");

let last = "", route = "", demo = false;   // demo: this database holds the sample use cases
async function load(fresh) {
  const path = location.hash.slice(2) || (demo ? "usecases" : "runs");
  if (fresh) { last = ""; route = path; Object.assign(ui, {span: null, lit: [], cause: null, tab: "timeline"}); pick.clear(); scrollTo(0, 0); }
  const on = /^(eval|compare)/.test(path) ? "evals" : path === "usecases" ? path : "runs";
  if (fresh) $("nav").replaceChildren(...[demo && ["usecases", "Use cases"], ["runs", "Runs"], ["evals", "Evals"]].filter(Boolean).map(([p, n]) => h("a" + (p === on ? ".on" : ""), {href: "#/" + p, "aria-current": p === on ? "page" : null}, icon(p), n)));
  let text;
  try {
    const res = await fetch("/api/" + path + (path === "runs" && ui.evals ? "/all" : ""));
    text = await res.text();
    live(true);
    if (route !== path) return;               // the person moved on while this loaded
    if (!res.ok) { last = ""; return $("main").replaceChildren(h("div.card.empty", 0, h("h1", 0, "Can't show this"), h("p.soft", 0, JSON.parse(text).error))); }
  } catch { live(false); return last = ""; }
  if (text === last) return;
  last = text;
  draw(JSON.parse(text));
}

const root = document.documentElement, dark = matchMedia("(prefers-color-scheme: dark)");
let choice = null;
try { choice = localStorage.getItem("agentvitals-theme"); } catch { /* storage can be blocked in a local file */ }
const theme = () => { root.dataset.theme = choice || (dark.matches ? "dark" : "light"); $("theme").textContent = root.dataset.theme === "dark" ? "Light mode" : "Dark mode"; };
$("theme").addEventListener("click", () => { choice = root.dataset.theme === "dark" ? "light" : "dark"; try { localStorage.setItem("agentvitals-theme", choice); } catch { /* same */ } theme(); });
dark.addEventListener("change", theme);
theme();

if (saved) {
  document.querySelector(".brand").removeAttribute("href");
  $("db").textContent = "Saved report";
  draw(saved);
} else {
  addEventListener("hashchange", () => load(true));
  fetch("/api/usecases").then(r => r.json()).then(d => { demo = d.cases.length > 0; }).catch(() => {}).then(() => load(true));
  setInterval(() => { if (!document.hidden) load(false); }, 2000);
}
