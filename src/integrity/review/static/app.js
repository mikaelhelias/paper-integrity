"use strict";
// ---------------------------------------------------------------------------------------
// Vocabulary
const VERDICTS = [
  ["confirmed", "Problem confirmed", "1"],
  ["benign", "Benign", "2"],
  ["false_positive", "False positive", "3"]];
const VERDICT_SHORT = { confirmed: "Confirmed", benign: "Benign", false_positive: "False positive" };
// Groups of finding categories, as the queue filters show them
const KINDS = [
  { key: "images", label: "Image copies", cats: ["image_duplication"] },
  { key: "across", label: "In other papers", cats: ["image_reuse_across_papers", "text_reuse_across_papers", "values_reused_across_papers", "provenance_cluster"] },
  { key: "backgrounds", label: "Edited backgrounds", cats: ["background_edit", "blot_background_painted", "blot_background_cloned", "blot_background_reuse"] },
  { key: "hidden", label: "Hidden text", cats: ["hidden_text"] },
  { key: "injection", label: "Prompt injection", cats: ["prompt_injection", "visible_instruction"] },
  { key: "chatbot", label: "Chatbot text", cats: ["leftover_chatbot_text", "residual_prompt"] },
  { key: "aitext", label: "Writing style", cats: ["ai_text"] },
  { key: "tortured", label: "Tortured phrases", cats: ["tortured_phrases", "tortured_phrases_in_references"] },
  { key: "references", label: "References", cats: ["reference_not_found", "reference_mismatch", "reference_identifier_error", "reference_retracted", "reference_expression_of_concern", "reference_citation_concentration"] },
  { key: "celllines", label: "Cell lines & reagents", cats: ["misidentified_cell_line", "reagent_sequence_error"] },
  { key: "statistics", label: "Statistics & numbers", cats: ["statistical_inconsistency", "numerical_inconsistency"] },
  { key: "prng", label: "PRNG / synthetic data", cats: ["prng_generated_data"] },
  { key: "approvals", label: "Approval & trial numbers", cats: ["approval_number_reuse", "trial_registration_mismatch"] },
  { key: "notices", label: "Retractions & corrections", cats: ["publication_notice"] },
  { key: "pubpeer", label: "PubPeer", cats: ["pubpeer_comment_on_paper", "pubpeer_comment_on_reference"] },
  { key: "metadata", label: "Metadata & provenance", cats: ["ai_image_metadata", "content_credentials", "provenance_anomaly"] }];
const KIND_OF = Object.fromEntries(KINDS.flatMap(k => k.cats.map(c => [c, k])));
const PRIORITIES = ["high", "medium", "low", "none"];
const STRENGTH_RANK = { strong: 3, moderate: 2, weak: 1, info: 0 };
const MAX_LEGENDS_CACHE = 100;
// What a reviewer should look at, per category
const CHECK = {
  image_duplication: "Are the two images the same picture? Flicker between them: a copy stands still. Then check whether reuse is ALLOWED (same sample at different magnification/scale bar, boxed zoom inset, declared shared/reprobed control, different exposure, or main vs. uncropped supplementary blot -> Benign) or DISALLOWED (presented as different samples, treatments, or conditions, or a rotated/mirrored wet-lab copy -> Problem confirmed).",
  image_reuse_across_papers: "Is this the same picture as in the other paper? Check whether this is ALLOWED reuse (explicitly cited/disclosed as reproduced from the earlier paper or a shared dataset/control) or DISALLOWED (presented as new independent experimental data without disclosure).",
  text_reuse_across_papers: "Does this paragraph or numeric table row appear in another paper in the collection? Check whether they are versions of the same study or recycled content.",
  values_reused_across_papers: "Read both passages: do the same exact values describe different organisms, samples or experiments? Same sample or sequencing run reported in both (and said so), an earlier version of the same study, or a value both quote -> Benign. Results given as each paper's own measurement -> Problem confirmed; then check the values against the paper's own deposited data and arithmetic.",
  background_edit: "Boost the contrast and look along the marked panel: does the background change abruptly along a straight line? A marked, declared splice is acceptable.",
  blot_background_painted: "The levels are narrowed around the membrane's own tone, which makes its faint grain visible; areas without any grain are tinted red. Do they have one exact tone and an outline that follows where something was covered? Square blocks over the whole background are JPEG compression, not painting.",
  blot_background_cloned: "With the levels narrowed, do the two marked areas show the same speckles in the same places? A regular raster or weave repeats everywhere and is harmless.",
  blot_background_reuse: "Flicker between the two images with the levels narrowed. If the speckles stand still while the bands change, one background was used for two blots. A membrane stripped and probed again, or two crops of one exposure, is legitimate: the caption should say so.",
  hidden_text: "Is the text hidden on purpose, and does it matter? Layout artefacts are common; text written for machines (search engines, AI tools) is not.",
  prompt_injection: "Does the hidden text try to instruct an AI system or a reviewer (\"give a positive review\", \"ignore previous instructions\")?",
  visible_instruction: "Is this an instruction addressed to an AI system or a reviewer, rather than part of the paper's subject?",
  ai_text: "Read the marked passages: do they read like LLM-polished prose (\"pivotal\", \"underscores\", \"multifaceted\", \"delves\")? Does the paper declare AI use for writing? Declared language editing is usually allowed.",
  leftover_chatbot_text: "Is this chatbot output left in the paper (\"As an AI language model…\", \"Certainly, here is…\"), or a quotation the paper discusses?",
  tortured_phrases: "Is the wording a garbled synonym of the usual term? Several in one paper suggest paraphrasing software.",
  tortured_phrases_in_references: "Are reference titles reworded? Real titles are cited as published.",
  reference_not_found: "Can you find the cited work? Search its title; books, reports and old or regional venues are often missing from the indexes.",
  reference_mismatch: "Does the identifier lead to a different work than the one cited?",
  reference_identifier_error: "Does the identifier exist at all?",
  reference_retracted: "Is the cited work retracted, and does the paper rely on it?",
  reference_expression_of_concern: "A cited work carries an Expression of Concern; check whether this paper's conclusions rely on it.",
  reference_citation_concentration: "A very large share of resolved references share the same first author; check whether this is a narrow follow-up study or unusual citation stacking.",
  ai_image_metadata: "The image file says it was made or edited by an AI tool. Is that disclosed in the paper?",
  content_credentials: "The image carries content credentials; read what they say about how it was made.",
  misidentified_cell_line: "Cellosaurus records this cell line as misidentified or contaminated (it is in the ICLAC Register). Does the paper rely on its claimed tissue of origin without acknowledging contamination or authenticating the stock?",
  reagent_sequence_error: "Verify the listed PCR primer, siRNA or shRNA sequence against NCBI BLAST and check whether sequences were copied between rows or targets.",
  provenance_anomaly: "Check the manuscript's contact email and PDF metadata timestamps for editing or provenance irregularities.",
  provenance_cluster: "Multiple unrelated papers in this collection share the same hidden metadata author name, which does not appear in their visible author lists.",
  approval_number_reuse: "Could one approval cover all these papers? Compare the samples, people, countries and dates with what this paper did. Tissue banks, cohorts, follow-up analyses and tissue suppliers share a number legitimately; only the approval document settles it.",
  trial_registration_mismatch: "Open the registry record: is it this paper's study? A mistyped digit is the usual cause.",
  publication_notice: "Open the notice: what does it say about the paper, and does it concern the figures or data marked here?",
  pubpeer_comment_on_paper: "Open the linked PubPeer thread to read existing post-publication peer-review comments on this DOI.",
  pubpeer_comment_on_reference: "Check the linked PubPeer threads for cited works to see whether this paper relies on questioned findings.",
  statistical_inconsistency: "Compare the reported test statistic, degrees of freedom, and p-value. Check whether a typo, rounding, or multiple-comparison adjustment explains the discrepancy, or whether significance changes.",
  numerical_inconsistency: "Check the reported mean, sample size, percentage, or repeated table row against the surrounding text and tables.",
  prng_generated_data: "This plotted or tabulated numeric sequence matches a deterministic random-number generator (e.g. NumPy seed 42, R set.seed, or MATLAB rng) up to linear scaling. Check whether the figure or table is disclosed as simulated/illustrative, or presented as measured experimental data.",
};

// ---------------------------------------------------------------------------------------
// Helpers
function el(tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "style") node.setAttribute("style", v);
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat(Infinity)) if (c !== null && c !== undefined && c !== false) node.append(c instanceof Node ? c : String(c));
  return node;
}
async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).error || res.statusText);
  return (res.headers.get("Content-Type") || "").startsWith("application/json") ? res.json() : res.text();
}
const POST = { method: "POST", headers: { "Content-Type": "application/json", "X-Integrity-Review": "1" } };
const store = {
  get(k, d) { try { const v = localStorage.getItem("integrity." + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem("integrity." + k, JSON.stringify(v)); } catch (e) { /* storage off */ } },
};
function fileName(path) { return path.replace(/\\/g, "/").split("/").slice(-2).join("/"); }
function where(loc) {
  if (!loc) return "document";
  const parts = [];
  if (loc.figure) parts.push(loc.figure);
  if (loc.page) parts.push("page " + loc.page);
  if (loc.source) parts.push(loc.source);
  if (loc.section && !["body", "figure"].includes(loc.section)) parts.push(loc.section);
  if (!parts.length && loc.section === "figure") parts.push("figure");
  return parts.join(" · ") || "document";
}
function identifiersOf(paper) {
  const r = paper.report, out = [];
  const pmc = (paper.path.match(/PMC\d{5,}/) || [])[0];
  if (pmc) out.push(pmc);
  if (r.paper.arxiv) out.push("arXiv " + r.paper.arxiv);
  else { const ax = (paper.path.match(/(?<![\d.])\d{4}\.\d{4,5}(v\d+)?(?![\d.])/) || [])[0]; if (ax) out.push("arXiv " + ax); }
  if (r.paper.doi) out.push("doi " + r.paper.doi);
  return out;
}
const PAIR_COLOURS = ["#db2626", "#1a66e6", "#1a9933", "#d98000", "#9933bf", "#0099a6"];
function pairColour(n) { return PAIR_COLOURS[(n - 1) % PAIR_COLOURS.length]; }
function clipUrl(paperId, loc, margin = 4) {
  const [x0, y0, x1, y1] = loc.bbox;
  const clip = [x0 - margin, y0 - margin, x1 + margin, y1 + margin].map(v => v.toFixed(1)).join(",");
  return `/api/papers/${paperId}/page/${loc.page}.png?clip=${clip}`;
}
function pageUrl(paperId, loc) {
  return `/api/papers/${paperId}/page/${loc.page}.png` + (loc.bbox ? "?hl=" + loc.bbox.map(v => v.toFixed(1)).join(",") : "");
}
function isPdf() { return state.current && state.current.report.file.format === "pdf"; }

// How to show the second image of a pair so that it lines up with the first: the inverse of
// what the check found (the second image was found turned/mirrored relative to the first).
// Each entry: [rotation in degrees, clockwise, applied after the mirror; mirror left-right; mirror top-bottom]
const ALIGN = {
  "identical": [0, false, false],
  "rotated 90°": [-90, false, false], "rotated 180°": [180, false, false], "rotated 270°": [90, false, false],
  "mirrored": [0, true, false], "mirrored and rotated 90°": [-90, true, false],
  "mirrored and rotated 180°": [180, true, false], "mirrored and rotated 270°": [90, true, false],
  "flipped upside down": [0, false, true],
};

// ---------------------------------------------------------------------------------------
// State
const state = {
  papers: [], current: null, focus: 0,
  filters: Object.assign({ q: "", status: "todo", priorities: [], kinds: [], sort: "priority", needsReviewOnly: false, autoAdvance: false }, store.get("filters", {})),
  pairIndex: {},   // finding key -> selected pair
  compare: {},     // finding key -> { mode: "side" | "flicker", aligned: true, boost: false }
  legends: new Map(),
  prefetched: new Set(),
  openSeq: 0,
  openAbort: null,
};

const QUICK_NOTES = {
  image_duplication: [
    ["benign", "Diff. magnification (allowed)", "Same sample shown at different magnification / scale bar (allowed reuse)."],
    ["benign", "Shared control (allowed)", "Shared/reprobed loading control explicitly declared in figure legend (allowed reuse)."],
    ["benign", "Uncropped supplement", "Main figure panel matches its own uncropped supplementary blot (allowed reuse)."],
    ["confirmed", "Rotated/mirrored copy", "Rotated or mirrored wet-lab panel across distinct conditions; warrants source-data inspection."],
    ["confirmed", "Diff. samples/conditions", "Identical or overlapping region presented under different sample or treatment labels."],
  ],
  blot_background_reuse: [
    ["benign", "Reprobed membrane", "Same membrane stripped and probed again, or two crops of one exposure."],
    ["confirmed", "Composed image", "Same background texture under different bands in images of different products."],
  ],
  blot_background_painted: [
    ["false_positive", "JPEG compression", "The flat areas are square compression blocks, not painted patches."],
    ["confirmed", "Painted over", "Areas of one exact tone cover part of the membrane."],
  ],
  image_reuse_across_papers: [
    ["benign", "Cited reuse (allowed)", "Explicitly cited and disclosed as reproduced from the earlier publication."],
    ["confirmed", "Undisclosed cross-paper reuse", "Same image panel presented as new independent data across separate publications."],
  ],
};

// ---------------------------------------------------------------------------------------
// Queue
async function loadPapers() {
  try {
    state.papers = await api("/api/papers");
    renderFilters();
    renderList();
  } catch (e) {
    toast("Could not load papers: " + e.message);
  }
}

function paperKinds(p) {
  const out = new Map();
  for (const [cat, info] of Object.entries(p.kinds || {})) {
    const k = KIND_OF[cat] || { key: cat, label: cat.replace(/_/g, " ") };
    const prev = out.get(k.key);
    if (!prev) out.set(k.key, { kind: k, strength: info.strength, items: info.items });
    else { prev.items += info.items; if (STRENGTH_RANK[info.strength] > STRENGTH_RANK[prev.strength]) prev.strength = info.strength; }
  }
  return [...out.values()].sort((a, b) => STRENGTH_RANK[b.strength] - STRENGTH_RANK[a.strength]);
}

function matches(p, ignore) {
  const f = state.filters;
  if (ignore !== "status") {
    if (f.status === "todo" && !(p.status === "to review" || p.status === "in progress")) return false;
    if (f.status === "done" && p.status !== "reviewed") return false;
    if (f.status === "confirmed" && !p.confirmed) return false;
  }
  if (ignore !== "priority" && f.priorities.length && !f.priorities.includes(p.priority)) return false;
  if (ignore !== "kinds" && f.kinds.length && !paperKinds(p).some(k => f.kinds.includes(k.kind.key))) return false;
  if (f.needsReviewOnly) {
    if (p.allowed_only || p.opinion_priority === "none" || (typeof p.needs_review === "number" && p.needs_review === 0)) return false;
  }
  if (f.q) {
    const q = f.q.toLowerCase();
    if (!((p.title || "").toLowerCase().includes(q) || p.path.toLowerCase().includes(q) || (p.link || "").toLowerCase().includes(q))) return false;
  }
  return true;
}

function renderFilters() {
  const f = state.filters;
  const searchEl = document.getElementById("search");
  if (document.activeElement !== searchEl) searchEl.value = f.q;
  document.getElementById("sort").value = f.sort;
  document.getElementById("needs-review-toggle")?.classList.toggle("on", !!f.needsReviewOnly);
  document.getElementById("auto-advance-toggle")?.classList.toggle("on", !!f.autoAdvance);
  document.querySelectorAll("#status button").forEach(b => b.classList.toggle("on", b.dataset.v === f.status));
  const pr = document.getElementById("priority-chips");
  pr.replaceChildren(el("span", { class: "label" }, "Priority"));
  for (const p of PRIORITIES) {
    const n = state.papers.filter(x => x.priority === p && matches(x, "priority")).length;
    if (!n && !f.priorities.includes(p)) continue;
    pr.append(el("button", { class: "chip" + (f.priorities.includes(p) ? " on" : ""), onclick: () => toggle("priorities", p) },
      p, el("span", { class: "n" }, n)));
  }
  const kc = document.getElementById("kind-chips");
  kc.replaceChildren(el("span", { class: "label" }, "Kind of finding"));
  for (const k of KINDS) {
    const n = state.papers.filter(x => paperKinds(x).some(y => y.kind.key === k.key) && matches(x, "kinds")).length;
    if (!n && !f.kinds.includes(k.key)) continue;
    kc.append(el("button", { class: "chip" + (f.kinds.includes(k.key) ? " on" : ""), onclick: () => toggle("kinds", k.key) },
      k.label, el("span", { class: "n" }, n)));
  }
  const active = f.priorities.length + f.kinds.length;
  document.getElementById("filters-toggle").textContent = "Filters" + (active ? ` (${active})` : "");
  if (f.priorities.length || f.kinds.length || f.q)
    kc.append(el("button", { class: "clear", onclick: () => { Object.assign(f, { priorities: [], kinds: [], q: "" }); searchEl.value = ""; saveFilters(); } }, "Clear filters"));
}

function toggle(field, value) {
  const list = state.filters[field];
  const i = list.indexOf(value);
  if (i >= 0) list.splice(i, 1); else list.push(value);
  saveFilters();
}
function saveFilters() { store.set("filters", state.filters); renderFilters(); renderList(); }

function visiblePapers() {
  const shown = state.papers.filter(p => matches(p));
  const rank = { high: 3, medium: 2, low: 1, none: 0 };
  const s = state.filters.sort;
  shown.sort((a, b) =>
    s === "opinion" ? (rank[b.opinion_priority || b.priority] - rank[a.opinion_priority || a.priority]) || (rank[b.priority] - rank[a.priority]) || (b.findings - a.findings)
    : s === "citations" ? ((b.citation_count ?? -1) - (a.citation_count ?? -1)) || (rank[b.priority] - rank[a.priority])
    : s === "impact" ? ((b.journal_impact_2yr ?? -1) - (a.journal_impact_2yr ?? -1)) || (rank[b.priority] - rank[a.priority])
    : s === "findings" ? (b.findings - a.findings) || (rank[b.priority] - rank[a.priority])
    : s === "recent" ? (b.checked_at || 0) - (a.checked_at || 0)
    : s === "title" ? (a.title || a.path).localeCompare(b.title || b.path)
    : (rank[b.priority] - rank[a.priority]) || (b.findings - a.findings) || (a.id - b.id));
  return shown;
}

function renderList() {
  const list = document.getElementById("list");
  const shown = visiblePapers();
  list.replaceChildren(el("div", { class: "shown" }, `${shown.length} of ${state.papers.length} papers`));
  for (const p of shown) {
    const kinds = paperKinds(p);
    list.append(el("div", { class: `item pr-${p.priority}` + (state.current && state.current.id === p.id ? " active" : ""),
        role: "option", "aria-selected": state.current && state.current.id === p.id ? "true" : "false", "data-id": p.id,
        onclick: () => openPaper(p.id) },
      el("div", { class: "t" }, p.title || fileName(p.path)),
      kinds.length ? el("div", { class: "kinds" }, kinds.map(k =>
        el("span", { class: "tag " + k.strength, title: `${k.kind.label}: strongest finding ${k.strength}` },
          k.kind.label + (k.items > 1 ? " · " + k.items : "")))) : null,
      el("div", { class: "m" },
        el("span", { class: "badge " + p.priority }, p.priority),
        p.findings ? (p.status === "reviewed"
          ? el("span", { class: "done-mark" }, p.confirmed ? `✓ reviewed · ${p.confirmed} confirmed` : "✓ reviewed")
          : el("span", {}, el("span", { class: "mini" }, el("i", { style: `width:${100 * p.reviewed / p.findings}%` })), ` ${p.reviewed}/${p.findings}`))
          : el("span", {}, "no findings"),
        el("span", { class: "file", title: p.path }, fileName(p.path)))));
  }
  if (shown.length === 0) list.append(el("div", { class: "empty" }, "No papers match these filters."));
  const total = state.papers.length;
  const todo = state.papers.filter(p => p.status === "to review" || p.status === "in progress").length;
  const conf = state.papers.filter(p => p.confirmed).length;
  document.getElementById("counts").textContent = `${total} papers · ${todo} to review · ${conf} with confirmed problems`;
}

// ---------------------------------------------------------------------------------------
// Paper
async function openPaper(id, keepScroll) {
  if (state.openAbort) state.openAbort.abort();
  const controller = new AbortController();
  state.openAbort = controller;
  const seq = ++state.openSeq;
  try {
    const paper = await api(`/api/papers/${id}`, { signal: controller.signal });
    if (seq !== state.openSeq) return;
    state.current = paper;
    state.focus = 0;
    renderList();
    renderPaper();
    if (!keepScroll) document.getElementById("detail").scrollTop = 0;
    document.querySelector(`#list .item[data-id="${id}"]`)?.scrollIntoView({ block: "nearest" });
    history.replaceState(null, "", "#paper=" + id);
    prefetchNextPaper(id);
  } catch (e) {
    if (e.name !== "AbortError") toast("Could not open paper: " + e.message);
  }
}

async function prefetchNextPaper(currentId) {
  const shown = visiblePapers();
  const idx = shown.findIndex(p => p.id === currentId);
  if (idx < 0 || idx + 1 >= shown.length) return;
  const nextId = shown[idx + 1].id;
  if (state.prefetched.has(nextId)) return;
  state.prefetched.add(nextId);
  if (state.prefetched.size > 40) state.prefetched.clear();
  try {
    const nextPaper = await api(`/api/papers/${nextId}`);
    if (nextPaper && nextPaper.report && nextPaper.report.file && nextPaper.report.file.format === "pdf") {
      const dup = (nextPaper.report.findings || []).find(f => f.details && f.details.pairs && f.details.pairs.length);
      if (dup) {
        const p0 = dup.details.pairs[0];
        if (p0.first && p0.first.page && p0.first.bbox) loadImage(clipUrl(nextId, p0.first));
        if (p0.second && p0.second.page && p0.second.bbox && !p0.second.paper) loadImage(clipUrl(nextId, p0.second));
      }
    }
  } catch (_) {}
}

function renderSecondOpinion(op) {
  if (!op) return null;
  const box = el("section", { class: "opinion" });
  const head = el("h3", {},
    "Second opinion",
    op.priority ? el("span", { class: "badge " + op.priority }, "regraded: " + op.priority) : null,
    el("span", { class: "why" }, [op.model, op.sent ? "sent: " + op.sent : null].filter(Boolean).join(" · ")));
  box.append(head);
  if (op.status === "refused") {
    box.append(el("div", { class: "why" }, "The model declined to review this paper" + (op.category ? ` (${op.category}).` : ".")));
    return box;
  }
  if (op.status !== "ok") {
    box.append(el("div", { class: "why" }, "Not available: " + (op.error || "unknown error")));
    return box;
  }
  if (op.summary) box.append(el("div", { class: "summary" }, op.summary));
  if (op.verdicts && op.verdicts.length) {
    box.append(el("ul", {}, op.verdicts.map(v => el("li", {},
      el("span", { class: "tag " + (v.verdict === "confirm" ? "strong" : v.verdict === "dismiss" ? "info" : "weak") },
        v.verdict + (v.applied === false ? " (not applied)" : "")),
      " ", el("b", {}, v.title), v.reason ? " — " + v.reason : ""))));
  }
  if (op.other_concerns && op.other_concerns.length) {
    box.append(el("div", { class: "why", style: "margin-top:8px" }, "Other concerns noted:"),
      el("ul", {}, op.other_concerns.map(c => el("li", {},
        el("b", {}, c.title), c.location ? ` (${c.location})` : "", c.evidence ? ": " + c.evidence : ""))));
  }
  return box;
}

function renderPaper() {
  const paper = state.current, r = paper.report, detail = document.getElementById("detail");
  const link = /^https:\/\//.test(paper.link || "") ? paper.link : null;
  const ids = identifiersOf(paper);
  const head = el("div", { class: "paper-head" },
    el("h2", {}, link ? el("a", { href: link, target: "_blank", rel: "noopener noreferrer", title: "Open online: " + link }, r.paper.title || fileName(r.file.path))
      : r.paper.title || fileName(r.file.path)),
    el("div", { class: "meta" },
      el("span", { class: "badge " + r.priority }, r.priority + " priority"),
      ids.map(x => el("span", {}, x)),
      el("span", { title: r.file.path }, fileName(r.file.path)),
      el("span", {}, r.file.format.toUpperCase() + (r.file.pages ? ` · ${r.file.pages} pages` : "")),
      (paper.citation_count !== null && paper.citation_count !== undefined) ? el("span", { class: "tag weak", title: "Paper citation count" }, `Citations: ${paper.citation_count}`) : null,
      (paper.journal_impact_2yr !== null && paper.journal_impact_2yr !== undefined) ? el("span", { class: "tag info", title: "OpenAlex 2-year mean citedness (open journal impact metric)" }, `2-yr Impact: ${Number(paper.journal_impact_2yr).toFixed(2)}`) : null,
      r.work && r.work.licence ? el("span", {}, "Licence " + r.work.licence) : null,
      r.paper.about_language_models ? el("span", { class: "tag info" }, "paper about language models") : null),
    el("div", { class: "actions" },
      r.file.format === "pdf" ? el("a", { class: "btn", href: `/api/papers/${paper.id}/paper.pdf`, target: "_blank", rel: "noopener" }, "Open PDF") : null,
      link ? el("a", { class: "btn", href: link, target: "_blank", rel: "noopener noreferrer" },
        /arxiv\.org/.test(link) ? "Open on arXiv" : /ncbi\.nlm\.nih\.gov/.test(link) ? "Open in PubMed Central" : /doi\.org/.test(link) ? "Open at the publisher" : r.file.format === "webpage" ? "Open the web page" : "Open online") : null,
      link && r.file.format !== "webpage" ? el("a", { class: "btn", href: "https://pubpeer.com/search?q=" + encodeURIComponent(r.paper.doi || r.paper.title || ""), target: "_blank", rel: "noopener noreferrer", title: "Search PubPeer for comments on this paper" }, "PubPeer") : null,
      el("a", { class: "btn", href: `/api/papers/${paper.id}/summary.txt` }, "Summary (.txt)"),
      el("a", { class: "btn", href: `/api/papers/${paper.id}/export.md` }, "Evidence (.md)"),
      el("a", { class: "btn", href: `/api/papers/${paper.id}/export.zip` }, "Bundle (.zip)")));
  const parts = [el("div", { class: "paper" }, head, renderOverview(), renderSecondOpinion(r.second_opinion), ...r.findings.map((f, i) => renderFinding(f, i)))];
  detail.replaceChildren(...parts);
  highlightFocus(false);
}

function renderOverview() {
  const r = state.current.report, findings = r.findings;
  const done = findings.filter(f => f.verdict).length;
  const conf = findings.filter(f => f.verdict && f.verdict.verdict === "confirmed").length;
  const box = el("section", { class: "overview" });
  const top = el("div", { class: "top" },
    el("span", { class: "what" }, findings.length ? `${findings.length} finding${findings.length > 1 ? "s" : ""} to check` : "Nothing found"),
    findings.length ? el("span", { class: "progress" },
      `${done} of ${findings.length} reviewed` + (conf ? ` · ${conf} confirmed` : ""),
      el("span", { class: "bar" }, el("i", { class: "c", style: `width:${100 * conf / findings.length}%` }),
        el("i", { class: "b", style: `width:${100 * (done - conf) / findings.length}%` }))) : null);
  box.append(top);
  const clusters = (r.clusters || []).filter(c => c && c.name);
  if (clusters.length) {
    box.append(el("div", { class: "clusters", title: "Coherence clusters group related signals" },
      clusters.map(c => el("span", { class: "cluster-badge" + (c.corroborated ? " corr" : "") },
        (c.corroborated ? "Corroborated: " : "") + c.label +
        (c.detectors && c.detectors.length ? ` (${c.detectors.join(", ")})` : "")))));
  }
  if (findings.length) {
    box.append(el("ol", { class: "checklist" }, findings.map((f, i) => el("li", { onclick: () => { state.focus = i; highlightFocus(true); } },
      el("span", { class: "dot " + f.strength, title: f.strength }),
      el("span", { class: "t" }, f.title, el("span", { class: "where" }, where(f.location))),
      el("span", { class: "vstate " + (f.verdict ? f.verdict.verdict : "") }, f.verdict ? VERDICT_SHORT[f.verdict.verdict] : "not reviewed")))));
  }
  const info = [];
  if (r.ai_disclosure) info.push(el("li", {}, r.ai_disclosure.title + (r.ai_disclosure.evidence ? ": " + r.ai_disclosure.evidence.slice(0, 240) : "")));
  const refs = r.references || {};
  if (refs.total) info.push(el("li", {}, refs.checked
    ? `References: ${refs.total} checked, ${refs.found} found, ${refs.not_found} not found, ${refs.mismatch} misattributed, ${refs.unverifiable} unverifiable`
    : `References: ${refs.total} extracted, not looked up`));
  for (const w of r.warnings || []) info.push(el("li", {}, "Warning: " + w));
  const tools = Object.entries(r.tools || {});
  if (tools.length) {
    const ran = tools.filter(([, s]) => s.status === "ok").map(([n]) => n);
    const other = tools.filter(([, s]) => s.status !== "ok").map(([n, s]) => `${n} (${s.status}${s.reason ? ": " + s.reason : ""})`);
    info.push(el("li", {}, `Checked with: ${ran.join(", ") || "none"}` + (other.length ? `. Not run: ${other.join("; ")}` : "")));
  }
  if (info.length) box.append(el("div", { class: "about" }, "About this paper", el("ul", {}, info)));
  return box;
}

function renderFinding(f, i) {
  const card = el("article", { class: "finding" + (f.verdict ? " v-" + f.verdict.verdict : ""), id: "f" + i, "data-i": i,
    onclick: () => { if (state.focus !== i) { state.focus = i; highlightFocus(false); } } });
  const kind = KIND_OF[f.category];
  card.append(el("div", { class: "fh" },
    el("span", { class: "badge " + f.strength }, f.strength),
    el("span", { class: "title" }, f.title),
    el("span", { class: "where" }, where(f.location)),
    kind ? el("span", { class: "tag info" }, kind.label) : null));
  const body = el("div", { class: "body" });
  if (CHECK[f.category]) body.append(el("div", { class: "check" }, el("b", {}, "What to check: "), CHECK[f.category]));
  const d = f.details || {};
  if (d.pairs && d.pairs.length) body.append(renderPairs(f));
  else if (f.category === "background_edit") body.append(renderBackground(f));
  else if (f.category === "blot_background_painted" || f.category === "blot_background_cloned") body.append(renderBlot(f));
  else if (f.category === "ai_text") body.append(renderAiText(f));
  else if (f.category === "text_reuse_across_papers" && d.matches && d.matches.length) body.append(renderSharedText(f));
  else if (f.category === "values_reused_across_papers" && d.matches && d.matches.length) body.append(renderSharedValues(f));
  else if (f.category === "misidentified_cell_line") body.append(renderCellLine(f));
  else if (f.category === "reagent_sequence_error") body.append(renderReagents(f));
  else if (f.category === "provenance_cluster") body.append(renderProvenanceCluster(f));
  else if (f.category === "pubpeer_comment_on_paper" || f.category === "pubpeer_comment_on_reference") body.append(renderPubPeer(f));
  else if (f.category === "publication_notice") body.append(renderNotices(f));
  else if (f.category === "approval_number_reuse" || f.category === "trial_registration_mismatch") body.append(renderApproval(f));
  else if (f.category === "statistical_inconsistency" || f.category === "numerical_inconsistency") body.append(renderStatistics(f));
  else if (f.category === "prng_generated_data") body.append(renderPrng(f));
  else if (d.passages && d.passages.length) body.append(renderPassages(f));
  else if (d.occurrences && d.occurrences.length) body.append(renderOccurrences(f));
  else if (d.references && d.references.length) body.append(renderReferences(f));
  else body.append(renderGeneric(f));
  if (f.explanation) body.append(el("details", { class: "more" }, el("summary", {}, "About this check"), el("div", { class: "why" }, f.explanation)));
  card.append(body, renderVerdictBar(f, i));
  return card;
}

// --- verdicts ---------------------------------------------------------------------------
function renderVerdictBar(f, i) {
  const bar = el("div", { class: "vbar" });
  const saved = el("span", { class: "saved" });
  const noteBox = el("div", { class: "note-wrap", hidden: !(f.verdict && f.verdict.note) });
  const note = el("textarea", { class: "note", placeholder: "What you checked and why it is or is not a problem (kept with the verdict, included in the export)" });
  note.value = (f.verdict && f.verdict.note) || "";
  let noteTimer = null;
  note.addEventListener("input", () => {
    clearTimeout(noteTimer);
    if (f.verdict) {
      noteTimer = setTimeout(() => setVerdict(f, f.verdict.verdict, note.value, true), 700);
    }
  });
  note.addEventListener("change", () => {
    clearTimeout(noteTimer);
    if (f.verdict) setVerdict(f, f.verdict.verdict, note.value, true);
  });
  noteBox.append(note);
  const quick = QUICK_NOTES[f.category];
  if (quick && quick.length) {
    bar.append(el("div", { class: "quick-notes" },
      el("span", { class: "lead" }, "Quick:"),
      ...quick.map(([qv, qlabel, qtext]) => el("button", {
        class: `qchip ${qv}`,
        title: qtext,
        onclick: e => { e.stopPropagation(); state.focus = i; note.value = qtext; setVerdict(f, qv, qtext); },
      }, qlabel))));
  }
  bar.append(el("span", { class: "lead" }, "Verdict"),
    ...VERDICTS.map(([v, label, key]) => el("button", { class: `vbtn ${v}` + (f.verdict && f.verdict.verdict === v ? " on" : ""),
      onclick: e => { e.stopPropagation(); state.focus = i; setVerdict(f, f.verdict && f.verdict.verdict === v ? null : v, note.value); } },
      label, el("kbd", {}, key))),
    el("button", { class: "linkish", onclick: () => { noteBox.hidden = !noteBox.hidden; if (!noteBox.hidden) note.focus(); } },
      f.verdict && f.verdict.note ? "Edit note" : "Add note"),
    el("span", { class: "spacer" }), saved, noteBox);
  return bar;
}

async function setVerdict(f, verdict, note, quietNoteSave = false) {
  if (!state.current) return;
  const paperId = state.current.id;
  try {
    const res = await api(`/api/papers/${paperId}/verdicts`, {
      ...POST,
      body: JSON.stringify({ key: f.key, verdict, note: verdict ? note || "" : "" }),
    });
    f.verdict = verdict ? { verdict, note: note || "" } : null;
    if (res && res.paper) {
      const idx = state.papers.findIndex(p => p.id === res.paper.id);
      if (idx >= 0) state.papers[idx] = res.paper;
      else state.papers.push(res.paper);
    } else {
      state.papers = await api("/api/papers");
    }
    if (state.current && state.current.id === paperId) {
      const i = state.current.report.findings.indexOf(f);
      if (i >= 0) {
        if (!quietNoteSave) {
          const scroller = document.getElementById("detail"), top = scroller.scrollTop;
          document.getElementById("f" + i)?.replaceWith(renderFinding(f, i));
          document.querySelector(".overview")?.replaceWith(renderOverview());
          scroller.scrollTop = top;
          highlightFocus(false);
        } else {
          document.querySelector(".overview")?.replaceWith(renderOverview());
        }
        const s = document.querySelector(`#f${i} .saved`);
        if (s) s.textContent = verdict ? "Saved" : "Cleared";
        if (!quietNoteSave && verdict && state.filters.autoAdvance) {
          const allF = state.current.report.findings || [];
          const nextIdx = allF.findIndex((item, k) => k > i && !item.verdict);
          if (nextIdx >= 0) {
            state.focus = nextIdx;
            highlightFocus(true);
          } else {
            const firstOpen = allF.findIndex(item => !item.verdict);
            if (firstOpen >= 0) {
              state.focus = firstOpen;
              highlightFocus(true);
            } else {
              const shown = visiblePapers();
              const curPos = shown.findIndex(p => p.id === paperId);
              const nextPaper = shown[curPos + 1] || shown.find(p => p.id !== paperId && p.status !== "reviewed");
              if (nextPaper) openPaper(nextPaper.id);
            }
          }
        }
      }
    }
    renderFilters();
    renderList();
  } catch (e) {
    toast("Could not save verdict: " + e.message);
  }
}

// --- image pairs ------------------------------------------------------------------------
function renderPairs(f) {
  const pairs = f.details.pairs;
  const wrap = el("div", { class: "pairs" });
  const sel = Math.min(state.pairIndex[f.key] || 0, pairs.length - 1);
  const total = f.details.total_pairs || pairs.length;
  if (pairs.length > 1) {
    wrap.append(el("div", { class: "pairs-nav" },
      el("span", { class: "lbl" }, `${total} pair${total > 1 ? "s" : ""}${total > pairs.length ? ` (first ${pairs.length} shown)` : ""}:`),
      pairs.map((p, k) => el("button", { class: "pn" + (k === sel ? " on" : ""), title: p.text,
        style: `border-color:${pairColour(k + 1)};` + (k === sel ? `background:${pairColour(k + 1)}` : `color:${pairColour(k + 1)}`),
        onclick: e => { e.stopPropagation(); selectPair(f, k); } }, String(k + 1))),
      !isPdf() ? null : el("button", { class: "btn small", onclick: e => { e.stopPropagation(); showAllOnFigure(f); }, title: "Every pair outlined on its figure" }, "All pairs on the figure")));
  }
  const cur = pairs[sel];
  if (cur && f.category !== "blot_background_reuse") {
    const isAllowed = cur.reuse_assessment === "allowed_reuse" || (!cur.reuse_assessment && Boolean(cur.caption_note));
    const reason = cur.reuse_reason || cur.caption_note || (isAllowed ? "explained by legend" : "verify whether panels show the same sample (e.g. different magnification, zoom inset, shared control) or different conditions");
    wrap.append(el("div", { class: "reuse-check " + (isAllowed ? "allowed" : "review") },
      el("strong", {}, isAllowed ? "Allowed reuse check: likely allowed — " : "Allowed reuse check: review needed — "),
      reason));
  }
  wrap.append(renderCompare(f, pairs[sel], sel + 1));
  return wrap;
}

function selectPair(f, k) {
  state.pairIndex[f.key] = k;
  const i = state.current.report.findings.indexOf(f);
  const card = document.getElementById("f" + i);
  card?.querySelector(".pairs")?.replaceWith(renderPairs(f));
}

function compareState(f) { return state.compare[f.key] || (state.compare[f.key] = { mode: "side", aligned: true, boost: f.category === "blot_background_reuse" }); }

function renderCompare(f, p, number) {
  const cs = compareState(f);
  const align = ALIGN[p.transform] || [0, false, false];
  const turned = align[0] !== 0 || align[1] || align[2];
  const idA = state.current.id, idB = p.second.paper || state.current.id;
  const canA = p.first.page && p.first.bbox && (p.first.paper ? true : isPdf());
  const canB = p.second.page && p.second.bbox && (p.second.paper ? p.second.format !== "latex" : isPdf());
  const views = el("div", { class: "views" + (cs.mode === "flicker" ? " flicker" : "") });
  const viewA = el("div", { class: "view", style: `border-color:${pairColour(number)}` }, el("div", { class: "loading" }, "Loading…"));
  const viewB = el("div", { class: "view", style: `border-color:${pairColour(number)}` }, el("div", { class: "loading" }, "Loading…"));
  views.append(viewA, viewB);
  const srcA = canA ? clipUrl(idA, p.first) : p.first.source ? `/api/papers/${idA}/figure.png?name=${encodeURIComponent(p.first.source)}` : null;
  const srcB = canB ? clipUrl(idB, p.second) : p.second.source ? `/api/papers/${idB}/figure.png?name=${encodeURIComponent(p.second.source)}` : null;
  const labelA = "A · " + where(p.first);
  const labelB = "B · " + (p.second.paper ? (p.second.title ? "other paper · " : "") + where(p.second) : where(p.second));
  const blots = p.matched_by === "blot background";
  Promise.all([loadImage(srcA), loadImage(srcB)]).then(([a, b]) => {
    const bTransform = cs.aligned ? align : [0, false, false];
    const bNote = turned ? (cs.aligned ? "turned back to match A" : "as printed: " + p.transform) : null;
    const frame = (img, label, transform, note, loc) => {
      if (!img) return el("div", { class: "loading" }, "Image not available");
      const canvas = blots ? drawMembrane(img, loc, cs.boost) : drawAligned(img, transform);
      if (cs.boost && !blots) canvas.style.filter = "contrast(3.2) brightness(1.15)";
      return el("div", { class: "frame" },
        el("div", { class: "capbar" }, el("span", { class: "cap" }, label), note ? el("span", { class: "cap2" }, note) : null),
        el("div", { class: "imgwrap" }, canvas));
    };
    const fa = frame(a, labelA, [0, false, false], null, p.first), fb = frame(b, labelB, bTransform, bNote, p.second);
    const enlarge = (fr, label) => e => { e.stopPropagation(); const c = fr.querySelector && fr.querySelector("canvas"); if (c) openLightbox(canvasCopy(c), label); };
    if (cs.mode === "flicker" && a && b) {
      // both images in one frame of A's shape, shown in turn: a copy stands still, a different image jumps
      viewB.remove();
      for (const fr of [fa, fb]) {
        const ref = fa.querySelector("canvas");
        fr.querySelector(".imgwrap").style.aspectRatio = `${ref.width} / ${ref.height}`;
        fr.querySelector("canvas").classList.add("fill");
      }
      viewA.replaceChildren(fa, fb);
      let showA = true;
      const flick = () => {
        if (!document.body.contains(viewA)) { clearInterval(timer); return; }
        fa.hidden = !showA; fb.hidden = showA;
        showA = !showA;
      };
      const timer = setInterval(flick, 650);
      flick();
      viewA.onclick = enlarge(fa, labelA);
    } else {
      viewA.replaceChildren(fa);
      viewB.replaceChildren(fb);
      viewA.onclick = enlarge(fa, labelA);
      viewB.onclick = enlarge(fb, labelB);
    }
  });
  const legends = el("div", { class: "legends" });
  const figKeys = new Set();
  for (const [loc, paperId] of [[p.first, idA], [p.second, idB]]) {
    if ((paperId === state.current.id ? state.current.report.file.format : p.second.format) === "image") continue;  // a loose image has no caption
    const key = `${paperId}|${loc.figure || ""}|${loc.figure ? "" : loc.page || loc.source}`;
    if (figKeys.has(key)) continue;
    figKeys.add(key);
    legends.append(legendBox(paperId, loc, paperId !== state.current.id ? (p.second.title || "the other paper") : null));
  }
  const changes = (p.changes || []).map(c => el("span", { class: "tag moderate" }, c));
  const stage = el("div", { class: "stage" },
    el("div", { class: "tools" },
      el("button", { class: "btn small" + (cs.mode === "side" ? " on" : ""), onclick: e => { e.stopPropagation(); cs.mode = "side"; rerenderPairs(f); } }, "Side by side"),
      el("button", { class: "btn small" + (cs.mode === "flicker" ? " on" : ""), title: "Alternate A and B in one place (f)", onclick: e => { e.stopPropagation(); cs.mode = cs.mode === "flicker" ? "side" : "flicker"; rerenderPairs(f); } }, "Flicker"),
      el("span", { class: "sep" }),
      turned ? el("button", { class: "btn small" + (cs.aligned ? " on" : ""), title: "Show B turned to match A, or as printed (t)", onclick: e => { e.stopPropagation(); cs.aligned = !cs.aligned; rerenderPairs(f); } }, cs.aligned ? "B turned to match" : "B as printed") : null,
      el("button", { class: "btn small" + (cs.boost ? " on" : ""), title: "Raise the contrast (b)", onclick: e => { e.stopPropagation(); cs.boost = !cs.boost; rerenderPairs(f); } }, blots ? "Narrow levels" : "Boost contrast"),
      el("span", { class: "sep" }),
      isPdf() && !p.first.paper ? el("button", { class: "btn small", onclick: e => { e.stopPropagation(); showPairOnFigure(f, p, number); } }, "On the figure") : null,
      p.second.paper ? el("button", { class: "btn small", onclick: e => { e.stopPropagation(); openPaper(p.second.paper); } }, "Open the other paper") : null),
    views,
    el("div", { class: "pairinfo" },
      el("span", {}, blots ? `Background agreement ${p.similarity}, bands in common ${Math.round(100 * p.bands_in_common)}%` : `Similarity ${p.similarity}`),
      el("span", {}, blots ? "membranes only, cut out of both images" : p.matched_by === "blot strips" ? "matched as blot strips (fine detail)" : p.matched_by === "keypoints" ? "matched by keypoints (shared part)" : p.matched_by ? "matched as whole panels" : ""),
      changes.length ? el("span", { class: "changes" }, changes) : null),
    el("div", { class: "figure-view", hidden: true }));
  return el("div", { class: "compare" }, stage, legends);
}

function rerenderPairs(f) {
  const i = state.current.report.findings.indexOf(f);
  const old = document.querySelector(`#f${i} .pairs`);
  if (!old) return;
  const fresh = renderPairs(f);
  fresh.style.minHeight = old.offsetHeight + "px";  // no jump while the images load again
  old.replaceWith(fresh);
  setTimeout(() => { fresh.style.minHeight = ""; }, 1500);
}

function loadImage(src) {
  return new Promise(resolve => {
    if (!src) return resolve(null);
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = src;
  });
}

// The image drawn on a canvas, turned/mirrored as given (rotation applied after the mirror).
function drawAligned(img, [deg, flipX, flipY]) {
  const quarter = Math.abs(deg) % 180 === 90;
  const w = quarter ? img.naturalHeight : img.naturalWidth, h = quarter ? img.naturalWidth : img.naturalHeight;
  const canvas = document.createElement("canvas");
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, w, h);
  ctx.translate(w / 2, h / 2);
  ctx.rotate(deg * Math.PI / 180);
  ctx.scale(flipX ? -1 : 1, flipY ? -1 : 1);
  ctx.drawImage(img, -img.naturalWidth / 2, -img.naturalHeight / 2);
  return canvas;
}
// Grey levels narrowed to a few around the membrane's own tone: its grain becomes visible.
function narrowLevels(canvas, level) {
  const ctx = canvas.getContext("2d");
  const px = ctx.getImageData(0, 0, canvas.width, canvas.height), d = px.data;
  const low = level - 14, gain = 255 / 28;
  for (let i = 0; i < d.length; i += 4) {
    const v = (0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2] - low) * gain;
    d[i] = d[i + 1] = d[i + 2] = v < 0 ? 0 : v > 255 ? 255 : v;
  }
  ctx.putImageData(px, 0, 0);
}
// One membrane cut out of its image; its box is x0, y0, x1, y1 in a copy of the given width and height.
function drawMembrane(img, loc, narrow) {
  const [x0, y0, x1, y1, w, h] = loc.box || [0, 0, 1, 1, 1, 1];
  const sx = img.naturalWidth / w, sy = img.naturalHeight / h;
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round((x1 - x0) * sx)); canvas.height = Math.max(1, Math.round((y1 - y0) * sy));
  canvas.getContext("2d").drawImage(img, x0 * sx, y0 * sy, (x1 - x0) * sx, (y1 - y0) * sy, 0, 0, canvas.width, canvas.height);
  if (narrow && loc.level) narrowLevels(canvas, loc.level);
  return canvas;
}
function canvasCopy(canvas) {
  const c = document.createElement("canvas");
  c.width = canvas.width; c.height = canvas.height;
  c.getContext("2d").drawImage(canvas, 0, 0);
  return c;
}

function showPairOnFigure(f, p, number) {
  const marks = [p.first, p.second].filter(l => !l.paper && l.page && l.bbox);
  if (!marks.length) return;
  const byPage = new Map();
  for (const l of marks) { if (!byPage.has(l.page)) byPage.set(l.page, []); byPage.get(l.page).push([number, ...l.bbox.map(v => v.toFixed(1))].join(",")); }
  openFigures(byPage, `Pair ${number}: ${where(p.first)} and ${where(p.second)}`);
}
function showAllOnFigure(f) {
  const byPage = new Map();
  f.details.pairs.slice(0, 20).forEach((p, k) => {
    for (const l of [p.first, p.second]) {
      if (l.paper || !l.page || !l.bbox) continue;
      if (!byPage.has(l.page)) byPage.set(l.page, []);
      byPage.get(l.page).push([k + 1, ...l.bbox.map(v => v.toFixed(1))].join(","));
    }
  });
  openFigures(byPage, "All pairs, numbered as in the list");
}
function openFigures(byPage, caption) {
  const imgs = [...byPage.entries()].sort((a, b) => a[0] - b[0]).map(([page, marks]) =>
    el("img", { src: `/api/papers/${state.current.id}/marked/${page}.png?m=${encodeURIComponent(marks.join(";"))}`, alt: `Figure on page ${page}` }));
  const box = el("div", { style: "display:flex;flex-direction:column;gap:14px;align-items:center" }, imgs);
  openLightbox(box, caption);
}

// --- legends ----------------------------------------------------------------------------
function legendBox(paperId, loc, otherPaper) {
  const box = el("div", { class: "legend" },
    el("div", { class: "lh" }, el("b", {}, (loc.figure || "Figure") + " legend" + (otherPaper ? " (other paper)" : "")), el("span", { class: "src" }, "")),
    el("div", { class: "txt" }, "Loading the legend…"));
  fetchLegend(paperId, loc).then(lg => {
    if (!lg) {
      box.classList.add("missing");
      box.querySelector(".txt").textContent = loc.page ? `No legend found near page ${loc.page}. Open the PDF to read it.` : "No legend found.";
      return;
    }
    box.querySelector("b").textContent = lg.label + " legend" + (otherPaper ? " (other paper)" : "");
    box.querySelector(".src").textContent = "from the " + lg.source;
    box.querySelector(".txt").replaceChildren(...lg.runs.map(([t, b]) => t === "\n" ? el("br") : b ? el("strong", {}, t) : t));
  });
  return box;
}
function fetchLegend(paperId, loc) {
  const key = `${paperId}|${loc.figure || ""}|${loc.page || loc.source || ""}|${loc.figure ? "" : (loc.bbox || []).join(",")}`;
  if (!state.legends.has(key)) {
    if (state.legends.size >= MAX_LEGENDS_CACHE) {
      const oldest = state.legends.keys().next().value;
      state.legends.delete(oldest);
    }
    const q = new URLSearchParams();
    if (loc.page) q.set("page", loc.page);
    if (loc.bbox) q.set("bbox", loc.bbox.map(v => v.toFixed(1)).join(","));
    if (loc.figure) q.set("label", loc.figure);
    if (loc.source) q.set("source", loc.source);
    state.legends.set(key, api(`/api/papers/${paperId}/legend?${q}`).catch(() => null));
  }
  return state.legends.get(key);
}

// --- other evidence ---------------------------------------------------------------------
function pageEvidence(loc, opts = {}) {
  const box = el("div", { class: "pagebox" });
  if (!loc) return box;
  const id = state.current.id;
  if (isPdf() && loc.page) {
    const clip = loc.bbox ? clipUrl(id, loc, opts.margin || 6) : null;
    const img = el("img", { src: clip || pageUrl(id, loc), alt: where(loc), class: opts.boost ? "boost" : null,
      onclick: e => { e.stopPropagation(); const big = el("img", { src: pageUrl(id, loc), alt: "page " + loc.page }); openLightbox(big, "Page " + loc.page + (loc.bbox ? ", evidence outlined" : "")); } });
    box.append(img, el("div", { class: "hint" },
      loc.bbox ? "Click to see the whole page with the evidence outlined. " : "Click to enlarge. ",
      el("a", { href: `/api/papers/${id}/paper.pdf#page=${loc.page}`, target: "_blank", rel: "noopener" }, `Open the PDF at page ${loc.page}`)));
  } else if (loc.source && /:\d+$/.test(loc.source)) {
    box.className = "source-view";
    box.append(el("div", { class: "loading" }, "Loading the source…"));
    api(`/api/papers/${id}/source?loc=${encodeURIComponent(loc.source)}`).then(src => {
      box.replaceChildren(el("pre", {}, src.lines.map((line, k) =>
        el("span", { class: src.first + k === src.line ? "hit" : "" }, el("i", {}, String(src.first + k)), line))));
    }).catch(e => box.replaceChildren(el("div", { class: "hint" }, "Source not available: " + e.message)));
  } else if (loc.source && loc.section === "figure") {
    box.append(el("img", { src: `/api/papers/${id}/figure.png?name=${encodeURIComponent(loc.source)}`, alt: loc.source,
      onclick: e => { e.stopPropagation(); openLightbox(el("img", { src: e.target.src }), loc.source); } }));
  } else return null;
  return box;
}

function renderBackground(f) {
  const wrap = el("div", {});
  if (f.evidence) wrap.append(el("div", { class: "quote" }, f.evidence));
  const ev = pageEvidence(f.location, { boost: true, margin: 3 });
  const toggleBoost = el("button", { class: "btn small on", title: "Raise the contrast (b)", onclick: e => {
    e.stopPropagation(); ev?.querySelectorAll("img").forEach(n => n.classList.toggle("boost"));
    e.currentTarget.classList.toggle("on"); } }, "Boost contrast");
  const grid = el("div", { class: "compare" }, el("div", {}, el("div", { class: "stage" }, el("div", { class: "tools" }, toggleBoost), ev)),
    f.location && (f.location.page || f.location.figure) ? legendBox(state.current.id, f.location, null) : el("div"));
  wrap.append(grid);
  return wrap;
}

// The pixels of a membrane without any noise around them (5 x 5 pixels within one grey level), for tinting.
function flatPixels(canvas, d) {
  const w = canvas.width, h = canvas.height, px = canvas.getContext("2d").getImageData(0, 0, w, h).data;
  const gray = new Uint8Array(w * h), out = [];
  for (let i = 0; i < gray.length; i++) gray[i] = Math.round(0.299 * px[4 * i] + 0.587 * px[4 * i + 1] + 0.114 * px[4 * i + 2]);
  const sx = w / d.size[0], sy = h / d.size[1], [x0, y0, x1, y1] = d.membrane;
  for (let y = Math.max(2, Math.round(y0 * sy)); y < Math.min(h - 2, Math.round(y1 * sy)); y++)
    for (let x = Math.max(2, Math.round(x0 * sx)); x < Math.min(w - 2, Math.round(x1 * sx)); x++) {
      if (Math.abs(gray[y * w + x] - d.level) > 14) continue;
      let lo = 255, hi = 0;
      for (let j = -2; j <= 2 && hi - lo <= 1; j++) for (let i = -2; i <= 2; i++) {
        const v = gray[(y + j) * w + x + i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      if (hi - lo <= 1) out.push(y * w + x);
    }
  return out;
}
// Painted or cloned areas: the image with its levels narrowed and the areas marked.
function renderBlot(f) {
  const wrap = el("div", {}), d = f.details || {}, view = { narrow: true, marks: true };
  if (f.evidence) wrap.append(el("div", { class: "quote" }, f.evidence));
  const holder = el("div", { class: "pagebox" }, el("div", { class: "loading" }, "Loading…"));
  const src = `/api/papers/${state.current.id}/figure.png?name=${encodeURIComponent((f.location || {}).source || "")}`;
  const draw = img => {
    if (!img) return holder.replaceChildren(el("div", { class: "hint" }, "Image not available"));
    const canvas = drawAligned(img, [0, false, false]);
    const painted = f.category === "blot_background_painted";
    const flat = painted && view.marks ? flatPixels(canvas, d) : [];
    if (view.narrow) narrowLevels(canvas, d.level);
    if (flat.length) {
      const ctx = canvas.getContext("2d"), px = ctx.getImageData(0, 0, canvas.width, canvas.height);
      for (const i of flat) { px.data[4 * i] = Math.min(255, px.data[4 * i] + 70); px.data[4 * i + 1] *= 0.75; px.data[4 * i + 2] *= 0.75; }
      ctx.putImageData(px, 0, 0);
    } else if (view.marks && !painted) {
      const ctx = canvas.getContext("2d"), sx = canvas.width / d.size[0], sy = canvas.height / d.size[1];
      ctx.setTransform(1, 0, 0, 1, 0, 0);  // drawAligned moves the origin
      ctx.strokeStyle = "#d21f3c"; ctx.lineWidth = Math.max(1, canvas.width / 300);
      for (const [x0, y0, x1, y1] of d.boxes || []) ctx.strokeRect(x0 * sx, y0 * sy, (x1 - x0) * sx, (y1 - y0) * sy);
    }
    canvas.style.maxWidth = "100%";
    canvas.onclick = e => { e.stopPropagation(); openLightbox(canvasCopy(canvas), where(f.location)); };
    holder.replaceChildren(canvas);
  };
  const loaded = loadImage(src);
  const button = (key, label) => el("button", { class: "btn small on", onclick: e => {
    e.stopPropagation(); view[key] = !view[key]; e.currentTarget.classList.toggle("on", view[key]); loaded.then(draw); } }, label);
  loaded.then(draw);
  wrap.append(el("div", { class: "compare" },
    el("div", { class: "stage" }, el("div", { class: "tools" }, button("narrow", "Narrow levels"), button("marks", f.category === "blot_background_painted" ? "Tint areas without grain" : "Outline the areas")), holder),
    el("div", { class: "legends" }, state.current.report.file.format === "webpage" ? legendBox(state.current.id, f.location, null) : null)));
  return wrap;
}

function renderPassages(f) {
  const d = f.details, wrap = el("div", {});
  d.passages.forEach((p, k) => {
    wrap.append(el("div", { class: "quote" }, el("mark", {}, p.text)),
      el("div", { class: "why" }, [where(p), p.hidden_by && p.hidden_by.length ? "hidden by: " + p.hidden_by.join(", ") : null, p.instruction ? "addresses AI systems or reviewers" : null].filter(Boolean).join(" · ")));
    if (k === 0) { const ev = pageEvidence(p.page ? p : f.location); if (ev) wrap.append(ev); }
  });
  if ((d.total || 0) > d.passages.length) wrap.append(el("div", { class: "hint" }, `${d.total - d.passages.length} more passages not shown.`));
  return wrap;
}

// Every occurrence of the given words marked in a text (whole words, any case)
function markWords(text, words) {
  const clean = (words || []).filter(w => typeof w === "string" && w.length > 0);
  if (!clean.length) return [text];
  const re = new RegExp("\\b(" + clean.map(w => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")\\b", "gi");
  const out = [];
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (!m[0].length) { re.lastIndex++; continue; }
    out.push(text.slice(last, m.index), el("mark", {}, m[0]));
    last = m.index + m[0].length;
  }
  out.push(text.slice(last));
  return out;
}
function renderAiText(f) {
  const d = f.details || {}, wrap = el("div", {});
  wrap.append(el("div", { class: "why" },
    `${d.total || 0} of ${d.passages_scored || 0} passages score at or above ${d.threshold}` +
    (d.abstract_score !== null && d.abstract_score !== undefined ? ` · abstract ${d.abstract_score}` : "") +
    " (papers from before chatbots stay below; the score adds up how much more often LLM-edited text uses each marked word)."));
  if (d.abstract_words && d.abstract_words.length && d.abstract_score >= d.threshold)
    wrap.append(el("div", { class: "occ" }, el("div", { class: "exp" }, "Abstract: " + d.abstract_words.join(", "))));
  for (const p of d.passages || []) {
    wrap.append(el("div", { class: "occ" },
      el("div", { class: "quote" }, ...markWords(p.text + (p.text.length >= 2500 ? "…" : ""), p.words)),
      el("div", { class: "exp" }, `score ${p.score} · ${where(p)}`)));
  }
  const ev = pageEvidence(f.location);
  if (ev && isPdf()) wrap.append(ev);
  return wrap;
}

function highlightIn(text, phrase) {
  if (!phrase) return [text];
  const i = text.toLowerCase().indexOf(phrase.toLowerCase());
  return i < 0 ? [text] : [text.slice(0, i), el("mark", {}, text.slice(i, i + phrase.length)), text.slice(i + phrase.length)];
}
function renderOccurrences(f) {
  const d = f.details;
  return el("div", {}, d.occurrences.slice(0, 40).map(o => el("div", { class: "occ" },
    el("div", { class: "quote" }, highlightIn(o.context || o.phrase, o.phrase)),
    el("div", { class: "exp" }, o.expected ? `“${o.phrase}” where the usual term is “${o.expected}” · ` : "", o.page ? "page " + o.page : o.source || ""))),
    d.occurrences.length > 40 ? el("div", { class: "hint" }, `${d.occurrences.length - 40} more not shown.`) : null);
}
const REF_STATUS = { not_found: "not found", mismatch: "identifier leads elsewhere", found: "found", unverifiable: "unverifiable" };
function renderReferences(f) {
  const d = f.details, SHOW = 8;
  const row = ref => el("tr", {},
    el("td", {}, `[${ref.index}]`),
    el("td", {}, ref.text,
      el("div", { class: "why" },
        ref.status ? el("span", { class: "tag " + (ref.status === "found" ? "info" : "moderate") }, REF_STATUS[ref.status] || ref.status.replace(/_/g, " ")) : null, " ",
        ref.record && ref.status !== "found" ? `The identifier leads to: “${ref.record.title}”. ` : "",
        ref.note || ref.identifier_problem || "", " ",
        el("a", { href: "https://scholar.google.com/scholar?q=" + encodeURIComponent((ref.title || ref.text || "").slice(0, 250)), target: "_blank", rel: "noopener noreferrer" }, "Search for it"))));
  const table = el("table", { class: "refs" }, d.references.slice(0, SHOW).map(row));
  const wrap = el("div", {}, table);
  if (d.references.length > SHOW) {
    const more = el("button", { class: "btn small", onclick: e => { e.stopPropagation(); table.append(...d.references.slice(SHOW).map(row)); more.remove(); } },
      `Show all ${d.references.length}`);
    wrap.append(el("div", { style: "margin-top:6px" }, more));
  }
  if ((d.total || 0) > d.references.length) wrap.append(el("div", { class: "hint" }, `${d.total - d.references.length} more not listed in the report.`));
  return wrap;
}
function renderGeneric(f) {
  const wrap = el("div", {});
  const d = f.details || {};
  const hit = d.match || d.phrase || d.text;
  if (f.evidence) wrap.append(el("div", { class: "quote" }, ...(typeof hit === "string" ? highlightIn(f.evidence, hit) : [f.evidence])));
  const simple = Object.entries(d).filter(([k, v]) => ["string", "number", "boolean"].includes(typeof v) && k !== "match");
  if (simple.length) wrap.append(el("dl", { class: "kv" }, simple.flatMap(([k, v]) => [el("dt", {}, k.replace(/_/g, " ")), el("dd", {}, String(v))])));
  const ev = pageEvidence(f.location);
  if (ev) wrap.append(ev);
  return wrap;
}

function renderCellLine(f) {
  const d = f.details || {};
  const facts = [
    ["Cell line", d.cell_line || "–"],
    ["Claimed origin", d.claimed_origin || "–"],
    ["Authentic identity", d.authentic_origin || "–"],
    ["Cellosaurus", /^CVCL_[A-Z0-9]+$/.test(d.cellosaurus || "")
      ? el("a", { href: "https://www.cellosaurus.org/" + d.cellosaurus, target: "_blank", rel: "noopener noreferrer" }, d.cellosaurus)
      : "–"],
    ["Occurrences", String(d.occurrences || 1)],
    ["Identity problem stated in the paper", d.acknowledged ? "Yes (downgraded to info)" : "No"],
  ];
  const box = el("div", {}, el("dl", { class: "facts-grid" }, facts.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)])));
  if (f.evidence) box.append(el("div", { class: "quote" }, f.evidence));
  const ev = pageEvidence(f.location);
  if (ev) box.append(ev);
  return box;
}

function renderStatistics(f) {
  const d = f.details || {};
  const facts = [];
  if (f.category === "statistical_inconsistency") {
    if (d.kind) facts.push(["Test", `${d.kind} = ${d.value}` + (d.df1 != null ? (d.df2 != null ? ` (df=${d.df1}, ${d.df2})` : ` (df=${d.df1})`) : "")]);
    if (d.reported_p != null) facts.push(["Reported p", `p ${d.operator || "="} ${d.reported_p}`]);
    if (d.computed_p != null) facts.push(["Computed p", `≈ ${d.computed_p}`]);
    if (d.issue) facts.push(["Issue", d.issue]);
  } else if (d.check === "ratio_percentage") {
    facts.push(["Fraction", `${d.numerator} / ${d.denominator}`]);
    facts.push(["Expected", `${d.expected_pct}%`]);
    facts.push(["Reported", `${d.reported_pct}%`]);
  } else if (d.check === "grim") {
    facts.push(["GRIM test", `Mean = ${d.mean} with N = ${d.n} (not possible on integer scale)`]);
  } else if (d.check === "duplicate_numeric_row") {
    if (d.first) facts.push(["First location", where(d.first)]);
    if (d.second) facts.push(["Second location", where(d.second)]);
    if (d.values) facts.push(["Repeated values", d.values.join(", ")]);
  }
  const box = el("div", {});
  if (facts.length) box.append(el("dl", { class: "facts-grid" }, facts.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)])));
  if (f.evidence) box.append(el("div", { class: "quote" }, f.evidence));
  const ev = pageEvidence(f.location);
  if (ev) box.append(ev);
  return box;
}

function prngOverlaySvg(obs, fitted, corr) {
  const n = Math.min(obs.length, fitted.length);
  if (n < 2) return null;
  const ns = "http://www.w3.org/2000/svg";
  const svgEl = (tag, attrs) => {
    const node = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, String(v));
    return node;
  };
  const W = 440, H = 136, padL = 14, padR = 14, padT = 22, padB = 14;
  const allVals = [...obs.slice(0, n), ...fitted.slice(0, n)];
  let lo = Math.min(...allVals), hi = Math.max(...allVals);
  if (hi - lo < 1e-12) { lo -= 1; hi += 1; }
  const xOf = i => padL + (i / (n - 1)) * (W - padL - padR);
  const yOf = v => padT + (1 - (v - lo) / (hi - lo)) * (H - padT - padB);
  const pts = arr => arr.slice(0, n).map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");

  const svg = svgEl("svg", {
    viewBox: `0 0 ${W} ${H}`,
    width: W,
    height: H,
    style: "max-width:100%;height:auto;display:block;background:#fafbfc;border:1px solid #d8dee4;border-radius:6px;margin:8px 0",
    role: "img",
    "aria-label": `Observed data overlaid with affine-fitted PRNG sequence (r = ${corr ?? "?"})`,
  });
  // Horizontal guide lines
  for (const frac of [0, 0.5, 1]) {
    const y = padT + frac * (H - padT - padB);
    svg.append(svgEl("line", { x1: padL, y1: y.toFixed(1), x2: W - padR, y2: y.toFixed(1), stroke: "#e8ecf0", "stroke-width": 1 }));
  }
  svg.append(svgEl("polyline", { points: pts(obs), fill: "none", stroke: "#1f6feb", "stroke-width": 2 }));
  svg.append(svgEl("polyline", { points: pts(fitted), fill: "none", stroke: "#cf222e", "stroke-width": 1.6, "stroke-dasharray": "4,3" }));
  for (let i = 0; i < n; i++) {
    svg.append(svgEl("circle", { cx: xOf(i).toFixed(1), cy: yOf(obs[i]).toFixed(1), r: 2.3, fill: "#1f6feb" }));
    svg.append(svgEl("circle", { cx: xOf(i).toFixed(1), cy: yOf(fitted[i]).toFixed(1), r: 3.1, fill: "none", stroke: "#cf222e", "stroke-width": 1 }));
  }
  const legend = svgEl("text", { x: padL, y: 13, fill: "#57606a", "font-size": 10.5, "font-family": "system-ui, sans-serif" });
  legend.textContent = `Blue: observed (${n} pts)  ·  Red dashed: affine-fitted PRNG (r = ${corr ?? "?"})`;
  svg.append(legend);
  return svg;
}

function renderPrng(f) {
  const d = f.details || {};
  const facts = [
    ["Matched PRNG", d.generator_label || d.generator || "–"],
    ["Seed / Offset", `seed = ${d.seed ?? "?"}` + (d.offset ? `, offset = ${d.offset}` : ", offset = 0") + (d.mode && d.mode !== "direct" ? ` (${d.mode})` : "")],
    ["Alignment", `${d.points ?? "?"} points · r = ${d.correlation ?? "?"} · max std residual = ${d.max_std_residual ?? "?"}`],
    ["Source", d.series_source || d.series_kind || "–"],
    ["Simulation context", d.simulation_disclosed === "local" ? `Disclosed nearby ("${d.simulation_term || "simulation"}")` : d.simulation_disclosed === "document" ? `Mentioned elsewhere ("${d.simulation_term || "simulation"}")` : "None detected"],
  ];
  if (d.paired_corroborated) facts.push(["2D corroboration", "Companion plot axis also matches the same generator and seed"]);
  if (Array.isArray(d.sample_observed) && d.sample_observed.length) facts.push(["Observed (first 6)", d.sample_observed.join(", ")]);
  if (Array.isArray(d.sample_prng) && d.sample_prng.length) facts.push(["PRNG stream (first 6)", d.sample_prng.join(", ")]);
  const box = el("div", {}, el("dl", { class: "facts-grid" }, facts.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)])));
  const ps = d.plot_series;
  if (ps && Array.isArray(ps.observed) && Array.isArray(ps.fitted)) {
    const svg = prngOverlaySvg(ps.observed, ps.fitted, d.correlation);
    if (svg) box.append(svg);
  }
  if (f.evidence) box.append(el("div", { class: "quote" }, f.evidence));
  const ev = pageEvidence(f.location);
  if (ev && isPdf() && f.location && (f.location.page || f.location.figure)) {
    box.append(el("div", { class: "compare" }, el("div", {}, ev), legendBox(state.current.id, f.location, null)));
  } else if (ev) {
    box.append(ev);
  }
  return box;
}

function renderSharedText(f) {
  const box = el("div", { class: "shared-text-list" });
  for (const m of (f.details && f.details.matches) || []) {
    const kindLabel = m.kind === "table_row" ? "Numeric table row" : "Paragraph";
    const otherNode = m.other_id
      ? el("button", { class: "linkish", onclick: e => { e.stopPropagation(); openPaper(m.other_id); } }, m.other_title || `Paper #${m.other_id}`)
      : el("span", {}, m.other_title || m.other || "another paper");
    box.append(el("div", { class: "shared-text-item" },
      el("div", { class: "meta" },
        el("span", { class: "tag info" }, kindLabel),
        el("span", {}, `${Math.round((m.overlap || 0) * 100)}% overlap`),
        el("span", {}, "with "), otherNode,
        m.here ? el("span", {}, `· here: ${where(m.here)}`) : null,
        m.there ? el("span", {}, `· there: ${where(m.there)}`) : null),
      el("div", { class: "quote" }, m.preview || "")));
  }
  return box;
}

function renderSharedValues(f) {
  const box = el("div", { class: "shared-text-list" });
  for (const m of (f.details && f.details.matches) || []) {
    const otherNode = m.other_id
      ? el("button", { class: "linkish", onclick: e => { e.stopPropagation(); openPaper(m.other_id); } }, m.other_title || `Paper #${m.other_id}`)
      : el("span", {}, m.other_title || m.other || "another paper");
    const item = el("div", { class: "shared-text-item" },
      el("div", { class: "meta" },
        el("span", { class: "tag info" }, `${(m.values || []).length} value${(m.values || []).length === 1 ? "" : "s"}`),
        el("span", {}, "also in "), otherNode));
    for (const v of m.values || []) {
      item.append(el("div", { class: "meta" }, el("strong", {}, v.value),
        v.here ? el("span", {}, `· here: ${where(v.here)}`) : null,
        v.there ? el("span", {}, `· there: ${where(v.there)}`) : null));
      item.append(el("div", { class: "quote" }, `Here: ${(v.here && v.here.sentence) || ""}`));
      item.append(el("div", { class: "quote" }, `There: ${(v.there && v.there.sentence) || ""}`));
    }
    box.append(item);
  }
  return box;
}

function renderReagents(f) {
  const d = f.details || {};
  const box = el("div", { class: "shared-text-list" });
  const blastLink = seq => el("a", {
    class: "btn small", target: "_blank", rel: "noopener noreferrer",
    href: "https://blast.ncbi.nlm.nih.gov/Blast.cgi?PROGRAM=blastn&PAGE_TYPE=BlastSearch&QUERY=" + encodeURIComponent(seq),
  }, "NCBI BLAST");
  for (const c of d.collisions || []) {
    box.append(el("div", { class: "shared-text-item" },
      el("div", { class: "meta" },
        el("span", { class: "tag moderate" }, "Target collision"),
        el("strong", {}, (c.targets || []).join(" vs. ")),
        c.sequence ? blastLink(c.sequence) : null),
      el("div", { class: "quote" }, c.sequence || c.evidence || "")));
  }
  for (const fr of d.same_target_fr || []) {
    box.append(el("div", { class: "shared-text-item" },
      el("div", { class: "meta" },
        el("span", { class: "tag moderate" }, "Identical F/R"),
        el("strong", {}, fr.target || "target"),
        fr.sequence ? blastLink(fr.sequence) : null),
      el("div", { class: "quote" }, fr.sequence || fr.evidence || "")));
  }
  for (const iss of d.issues || []) {
    box.append(el("div", { class: "shared-text-item" },
      el("div", { class: "meta" }, el("span", { class: "tag moderate" }, "Invalid sequence"), el("span", {}, iss.issue || "")),
      el("div", { class: "quote" }, iss.sequence || "")));
  }
  const ev = pageEvidence(f.location);
  if (ev) box.append(ev);
  return box;
}

function renderProvenanceCluster(f) {
  const d = f.details || {};
  const box = el("div", {});
  box.append(el("dl", { class: "facts-grid" }, [
    el("dt", {}, "Hidden metadata author"), el("dd", {}, d.metadata_author || "–"),
    el("dt", {}, "Unrelated papers sharing it"), el("dd", {}, String(d.total_others || (d.others || []).length)),
  ]));
  const list = el("div", { class: "shared-text-list" });
  for (const o of d.others || []) {
    const link = o.id
      ? el("button", { class: "linkish", onclick: e => { e.stopPropagation(); openPaper(o.id); } }, o.title || `Paper #${o.id}`)
      : el("span", {}, o.title || o.sha256 || "another paper");
    list.append(el("div", { class: "shared-text-item" }, link));
  }
  box.append(list);
  return box;
}

function renderNotices(f) {
  const box = el("div", { class: "shared-text-list" });
  for (const n of (f.details || {}).notices || []) {
    box.append(el("div", { class: "shared-text-item" },
      el("div", { class: "meta" },
        el("code", {}, n.id || n.relation),
        n.url ? el("a", { class: "btn small", href: n.url, target: "_blank", rel: "noopener noreferrer" }, "Open the notice") : null)));
  }
  return box;
}

function renderApproval(f) {
  const d = f.details || {};
  const box = el("div", {});
  const facts = [];
  const fact = (label, value) => { if (value) facts.push(el("dt", {}, label), el("dd", {}, value)); };
  const spread = values => Object.entries(values || {}).map(([k, v]) => `${k} (${v})`).join(", ");
  fact("Number", d.number);
  if (f.category === "trial_registration_mismatch") {
    fact("Registered title", d.registry_title);
    fact("Registered conditions", (d.conditions || []).join(", "));
  } else {
    const scope = d.scope || {};
    const part = d.papers_read && d.papers_read < d.literature_papers ? `named in the titles and abstracts of ${d.papers_read} of them` : "";
    fact("Papers in this collection", String(d.local_papers || 1));
    fact("Papers in Europe PMC", d.literature_papers ? `${d.literature_papers} with an author from ${(d.place || "").replace(/^./, c => c.toUpperCase())}` : "");
    fact("Subjects below", part);
    fact("Samples", spread(scope.samples));
    fact("People", spread(scope.people));
    fact("Countries named", spread(scope.countries));
    fact("Disease areas", spread(scope.fields));
  }
  box.append(el("dl", { class: "facts-grid" }, facts), el("blockquote", { class: "why" }, f.evidence || ""));
  const url = d.url || d.search_url;
  if (url) box.append(el("a", { class: "btn small", href: url, target: "_blank", rel: "noopener noreferrer" },
    d.url ? "Open the registry record" : "List the papers in Europe PMC"));
  const list = el("div", { class: "shared-text-list" });
  for (const o of d.others || []) {
    list.append(el("div", { class: "shared-text-item" }, o.id
      ? el("button", { class: "linkish", onclick: e => { e.stopPropagation(); openPaper(o.id); } }, o.title || `Paper #${o.id}`)
      : el("span", {}, o.title || "another paper")));
  }
  for (const o of d.examples || []) {
    list.append(el("div", { class: "shared-text-item" }, o.doi
      ? el("a", { href: "https://doi.org/" + encodeURI(o.doi), target: "_blank", rel: "noopener noreferrer" }, o.title || o.doi)
      : el("span", {}, o.title || ""), o.year ? ` (${o.year})` : null));
  }
  box.append(list);
  return box;
}

function renderPubPeer(f) {
  const d = f.details || {};
  const box = el("div", { class: "shared-text-list" });
  if (f.category === "pubpeer_comment_on_paper" && d.url) {
    box.append(el("div", { class: "shared-text-item" },
      el("div", { class: "meta" },
        el("span", { class: "tag moderate" }, `${d.total_comments || 1} comment${d.total_comments === 1 ? "" : "s"}`),
        el("code", {}, d.doi || ""),
        el("a", { class: "btn small", href: d.url, target: "_blank", rel: "noopener noreferrer" }, "Open PubPeer thread"))));
    return box;
  }
  for (const ref of d.references || []) {
    box.append(el("div", { class: "shared-text-item" },
      el("div", { class: "meta" },
        el("span", { class: "tag info" }, `${ref.total_comments || 1} comment${ref.total_comments === 1 ? "" : "s"}`),
        el("code", {}, ref.doi || ""),
        ref.url ? el("a", { class: "btn small", href: ref.url, target: "_blank", rel: "noopener noreferrer" }, "Open on PubPeer") : null),
      ref.title ? el("div", { class: "why" }, ref.title) : null));
  }
  return box;
}

// ---------------------------------------------------------------------------------------
// Lightbox
function openLightbox(node, caption) {
  const lb = document.getElementById("lightbox"), body = document.getElementById("lb-body");
  body.replaceChildren(node);
  document.getElementById("lb-caption").textContent = caption || "";
  lb.classList.add("open");
  syncLightboxButtons();
}
function closeLightbox() { document.getElementById("lightbox").classList.remove("open"); }
function syncLightboxButtons() {
  const body = document.getElementById("lb-body");
  document.getElementById("lb-fit").classList.toggle("on", body.classList.contains("fit"));
  document.getElementById("lb-boost").classList.toggle("on", !!body.querySelector(".boost"));
}
document.getElementById("lb-close").addEventListener("click", closeLightbox);
document.getElementById("lightbox").addEventListener("click", e => { if (e.target.id === "lightbox" || e.target.id === "lb-body") closeLightbox(); });
document.getElementById("lb-fit").addEventListener("click", () => { document.getElementById("lb-body").classList.toggle("fit"); syncLightboxButtons(); });
document.getElementById("lb-boost").addEventListener("click", () => {
  document.querySelectorAll("#lb-body img, #lb-body canvas").forEach(n => n.classList.toggle("boost")); syncLightboxButtons(); });

function toast(text) {
  let t = document.getElementById("toast");
  if (!t) { t = el("div", { id: "toast", role: "status" }); document.body.append(t); }
  t.textContent = text;
  t.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => t.classList.remove("show"), 3500);
}

// ---------------------------------------------------------------------------------------
// Keyboard
function highlightFocus(scroll) {
  document.querySelectorAll(".finding").forEach(n => n.classList.toggle("focus", Number(n.dataset.i) === state.focus));
  const node = document.getElementById("f" + state.focus);
  if (scroll && node) node.scrollIntoView({ block: "start", behavior: "smooth" });
}
function stepPaper(delta) {
  const shown = visiblePapers();
  if (!shown.length) return;
  const at = state.current ? shown.findIndex(p => p.id === state.current.id) : -1;
  const next = shown[Math.max(0, Math.min(shown.length - 1, at + delta))];
  if (next && (!state.current || next.id !== state.current.id)) openPaper(next.id);
}
document.addEventListener("keydown", e => {
  if (e.key === "Escape") { closeLightbox(); return; }
  if (e.target.matches("input, textarea, select") || e.ctrlKey || e.metaKey || e.altKey) return;
  if (document.querySelector("dialog[open]")) return;
  const findings = state.current ? state.current.report.findings : [];
  const f = findings[state.focus];
  const k = e.key;
  if (k === "?") { document.getElementById("help").showModal(); return; }
  if (k === "/") { e.preventDefault(); document.getElementById("search").focus(); return; }
  if (k === "n") return stepPaper(1);
  if (k === "p") return stepPaper(-1);
  if (k === "j" && state.focus < findings.length - 1) { state.focus++; highlightFocus(true); return; }
  if (k === "k" && state.focus > 0) { state.focus--; highlightFocus(true); return; }
  if (!f) return;
  const pairs = (f.details && f.details.pairs) || [];
  if ((k === "]" || k === "[") && pairs.length > 1) {
    const cur = state.pairIndex[f.key] || 0;
    selectPair(f, (cur + (k === "]" ? 1 : pairs.length - 1)) % pairs.length);
  } else if (k === "f" && pairs.length) { const cs = compareState(f); cs.mode = cs.mode === "flicker" ? "side" : "flicker"; rerenderPairs(f); }
  else if (k === "t" && pairs.length) { const cs = compareState(f); cs.aligned = !cs.aligned; rerenderPairs(f); }
  else if (k === "b") {
    if (pairs.length) { const cs = compareState(f); cs.boost = !cs.boost; rerenderPairs(f); }
    else document.querySelectorAll(`#f${state.focus} .pagebox img`).forEach(n => n.classList.toggle("boost"));
  } else if (k === "v") {
    const target = document.querySelector(`#f${state.focus} .view, #f${state.focus} .pagebox img`);
    target?.click();
  } else if (["1", "2", "3", "0"].includes(k)) {
    const verdict = { 1: "confirmed", 2: "benign", 3: "false_positive", 0: null }[k];
    const note = document.querySelector(`#f${state.focus} textarea`)?.value || "";
    setVerdict(f, verdict, note).then(() => {
      if (!verdict) return;
      const next = findings.findIndex((g, j) => j > state.focus && !g.verdict);
      const any = findings.findIndex(g => !g.verdict);
      if (next >= 0 || any >= 0) { state.focus = next >= 0 ? next : any; highlightFocus(true); }
      else toast("Every finding of this paper is reviewed. Press n for the next paper.");
    });
  }
});

// ---------------------------------------------------------------------------------------
// Filters wiring
document.getElementById("search").addEventListener("input", e => {
  state.filters.q = e.target.value;
  store.set("filters", state.filters);
  renderFilters();
  renderList();
});
document.getElementById("sort").addEventListener("change", e => { state.filters.sort = e.target.value; saveFilters(); });
document.querySelectorAll("#status button").forEach(b => b.addEventListener("click", () => { state.filters.status = b.dataset.v; saveFilters(); }));
document.getElementById("filters-toggle").addEventListener("click", e => {
  const open = document.body.classList.toggle("filters-open");
  e.currentTarget.setAttribute("aria-expanded", String(open));
});
document.getElementById("help-button").addEventListener("click", () => document.getElementById("help").showModal());
document.getElementById("help-close").addEventListener("click", () => document.getElementById("help").close());

// ---------------------------------------------------------------------------------------
// Verdict calibration dialog
let lastCalibration = null;
async function openCalibration() {
  const dlg = document.getElementById("cal-dialog");
  const summary = document.getElementById("cal-summary");
  const body = document.getElementById("cal-body");
  const dlBtn = document.getElementById("cal-download");
  summary.textContent = "Loading calibration metrics…";
  body.replaceChildren();
  dlBtn.hidden = true;
  dlg.showModal();
  try {
    const data = await api("/api/calibration");
    lastCalibration = data;
    const ov = data.overall || {};
    if (!ov.total) {
      summary.textContent = "No reviewed verdicts recorded in this database yet.";
      return;
    }
    const fmtPct = v => (v == null ? "–" : `${(v * 100).toFixed(1)}%`);
    summary.textContent = `${ov.total} reviewed verdicts · ${ov.confirmed} confirmed · ${ov.benign} benign · ${ov.false_positive} false positive · precision ${fmtPct(ov.precision)}`;
    const rows = Object.entries(data.by_tool || {});
    if (rows.length) {
      body.append(el("table", {},
        el("thead", {}, el("tr", {}, ["Tool", "Conf", "Ben", "FP", "Precision"].map(h => el("th", {}, h)))),
        el("tbody", {}, rows.map(([tool, b]) => el("tr", {},
          el("td", {}, tool), el("td", {}, String(b.confirmed)), el("td", {}, String(b.benign)),
          el("td", {}, String(b.false_positive)), el("td", {}, fmtPct(b.precision)))))));
    }
    if (data.noisy_rules && data.noisy_rules.length) {
      body.append(el("div", { class: "noisy" },
        el("strong", {}, "Noisy rules (allowlist candidates):"),
        el("ul", {}, data.noisy_rules.map(r => el("li", {}, `[${r.kind}] ${r.rule}: ${r.confirmed} confirmed, ${r.false_positive} FP (${fmtPct(r.precision)})`)))));
      dlBtn.hidden = false;
    }
  } catch (e) {
    summary.textContent = "Could not load calibration: " + e.message;
  }
}
document.getElementById("cal-button").addEventListener("click", openCalibration);
document.getElementById("cal-close").addEventListener("click", () => document.getElementById("cal-dialog").close());
document.getElementById("cal-download").addEventListener("click", () => {
  if (!lastCalibration || !lastCalibration.suggested_allowlist) return;
  const blob = new Blob([JSON.stringify(lastCalibration.suggested_allowlist, null, 2) + "\n"], { type: "application/json" });
  const a = el("a", { href: URL.createObjectURL(blob), download: "integrity-allowlist.json" });
  document.body.append(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
});

// ---------------------------------------------------------------------------------------
// Reference index
const index = { info: null, timer: null };
function size(bytes) { return bytes >= 1e9 ? (bytes / 1e9).toFixed(1) + " GB" : Math.round((bytes || 0) / 1e6) + " MB"; }
function when(ts) { return ts ? new Date(ts * 1000).toLocaleString() : "never"; }
function duration(s) { return s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.round(s % 3600 / 60)} min` : `${Math.max(1, Math.round(s / 60))} min`; }

async function loadIndex() {
  try { index.info = await api("/api/index"); } catch (e) { return; }
  renderIndex();
  clearTimeout(index.timer);
  const busy = index.info.running;
  if (busy || document.getElementById("index-dialog").open) index.timer = setTimeout(loadIndex, busy ? 3000 : 15000);
}

function renderIndex() {
  const info = index.info, button = document.getElementById("index-button");
  if (!info || info.configured === false) { button.hidden = true; return; }
  const s = info.status || {};
  button.hidden = false;
  button.className = "pill-button " + (info.running ? "busy" : info.ready ? "ready" : "missing");
  button.textContent = info.running
    ? `Reference index: ${s.state === "finalizing" ? "finishing" : "updating"}${s.bytes_total ? " " + Math.floor(100 * s.bytes_done / s.bytes_total) + "%" : ""}`
    : info.ready ? `Reference index: ${info.snapshot_date}` : "Reference index: not built";
  const facts = [
    ["State", info.running ? (s.state === "finalizing" ? "finishing: " + s.message : "updating") : info.ready ? "ready" : "not built yet"],
    ["Snapshot", info.ready ? `${info.snapshot_date} · ${info.records.toLocaleString()} works` : "–"],
    ["Built", when(info.built_at)],
    ["Last check", when(info.last_check)],
    ["Folder", info.folder]];
  document.getElementById("index-facts").replaceChildren(...facts.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)]));
  const showProgress = info.running && s.parts_total;
  document.getElementById("index-progress").hidden = !showProgress;
  if (showProgress) {
    const share = s.bytes_total ? s.bytes_done / s.bytes_total : s.parts_done / s.parts_total;
    document.getElementById("index-bar").style.width = (100 * share).toFixed(1) + "%";
    document.getElementById("index-progress-text").textContent =
      `${s.parts_done}/${s.parts_total} parts · ${size(s.bytes_done)} of ${size(s.bytes_total)} · ${(s.records_done || 0).toLocaleString()} works` +
      (s.eta_s ? ` · about ${duration(s.eta_s)} left` : "");
  }
  document.getElementById("index-message").textContent = !info.running && s.message ? `Last run (${s.state}): ${s.message}` : "";
  document.getElementById("index-auto").checked = !!info.auto_update;
  document.getElementById("index-update").hidden = info.running;
  document.getElementById("index-check").hidden = info.running;
  document.getElementById("index-stop").hidden = !info.running;
  document.getElementById("index-update").textContent = info.ready ? "Update now" : (s.parts_done ? "Resume build" : "Build index");
}

async function indexAction(action, body) {
  const message = document.getElementById("index-message");
  try {
    if (action === "check") message.textContent = "Reading the snapshot manifest…";
    const result = await api("/api/index/" + action, { ...POST, body: JSON.stringify(body || {}) });
    if (action === "check") {
      message.textContent = result.parts
        ? `Snapshot ${result.snapshot_date}: ${result.parts} new parts to read (${size(result.bytes)}, ${result.records.toLocaleString()} records).`
        : `Up to date with snapshot ${result.snapshot_date}.`;
      return;
    }
  } catch (e) { message.textContent = "Error: " + e.message; return; }
  loadIndex();
}

document.getElementById("index-button").addEventListener("click", () => { document.getElementById("index-dialog").showModal(); loadIndex(); });
document.getElementById("index-close").addEventListener("click", () => document.getElementById("index-dialog").close());
document.getElementById("index-check").addEventListener("click", () => indexAction("check"));
document.getElementById("index-update").addEventListener("click", () => {
  const info = index.info;
  if (!info.ready && !(info.status || {}).parts_done &&
      !confirm("The first build downloads about 675 GB from the OpenAlex snapshot and takes several hours. Start it?")) return;
  indexAction("update");
});
document.getElementById("index-stop").addEventListener("click", () => indexAction("stop"));
document.getElementById("index-auto").addEventListener("change", e => indexAction("settings", { auto_update: e.target.checked }));

// ---------------------------------------------------------------------------------------
document.getElementById("needs-review-toggle")?.addEventListener("click", () => {
  state.filters.needsReviewOnly = !state.filters.needsReviewOnly;
  saveFilters();
});
document.getElementById("auto-advance-toggle")?.addEventListener("click", () => {
  state.filters.autoAdvance = !state.filters.autoAdvance;
  saveFilters();
});

// Start
loadIndex();
loadPapers().then(() => {
  const fromHash = Number((location.hash.match(/paper=(\d+)/) || [])[1]);
  const first = (fromHash && state.papers.find(p => p.id === fromHash)) || visiblePapers().find(p => p.findings) || state.papers.find(p => p.findings);
  if (first) openPaper(first.id);
});
