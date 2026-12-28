// The check page: choose a sample family or add photos, then show the family's list.

(function () {
  "use strict";

  const ISSUE_NAMES = {
    ped_phrase: "Past-illness line",
    onset_before_policy: "Illness before cover",
    date_mismatch: "Dates differ",
    missing_stamp: "No stamp",
    missing_signature: "No signature",
    bill_total_mismatch: "Total vs items",
    room_rent_over_limit: "Room rent over cap",
    investigation_only: "Tests only",
    initial_wait: "First 30 days",
    short_stay: "Same-day stay",
    retake_photo: "Retake photo",
  };
  const STATUS_NAMES = { accept: "Both reads agree", review: "Reads disagree", abstain: "Could not read" };

  const $ = (sel) => document.querySelector(sel);
  const state = { samples: [], featured: [], policies: [], kinds: [], status: null, photos: [], current: null };

  // Small DOM builder; children that are strings become text nodes, so page text is never HTML.
  function h(tag, attrs, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v === null || v === undefined || v === false) continue;
      if (k === "class") el.className = v;
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat()) {
      if (kid === null || kid === undefined || kid === false) continue;
      el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
    return el;
  }
  const iconEl = (name) => { const s = h("span"); s.innerHTML = window.Pixel ? window.Pixel.icon(name) : ""; return s; };

  async function getJSON(url, opts) {
    const res = await fetch(url, opts);
    let data = null;
    try { data = await res.json(); } catch { /* not JSON */ }
    if (!res.ok) throw new Error((data && data.error) || "Something went wrong on our side.");
    return data;
  }

  // ---------------- sample families ----------------
  function familyButton(s) {
    const copy = s.photo_copy ? [h("span", { class: "chip photo" }, "Photo copy")] : [];
    const chips = s.planted.length
      ? s.planted.map((k) => h("span", { class: "chip" }, ISSUE_NAMES[k] || k))
      : [h("span", { class: "chip clean" }, "Nothing planted")];
    const btn = h(
      "button",
      { class: "family", type: "button", "aria-pressed": "false", "data-id": s.id, onclick: () => openSample(s.id) },
      h("span", { class: "who" }, (s.patient || s.id) + (s.photo_copy ? ", simulated photo" : "")),
      h("span", { class: "meta" }, `${s.pages.map((p) => p.label).join(" · ")}`),
      h("span", { class: "meta" }, s.policy_product),
      h("span", { class: "chips", "aria-label": "Planted problems" }, copy, chips),
    );
    return h("li", {}, btn);
  }

  function renderFamilies() {
    const byId = new Map(state.samples.map((s) => [s.id, s]));
    $("#featured").replaceChildren(...state.featured.map((id) => familyButton(byId.get(id))));
    const rest = state.samples.filter((s) => !state.featured.includes(s.id));
    $("#all").replaceChildren(...rest.map(familyButton));
    $("#more").querySelector("summary").textContent = `All sample families (${state.samples.length})`;
  }

  function markSelected(id) {
    document.querySelectorAll(".family").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.id === id)));
  }

  function pagesStrip(pages, reading) {
    return h(
      "div",
      { class: "pages", role: "list", "aria-label": "Pages" },
      pages.map((p) =>
        h(
          "figure",
          { class: "page-thumb" + (reading ? " reading" : ""), role: "listitem", tabindex: "0",
            onclick: () => openViewer(p), onkeydown: (e) => { if (e.key === "Enter") openViewer(p); } },
          h("img", { src: p.image, alt: `${p.label}, page image`, loading: "lazy" }),
          h("figcaption", {}, p.caption || p.label),
        ),
      ),
    );
  }

  async function openSample(id) {
    const sample = state.samples.find((s) => s.id === id);
    if (!sample) return;
    markSelected(id);
    history.replaceState(null, "", `/check?family=${encodeURIComponent(id)}`);
    const pages = sample.pages.map((p, i) => ({ ...p, caption: `${p.label}, page ${i + 1}` }));
    const ws = $("#workspace");
    ws.setAttribute("aria-busy", "true");
    ws.replaceChildren(
      header(sample.patient, sample.policy_product, null),
      pagesStrip(pages, true),
      h("p", { class: "note" }, "Reading each page twice…"),
      h("div", { class: "skel" }), h("div", { class: "skel", style: "width:70%" }), h("div", { class: "skel", style: "width:85%" }),
    );
    try {
      const result = await getJSON(`/api/check?sample=${encodeURIComponent(id)}`);
      state.current = { result, pages, title: sample.patient, report: `/api/report?sample=${encodeURIComponent(id)}` };
      renderReport();
    } catch (err) {
      ws.replaceChildren(errorBox(err.message));
    } finally {
      ws.setAttribute("aria-busy", "false");
    }
  }

  // ---------------- report ----------------
  function header(title, subtitle, reportUrl) {
    return h(
      "div",
      { class: "report-top" },
      h("div", {}, h("p", { class: "label", style: "margin:0 0 6px" }, "Claim paper check"), h("h2", {}, title || "Your papers"),
        h("p", { class: "small", style: "margin:6px 0 0" }, subtitle || "")),
      reportUrl
        ? h("div", { class: "actions", style: "margin:0" },
            h("a", { class: "btn ghost sm", href: reportUrl, target: "_blank", rel: "noopener" }, "Open as one page ↗"),
            h("button", { class: "btn ghost sm", type: "button", onclick: () => window.print() }, "Print"))
        : null,
    );
  }

  function kpis(result) {
    return h(
      "div",
      { class: "kpis", role: "list" },
      result.sections.map((s) =>
        h("div", { class: `kpi ${s.tone}`, role: "listitem" }, h("b", {}, String(s.flags.length)), h("span", {}, s.count_label)),
      ),
    );
  }

  function flagCard(f, tone) {
    return h(
      "article",
      { class: `flag ${tone}` },
      h("p", { class: "reason" }, f.reason),
      f.evidence ? h("p", { class: "evidence" }, "On the paper: ", h("q", {}, f.evidence)) : null,
      h("p", { class: "where" }, f.page_label),
      f.clause
        ? h("details", {}, h("summary", {}, `Your policy: ${f.clause.title} (${f.clause.id}, ${f.clause.page == null ? "in your policy wording" : `page ${f.clause.page} of the wording`})`),
            h("p", {}, f.clause.text))
        : null,
    );
  }

  function listView(result) {
    const out = [];
    if (!result.flag_count) out.push(h("div", { class: "all-clear" }, result.nothing_found));
    for (const s of result.sections) {
      if (!s.flags.length) continue;
      out.push(
        h("div", { class: "group-head" }, h("span", { class: `dot ${s.tone}`, "aria-hidden": "true" }), h("h3", {}, s.heading),
          h("span", { class: "count" }, String(s.flags.length))),
        ...s.flags.map((f) => flagCard(f, s.tone)),
      );
    }
    return out;
  }

  function auditView(result) {
    const c = result.statuses;
    const intro = h("p", { class: "note", style: "margin:0 0 16px" },
      `${c.accept} values where both reads agree, ${c.review} where they disagree, ${c.abstain} that could not be read. Only values where both reads agree are used by the checks.`);
    const pages = result.readings.map((page) => {
      const rows = [...page.fields, ...page.history_lines, ...page.bill_lines].map((v) =>
        h("tr", {},
          h("td", {}, v.label),
          h("td", { class: "v" }, v.text === null ? "—" : v.text),
          h("td", {}, h("span", { class: `status ${v.status}` }, STATUS_NAMES[v.status] || v.status)),
          h("td", { class: "raw" }, v.reads.length ? v.reads.map((r) => (r === null ? "(none)" : r)).join("  |  ") : "answer key")),
      );
      return h("div", { class: "audit-page" }, h("h4", {}, page.label),
        h("div", { class: "table-wrap" }, h("table", {},
          h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Field"), h("th", { scope: "col" }, "Value"),
            h("th", { scope: "col" }, "Gate"), h("th", { scope: "col" }, "Read A | Read B"))),
          h("tbody", {}, rows))));
    });
    return [intro, ...pages];
  }

  function policyView(result) {
    const p = result.policy;
    const money = (n) => (n === null || n === undefined ? "No limit" : `Rs ${Number(n).toLocaleString("en-IN")} a day`);
    return [
      h("div", { class: "paper policy-card", style: "box-shadow:var(--lift-sm)" },
        h("p", { class: "label", style: "margin:0 0 12px" }, "Policy schedule"),
        h("dl", {},
          h("dt", {}, "Insurer"), h("dd", {}, p.insurer),
          h("dt", {}, "Product"), h("dd", {}, `${p.product} (${p.uin})`),
          h("dt", {}, "Cover from"), h("dd", {}, p.first_inception_date || p.start_date),
          h("dt", {}, "Room rent cap"), h("dd", {}, money(p.room_rent_limit_per_day)),
          h("dt", {}, "Waiting period"), h("dd", {}, `${p.ped_waiting_months} months for pre-existing diseases`),
          h("dt", {}, "Declared"), h("dd", {}, p.declared_conditions.length ? p.declared_conditions.join(", ") : "Nothing declared"))),
      ...p.clauses.map((c) => h("div", { class: "source" }, h("h3", {}, c.title), h("span", { class: "ref" }, `${c.id} · ${c.page == null ? "in your policy wording" : `page ${c.page} of the wording`}`),
        h("blockquote", {}, c.text))),
    ];
  }

  function renderReport() {
    const { result, pages, title, report } = state.current;
    const p = result.policy;
    const ws = $("#workspace");
    const body = h("div", { id: "tab-body" });
    const views = { list: listView, audit: auditView, policy: policyView };
    const tabs = h("div", { class: "tabs", role: "tablist", "aria-label": "Report views" });
    const select = (key) => {
      tabs.querySelectorAll("button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.key === key)));
      body.replaceChildren(...views[key](result));
    };
    [["list", "What to ask"], ["audit", "How each value was read"], ["policy", "Your policy"]].forEach(([key, label]) =>
      tabs.append(h("button", { role: "tab", type: "button", "data-key": key, onclick: () => select(key) }, label)));

    ws.replaceChildren(
      header(title, `${p.insurer}: ${p.product} (${p.uin}) · ${pages.length} pages checked`, report),
      h("p", { class: `mode ${result.mode}` }, result.mode_note),
      kpis(result),
      pagesStrip(pages, false),
      tabs,
      body,
      h("div", { class: "report-foot" },
        h("p", {}, result.accuracy_note),
        h("p", {}, "This is a list of questions to ask, not legal or medical advice."),
        h("p", {}, "This check does not send your papers to the insurer or the hospital.")),
    );
    select("list");
  }

  function errorBox(message) {
    return h("div", { class: "empty" }, iconEl("eye"), h("h3", {}, "That did not work"), h("p", {}, message));
  }

  // ---------------- viewer ----------------
  function openViewer(p) {
    const dlg = $("#viewer");
    $("#viewer-img").src = p.image;
    $("#viewer-img").alt = `${p.caption || p.label}, page image`;
    $("#viewer-title").textContent = p.caption || p.label;
    if (dlg.showModal) dlg.showModal();
  }

  // ---------------- your photos ----------------
  function renderPhotos() {
    const list = $("#photo-list");
    list.replaceChildren(
      ...state.photos.map((ph, i) =>
        h("li", { class: "photo-row" },
          h("img", { src: ph.url, alt: `Photo ${i + 1}` }),
          (() => {
            const sel = h("select", { "aria-label": `Kind of paper in photo ${i + 1}`, onchange: (e) => { ph.kind = e.target.value; } },
              state.kinds.map((k) => h("option", { value: k.value, selected: k.value === ph.kind }, k.label)));
            return sel;
          })(),
          h("button", { class: "icon-btn", type: "button", "aria-label": `Remove photo ${i + 1}`,
            onclick: () => { URL.revokeObjectURL(ph.url); state.photos.splice(i, 1); renderPhotos(); } }, "✕")),
      ),
    );
    $("#photo-submit").disabled = !state.photos.length || !(state.status && state.status.photos);
  }

  function addFiles(files) {
    for (const file of files) {
      if (state.photos.length >= 12) break;
      if (!/^image\/(jpeg|png)$/.test(file.type)) continue;
      const n = state.photos.length;
      const kind = n === 0 ? "summary" : n === 1 ? "bill" : "prescription";
      state.photos.push({ file, kind, url: URL.createObjectURL(file) });
    }
    renderPhotos();
  }

  const toBase64 = (file) => new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result).split(",")[1] || "");
    r.onerror = () => reject(new Error("A photo could not be opened."));
    r.readAsDataURL(file);
  });

  async function submitPhotos(e) {
    e.preventDefault();
    if (!state.photos.length) return;
    markSelected(null);
    const ws = $("#workspace");
    const pages = state.photos.map((ph, i) => {
      const label = state.kinds.find((k) => k.value === ph.kind)?.label || ph.kind;
      return { image: ph.url, label, caption: `${label}, photo ${i + 1}` };
    });
    ws.setAttribute("aria-busy", "true");
    ws.replaceChildren(header("Your papers", "", null), pagesStrip(pages, true), h("p", { class: "note" }, "Reading each page twice. On a GPU this takes about a minute a page."));
    try {
      const photos = await Promise.all(state.photos.map(async (ph) => ({ kind: ph.kind, data: await toBase64(ph.file) })));
      const result = await getJSON("/api/check", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ policy: $("#policy").value, photos }),
      });
      state.current = { result, pages, title: "Your papers", report: null };
      renderReport();
    } catch (err) {
      ws.replaceChildren(errorBox(err.message));
    } finally {
      ws.setAttribute("aria-busy", "false");
    }
  }

  function setTab(which) {
    const samples = which === "samples";
    $("#tab-samples").setAttribute("aria-selected", String(samples));
    $("#tab-photos").setAttribute("aria-selected", String(!samples));
    $("#pane-samples").hidden = !samples;
    $("#pane-photos").hidden = samples;
  }

  async function init() {
    $("#tab-samples").addEventListener("click", () => setTab("samples"));
    $("#tab-photos").addEventListener("click", () => setTab("photos"));
    $("#file").addEventListener("change", (e) => { addFiles(e.target.files); e.target.value = ""; });
    const drop = $("#drop");
    ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
    drop.addEventListener("drop", (e) => addFiles(e.dataTransfer.files));
    $("#photo-form").addEventListener("submit", submitPhotos);
    $("#viewer-close").addEventListener("click", () => $("#viewer").close());
    $("#viewer").addEventListener("click", (e) => { if (e.target.id === "viewer") e.target.close(); });

    try {
      const [samples, policies, status] = await Promise.all([getJSON("/api/samples"), getJSON("/api/policies"), getJSON("/api/status")]);
      Object.assign(state, { samples: samples.samples, featured: samples.featured, policies: policies.policies, kinds: policies.kinds, status });
      renderFamilies();
      $("#policy").replaceChildren(...state.policies.map((p) => h("option", { value: p.uin }, `${p.product} (${p.uin})`)));
      if (!status.photos) {
        const note = $("#photo-note");
        note.classList.add("warn");
        note.textContent = "Reading your own photos needs Patram 1.5 on a GPU. This demo runs without one, so try a sample family here, or run notebooks/check_your_papers.ipynb on Kaggle or Colab.";
      }
      const wanted = new URLSearchParams(location.search).get("family");
      if (wanted && state.samples.some((s) => s.id === wanted)) openSample(wanted);
    } catch (err) {
      $("#featured").replaceChildren(h("li", {}, h("p", { class: "note warn" }, err.message)));
    }
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
