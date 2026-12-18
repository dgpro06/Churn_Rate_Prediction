/* CSE440 · Customer Churn Prediction — web form logic (vanilla JS, no build step, works offline). */
(() => {
  "use strict";

  // Friendly labels + hints. Field names = dataset column names (the API contract).
  const FIELDS = {
    Tenure: { label: "Tenure", hint: "months with the company", step: 1 },
    OrderCount: { label: "Orders last month", step: 1 },
    DaySinceLastOrder: { label: "Days since last order", step: 1 },
    HourSpendOnApp: { label: "Hours on app", hint: "per day, on average", step: 1 },
    SatisfactionScore: { label: "Satisfaction score", type: "select", options: [1, 2, 3, 4, 5], hint: "1 = low, 5 = high" },
    Complain: { label: "Complaint last month", type: "select", options: [[0, "No"], [1, "Yes"]] },
    CashbackAmount: { label: "Average cashback", step: 0.01 },
    CouponUsed: { label: "Coupons used last month", step: 1 },
    OrderAmountHikeFromlastYear: { label: "Order amount growth", hint: "% vs last year", step: 1 },
    PreferredPaymentMode: { label: "Payment method", type: "category" },
    PreferredLoginDevice: { label: "Login device", type: "category" },
    CityTier: { label: "City tier", type: "select", options: [1, 2, 3] },
    Gender: { label: "Gender", type: "category" },
    MaritalStatus: { label: "Marital status", type: "category" },
    PreferedOrderCat: { label: "Preferred order category", type: "category" },
    NumberOfDeviceRegistered: { label: "Devices registered", step: 1 },
    NumberOfAddress: { label: "Saved addresses", step: 1 },
    WarehouseToHome: { label: "Warehouse to home", hint: "km", step: 1 },
  };
  const GROUP_HINTS = {
    Activity: "how the customer uses the shop",
    Satisfaction: "how happy they are",
    Value: "what they get from the shop",
    Profile: "how they pay and log in",
    Other: "personal details and preferences",
  };
  const OTHER = ["Gender", "MaritalStatus", "PreferedOrderCat", "NumberOfDeviceRegistered", "NumberOfAddress", "WarehouseToHome"];

  const $ = (sel, root = document) => root.querySelector(sel);
  const form = $("#customer-form");
  const resultEl = $("#result");
  const state = { info: null, examples: null, reportBuilt: false };

  // ------------------------------------------------------------- helpers
  const el = (tag, attrs = {}, ...children) => {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v === undefined || v === null || v === false) continue;
      if (k === "class") node.className = v;
      else if (k === "text") node.textContent = v;
      else node.setAttribute(k, v === true ? "" : v);
    }
    children.flat().forEach((c) => c != null && node.append(c));
    return node;
  };
  const fmt = (v, d = 3) => (typeof v === "number" ? v.toFixed(d) : v);
  const pct = (v) => `${Math.round(v * 100)}%`;

  async function getJSON(url, options) {
    const res = await fetch(url, options);
    const body = await res.json().catch(() => ({}));
    if (!res.ok) {
      const err = new Error(body.error || `Request failed (${res.status})`);
      err.status = res.status;
      err.body = body;
      throw err;
    }
    return body;
  }

  // ------------------------------------------------------------- build form
  function buildField(name) {
    const meta = FIELDS[name] || { label: name };
    const range = state.info.numeric_ranges[name];
    const wrap = el("label", { class: "field", "data-field": name });
    wrap.append(el("span", { class: "field__label", text: meta.label }));
    let input;
    if (meta.type === "category" || meta.type === "select") {
      const options = meta.type === "category"
        ? state.info.categorical_values[name].map((v) => [v, v])
        : meta.options.map((o) => (Array.isArray(o) ? o : [o, o]));
      input = el("select", { name },
        el("option", { value: "", text: "Choose…", disabled: true, selected: true }),
        options.map(([v, t]) => el("option", { value: v, text: t })));
    } else {
      input = el("input", {
        type: "number", name, inputmode: "decimal",
        min: 0, max: range ? range.max : undefined, step: meta.step || "any",
      });
    }
    wrap.append(input);
    const hintBits = [];
    if (meta.hint) hintBits.push(meta.hint);
    if (range && !meta.type) hintBits.push(`0–${range.max}`);
    if (hintBits.length) wrap.append(el("span", { class: "field__hint", text: hintBits.join(" · ") }));
    wrap.append(el("span", { class: "field__error", hidden: true }));
    return wrap;
  }

  function buildForm() {
    const host = $("#field-groups");
    host.replaceChildren();
    const quick = state.info.quick_model;
    const key = quick ? quick.fields : [];
    if (key.length) {
      host.append(el("fieldset", { class: "group group--key" },
        el("legend", { class: "group__head" },
          el("span", { class: "group__title", text: "Key details" }),
          el("span", { class: "group__hint", text: "required · enough for a quick prediction" })),
        el("div", { class: "group__grid" }, key.map(buildField))));
    }
    const groups = { ...state.info.feature_groups, Other: OTHER };
    const more = el("details", { class: "more", id: "more-details", open: key.length ? undefined : true },
      el("summary", { class: "more__summary" },
        el("span", { class: "more__title", text: key.length ? "More details (optional)" : "Customer details" }),
        el("span", { class: "more__hint", text: key.length
          ? "fill these too for the full model, which is more accurate" : "" })));
    for (const [group, fields] of Object.entries(groups)) {
      const rest = fields.filter((f) => !key.includes(f));
      if (!rest.length) continue;
      more.append(el("fieldset", { class: "group" },
        el("legend", { class: "group__head" },
          el("span", { class: "group__title", text: group }),
          el("span", { class: "group__hint", text: GROUP_HINTS[group] || "" })),
        el("div", { class: "group__grid" }, rest.map(buildField))));
    }
    host.append(more);
  }

  // fieldsets/legends need a small reset to look like the design
  const legendStyle = document.createElement("style");
  legendStyle.textContent = "fieldset.group{border:0;padding:0;margin:20px 0 0;min-width:0}legend.group__head{padding:0;display:flex}";
  document.head.append(legendStyle);

  // ------------------------------------------------------------- read / fill form
  function readForm() {
    const data = {};
    const idVal = form.elements.CustomerID.value.trim();
    if (idVal !== "") data.CustomerID = Number(idVal);
    for (const name of state.info.feature_columns) {
      const input = form.elements[name];
      const raw = input.value.trim();
      const meta = FIELDS[name] || {};
      if (meta.type === "category") data[name] = raw || null;
      else data[name] = raw === "" ? null : Number(raw);
    }
    return data;
  }

  function fillForm(customer) {
    clearErrors();
    const more = $("#more-details");
    if (more) more.open = true;
    form.elements.CustomerID.value = customer.CustomerID ?? "";
    for (const name of state.info.feature_columns) {
      const v = customer[name];
      form.elements[name].value = v === null || v === undefined ? "" : String(v);
    }
  }

  function clearErrors() {
    form.querySelectorAll(".field.is-invalid").forEach((f) => f.classList.remove("is-invalid"));
    form.querySelectorAll(".field__error").forEach((e) => { e.hidden = true; e.textContent = ""; });
    const box = $("#form-error");
    box.hidden = true;
    box.textContent = "";
  }

  function showErrors(details) {
    const general = [];
    for (const d of details) {
      const name = String(d.field).split(".").pop();
      const field = form.querySelector(`.field[data-field="${name}"]`);
      if (field) {
        field.classList.add("is-invalid");
        const msg = field.querySelector(".field__error");
        msg.hidden = false;
        msg.textContent = d.message;
      } else general.push(`${d.field}: ${d.message}`);
    }
    const box = $("#form-error");
    box.textContent = details.length === 1 && !general.length
      ? "Please fix the highlighted field."
      : `Please fix the ${details.length} highlighted fields.` + (general.length ? " " + general.join(" · ") : "");
    box.hidden = false;
    const first = form.querySelector(".field.is-invalid input, .field.is-invalid select");
    if (first) first.focus();
  }

  // ------------------------------------------------------------- result card
  function renderResult(r) {
    const bands = state.info.risk_bands;
    const tpl = $("#result-template").content.cloneNode(true);
    $(".result__customer", tpl).textContent = r.customer_id != null ? `#${r.customer_id}` : "New customer";
    const badge = $(".badge", tpl);
    badge.classList.add(`badge--${r.risk_level}`);
    $(".badge__icon", tpl).textContent = { LOW: "✓", MEDIUM: "!", HIGH: "▲" }[r.risk_level];
    $(".badge__text", tpl).textContent = `${r.risk_level} RISK`;

    $(".prob__value", tpl).textContent = r.churn_probability.toFixed(2);
    const lowW = bands.low[1] * 100, medW = (bands.medium[1] - bands.medium[0]) * 100;
    $(".band--low", tpl).style.width = `${lowW}%`;
    $(".band--medium", tpl).style.width = `${medW}%`;
    $(".band--high", tpl).style.width = `${100 - lowW - medW}%`;
    $(".scale-low", tpl).style.left = `${lowW}%`;
    $(".scale-low", tpl).textContent = bands.low[1].toFixed(2);
    $(".scale-high", tpl).style.left = `${bands.high[0] * 100}%`;
    $(".scale-high", tpl).textContent = bands.high[0].toFixed(2);
    const thr = $(".gauge__threshold", tpl);
    thr.style.left = `${r.threshold * 100}%`;
    $("span", thr).textContent = `threshold ${r.threshold.toFixed(2)}`;
    $(".gauge", tpl).setAttribute("aria-label", `Churn probability ${pct(r.churn_probability)}, risk ${r.risk_level}`);
    const fill = $(".gauge__fill", tpl);
    fill.style.width = "0%";
    $(".prob__verdict", tpl).textContent = r.prediction === 1
      ? `Predicted to churn (probability is at or above the ${r.threshold.toFixed(2)} threshold).`
      : `Predicted to stay (probability is below the ${r.threshold.toFixed(2)} threshold).`;

    const list = $(".factor-list", tpl);
    const maxImpact = Math.max(...r.top_factors.map((f) => Math.abs(f.impact)), 0.001);
    $(".factors__title", tpl).textContent = r.risk_level === "LOW" ? "Top reasons to stay" : "Top factors";
    for (const f of r.top_factors) {
      const up = f.direction === "increases_risk";
      list.append(el("li", { class: `factor ${up ? "factor--up" : "factor--down"}` },
        el("span", { class: "factor__arrow", text: up ? "▲" : "▼", "aria-hidden": "true" }),
        el("span", { class: "factor__text", text: f.text },
          el("span", { class: "factor__sub", text: `${up ? "raises" : "lowers"} churn risk · impact ${f.impact > 0 ? "+" : ""}${f.impact.toFixed(2)}` })),
        el("span", { class: "factor__bar", "aria-hidden": "true" },
          Object.assign(el("span"), { style: `width:${Math.round((Math.abs(f.impact) / maxImpact) * 100)}%` }))));
    }
    $(".action__text", tpl).textContent = r.suggested_action;
    const d = r.suggested_discount;
    const disc = $(".discount", tpl);
    disc.classList.toggle("discount--none", d.percent === 0);
    $(".discount__value", tpl).textContent = d.percent === 0 ? "No discount" : `${d.percent}% off`;
    $(".discount__reason", tpl).textContent = d.reason;
    const used = r.model_used === "quick"
      ? `Quick model (${r.fields_used} key fields) · fill the optional details for the full model`
      : `Full model (${r.fields_used} fields)`;
    $(".result__meta", tpl).textContent = `${used} · ${r.model_name} · impacts are SHAP values (log-odds) · ${new Date().toLocaleTimeString()}`;

    resultEl.classList.remove("result--empty", "is-updating");
    resultEl.replaceChildren(tpl);
    requestAnimationFrame(() => requestAnimationFrame(() => {
      $(".gauge__fill", resultEl).style.width = `${Math.max(r.churn_probability * 100, 1.5)}%`;
    }));
  }

  // ------------------------------------------------------------- events
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearErrors();
    const btn = $("#predict-btn");
    btn.disabled = true;
    btn.textContent = "Predicting…";
    resultEl.classList.add("is-updating");
    try {
      const r = await getJSON("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(readForm()),
      });
      renderResult(r);
      if (window.matchMedia("(max-width: 920px)").matches) resultEl.scrollIntoView({ behavior: "smooth" });
    } catch (err) {
      resultEl.classList.remove("is-updating");
      if (err.status === 422 && err.body.details) showErrors(err.body.details);
      else {
        const box = $("#form-error");
        box.textContent = `Could not get a prediction: ${err.message}. Is the API running?`;
        box.hidden = false;
      }
    } finally {
      btn.disabled = false;
      btn.textContent = "Predict churn";
    }
  });

  form.addEventListener("reset", () => {
    setTimeout(() => {
      clearErrors();
      form.querySelectorAll("select").forEach((s) => (s.selectedIndex = 0));
      const more = $("#more-details");
      if (more && state.info.quick_model) more.open = false;
    });
    resultEl.className = "card result result--empty";
    resultEl.innerHTML = '<div class="result__placeholder"><div class="placeholder-gauge" aria-hidden="true"><span></span></div>' +
      "<p><strong>No prediction yet.</strong></p><p>Fill in the form (or use one of the example buttons) and press <em>Predict churn</em>.</p></div>";
  });

  $("#fill-high").addEventListener("click", () => state.examples && fillForm(state.examples.high_risk.customer));
  $("#fill-loyal").addEventListener("click", () => state.examples && fillForm(state.examples.loyal.customer));

  // tabs
  const tabs = [["#tab-predict", "#panel-predict"], ["#tab-report", "#panel-report"]];
  for (const [tabSel, panelSel] of tabs) {
    $(tabSel).addEventListener("click", () => {
      for (const [t, p] of tabs) {
        const active = t === tabSel;
        $(t).classList.toggle("is-active", active);
        $(t).setAttribute("aria-selected", String(active));
        $(p).hidden = !active;
      }
      if (panelSel === "#panel-report") buildReport();
    });
  }

  // ------------------------------------------------------------- model report
  function buildReport() {
    if (state.reportBuilt || !state.info) return;
    state.reportBuilt = true;
    const info = state.info;
    const m = info.test_metrics;
    const cm = info.confusion_matrix;
    const stats = [
      ["Chosen model", info.model_name, info.selection_reason],
      ["Recall", fmt(m.recall), `${cm.tp} of ${cm.tp + cm.fn} churners caught`],
      ["F1-score", fmt(m.f1), "balance of precision and recall"],
      ["ROC-AUC", fmt(m.roc_auc), "ranking quality (1 = perfect)"],
      ["Precision", fmt(m.precision), `${cm.fp} false alarms`],
      ["Threshold", fmt(info.threshold, 2), "chosen on training data"],
    ];
    if (info.quick_model) {
      const q = info.quick_model;
      stats.push(["Quick model", `F1 ${fmt(q.test_metrics.f1)}`,
        `${q.fields.length} key fields · recall ${fmt(q.test_metrics.recall)} · ROC-AUC ${fmt(q.test_metrics.roc_auc)}`]);
    }
    $("#stat-row").replaceChildren(...stats.map(([label, value, sub]) =>
      el("div", { class: "card stat" }, el("p", { class: "stat__label", text: label }),
        el("p", { class: "stat__value", text: value }), el("p", { class: "stat__sub", text: sub }))));

    const cols = [["model", "Model"], ["threshold", "Threshold"], ["accuracy", "Accuracy"], ["precision", "Precision"],
      ["recall", "Recall"], ["f1", "F1"], ["roc_auc", "ROC-AUC"], ["tp", "TP"], ["fn", "FN"], ["fp", "FP"], ["tn", "TN"]];
    const table = $("#comparison-table");
    table.replaceChildren(
      el("thead", {}, el("tr", {}, cols.map(([, t]) => el("th", { scope: "col", text: t })))),
      el("tbody", {}, info.comparison.map((row) =>
        el("tr", { class: row.model === info.model_name ? "is-best" : "" },
          cols.map(([k]) => el("td", { text: typeof row[k] === "number" && !["tp", "fn", "fp", "tn"].includes(k) ? fmt(row[k], k === "threshold" ? 2 : 3) : row[k] }))))));

    $("#figure-grid").replaceChildren(...info.figures.map((f) =>
      el("figure", { class: f.wide ? "card figure figure--wide" : "card figure" },
        el("img", { src: f.url, alt: f.caption, loading: "lazy" }),
        el("figcaption", { text: f.caption }))));
  }

  // ------------------------------------------------------------- init
  async function init() {
    try {
      const [info, examples] = await Promise.all([getJSON("/model-info"), getJSON("/static/examples.json").catch(() => null)]);
      state.info = info;
      state.examples = examples;
      buildForm();
      const m = info.test_metrics;
      $("#model-line").innerHTML = "";
      $("#model-line").append("Model: ", el("strong", { text: info.model_name }),
        ` · test recall ${fmt(m.recall)} · F1 ${fmt(m.f1)} · ROC-AUC ${fmt(m.roc_auc)}`);
      if (!examples) ["#fill-high", "#fill-loyal"].forEach((s) => ($(s).disabled = true));
      // Demo shortcuts: /?example=high | /?example=loyal (fill + predict), /?tab=report
      const params = new URLSearchParams(location.search);
      const ex = { high: "high_risk", loyal: "loyal" }[params.get("example")];
      if (ex || params.get("tab")) document.body.classList.add("no-anim");  // static screenshots: no mid-animation frames
      if (ex && examples) {
        fillForm(examples[ex].customer);
        form.requestSubmit();
      }
      if (params.get("tab") === "report") $("#tab-report").click();
    } catch (err) {
      $("#model-line").textContent = `Could not load the model (${err.message}). Start the API with: uvicorn app.main:app`;
    }
  }
  init();
})();
