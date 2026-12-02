(() => {
  "use strict";
  const data = window.LENDING_RESULTS;
  const byId = id => document.getElementById(id);
  const number = new Intl.NumberFormat("en-US");
  const count = v => number.format(v);
  const pct = (v, digits = 2) => (Number(v) * 100).toFixed(digits) + "%";
  const decimal = (v, digits = 3) => Number(v).toFixed(digits);
  const escape = value => String(value).replace(/[&<>"']/g, char =>
    ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"})[char]);
  const outcome = data.cohort.outcome_counts;
  const ensemble = data.ensemble;
  const names = {
    "logistic_C0.1_none": "Logistic regression",
    random_forest_leaf20_none: "Random forest",
    hist_gradient_boosting_leaves31_none: "Histogram gradient boosting",
  };

  function table(id, headers, rows) {
    const target = byId(id);
    const caption = target.querySelector("caption");
    const header = headers.map(h => `<th scope="col">${escape(h)}</th>`).join("");
    const body = rows.map(([name, ...values]) =>
      `<tr><th scope="row">${escape(name)}</th>${values.map(v => `<td>${escape(v)}</td>`).join("")}</tr>`).join("");
    target.innerHTML = (caption ? caption.outerHTML : "") + `<thead><tr>${header}</tr></thead><tbody>${body}</tbody>`;
  }

  function bars(id, values, maximum) {
    byId(id).innerHTML = values.map(({name, value, label}) =>
      `<div class="bar-row"><span>${escape(name)}</span><div class="bar-track" aria-hidden="true"><div class="bar-fill" style="width:${100 * value / maximum}%"></div></div><span class="bar-value">${escape(label)}</span></div>`).join("");
  }

  byId("cohort").innerHTML = [
    ["Accepted records", count(data.cohort.raw_row_count)],
    ["Resolved loans", count(data.cohort.final_row_count)],
    ["Observed default", pct(data.cohort.default_rate)],
  ].map(([label, value]) => `<div><dt>${label}</dt><dd>${value}</dd></div>`).join("");
  byId("cleaning-note").textContent =
    `${count(data.cohort.status_exclusions.total)} records lacked an included outcome. The resolved cohort contains ${count(outcome.charged_off_or_default)} defaults and ${count(outcome.fully_paid)} fully paid loans.`;

  const toggles = [...document.querySelectorAll("[data-group]")];
  function showDefaultRates(group) {
    toggles.forEach(button => button.setAttribute("aria-pressed", String(button.dataset.group === group)));
    bars("default-chart", data[group].map(row => ({
      name: row.name, value: row.rate, label: pct(row.rate, 1),
    })), .5);
    byId("default-note").textContent = group === "grade"
      ? `Grade A: ${pct(data.grade[0].rate)} across ${count(data.grade[0].n)} loans. Grade G: ${pct(data.grade.at(-1).rate)} across ${count(data.grade.at(-1).n)} loans.`
      : "Annual rates use the number of defaults divided by the number of resolved loans in that year. Recent vintages have shorter follow-up.";
  }
  toggles.forEach(button => button.addEventListener("click", () => showDefaultRates(button.dataset.group)));
  showDefaultRates("grade");

  const axis = x => 100 * (x - .75) / 1.8;
  byId("effects-chart").innerHTML = data.effects.map(r =>
    `<div class="effect-row"><span>${escape(r.name)}</span><div class="effect-track" aria-hidden="true"><span class="reference" style="left:${axis(1)}%"></span><span class="interval" style="left:${axis(r.or_ci_low)}%;width:${axis(r.or_ci_high) - axis(r.or_ci_low)}%"></span><span class="point" style="left:${axis(r.odds_ratio)}%"></span></div><span class="effect-value">${decimal(r.odds_ratio, 2)} <small>(${decimal(r.or_ci_low, 3)}–${decimal(r.or_ci_high, 3)})</small></span></div>`).join("");

  table("model-table", ["Model", "ROC-AUC", "Avg. precision"], data.original.map(r => [
    names[r.model] ?? r.model,
    decimal(r.roc_auc), decimal(r.pr_auc_ap),
  ]));
  byId("calibration-note").textContent =
    `Histogram boosting predicted ${pct(data.selected2018.mean_predicted_prob)} on average. The observed default rate was ${pct(data.selected2018.observed_default_rate)}.`;

  function calibration() {
    const x = value => 47 + Number(value) * 740;
    const y = value => 212 - Number(value) * 370;
    const ticks = [0, .1, .2, .3, .4, .5];
    const grid = ticks.map(v =>
      `<path d="M47 ${y(v)}H417" stroke="#d7e2e3"/><text x="42" y="${y(v) + 4}" text-anchor="end">${pct(v, 0)}</text><text x="${x(v)}" y="229" text-anchor="middle">${pct(v, 0)}</text>`).join("");
    const points = data.calibration.map(r => [x(r.mean_predicted_prob), y(r.observed_default_rate)]);
    byId("calibration-chart").innerHTML = `<svg role="img" aria-labelledby="cal-title cal-description" viewBox="0 0 442 252">
      <title id="cal-title">Observed versus predicted default risk</title>
      <desc id="cal-description">The model overpredicted risk in the highest score groups on the original 2018 cohort. The dashed diagonal represents perfect calibration.</desc>
      <g font-size="12">${grid}</g><path d="M47 212L417 27" stroke="#698087" stroke-dasharray="6 4"/>
      <polyline fill="none" stroke="#087265" stroke-width="3" points="${points.map(([a,b]) => `${a},${b}`).join(" ")}"/>
      ${points.map(([a,b]) => `<circle cx="${a}" cy="${b}" r="3" fill="#087265"/>`).join("")}
      <text x="234" y="248" text-anchor="middle" font-size="13">Mean predicted risk</text>
      <text x="8" y="16" font-size="13">Observed</text></svg>`;
  }
  calibration();

  const labels = {
    maximum_f1: "Maximum validation F1",
    previous_rule: "Precision-focused cutoff",
    recall_95: "95% validation recall",
    recall_99: "99% validation recall",
    recall_995_buffered: "99.5% validation recall",
    recall_100_validation: "100% validation recall",
    flag_all: "Flag all loans",
  };
  const chooser = byId("policy-choice");
  const rows = new Map(data.policies.map(row => [row.rule, row]));
  chooser.innerHTML = [...rows.keys()].map(rule => `<option value="${rule}">${labels[rule]}</option>`).join("");
  chooser.value = data.activeRule;
  function showPolicy() {
    const row = rows.get(chooser.value);
    bars("policy-chart", [
      {name: "Precision", value: Number(row.precision), label: pct(row.precision, 1)},
      {name: "Recall", value: Number(row.recall), label: pct(row.recall, 1)},
      {name: "Default F1", value: Number(row.f1), label: decimal(row.f1)},
    ], 1);
    table("matrix", ["Actual outcome", "Pred. paid", "Pred. default"], [
      ["Fully paid", count(row.tn), count(row.fp)], ["Default", count(row.fn), count(row.tp)],
    ]);
    byId("baseline-note").textContent =
      `This rule flags ${pct(row.flagged_fraction)} of loans (accuracy ${pct(row.accuracy)}). The always-paid baseline has ${pct(data.baseline.accuracy)} accuracy and catches zero defaults.`;
  }
  chooser.addEventListener("change", showPolicy);
  showPolicy();

  byId("verification-note").textContent =
    `The local reproduction passed ${data.checks.passed} of ${data.checks.total} checks. Refitting the two XGBoost members exactly reproduced the saved validation and test scores.`;
  const [base, extension] = data.extension2018;
  const [expanded, xgb] = data.benchmarks.xgboost2018;
  const [tuningRef, tuning] = data.benchmarks.tuning;
  const [, prep] = data.benchmarks.preprocessing;
  const [, splitRef] = data.benchmarks.split;
  const [ordinal] = data.ensembleHistory;
  const outcomes = [
    `On the reused 2018 cohort, expanded grade features improved average precision from ${decimal(base.pr_auc)} to ${decimal(extension.pr_auc)}. The XGBoost benchmark moved default F1 from ${decimal(expanded.f1, 4)} to ${decimal(xgb.f1, 4)}, with a paired interval that included zero.`,
    `On the frozen 60/20/20 split, scoped tuning and the calibrated preprocessing blend yielded validation F1 of ${decimal(tuning.f1, 5)} and ${decimal(prep.f1, 5)}, respectively, against a reference of ${decimal(tuningRef.f1, 5)}. The reference stayed ahead of both alternatives on validation F1.`,
    `On that same test cohort, default F1 was ${decimal(splitRef.f1, 5)} for the reference XGBoost, ${decimal(ordinal.f1, 5)} for the ordinal-subgrade model and ${decimal(ensemble.f1, 5)} for the final ensemble. The paired F1 interval for the last change included zero.`,
  ];
  byId("development").innerHTML = outcomes.map(copy => `<p>${escape(copy)}</p>`).join("");
})();
