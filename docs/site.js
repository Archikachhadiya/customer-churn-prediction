import { Forest, monthlyBill, offerProfit } from "./forest.js";

const $ = (id) => document.getElementById(id);
const pct = (x) => `${Math.round(x * 100)}%`;
const usd = (x) => `$${Math.round(Math.abs(x))}`;
const COLORS = { stayed: "#9dc8f7", left: "#f47230" };
const ADD_ONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"];
const LABELS = {
  tenure: "Time as a customer", MonthlyCharges: "Monthly bill", gender: "Gender", SeniorCitizen: "Senior citizen",
  Partner: "Partner", Dependents: "Dependents", PhoneService: "Phone service", MultipleLines: "Phone lines",
  InternetService: "Internet type", OnlineSecurity: "Online security", OnlineBackup: "Online backup",
  DeviceProtection: "Device protection", TechSupport: "Tech support", StreamingTV: "Streaming TV",
  StreamingMovies: "Streaming movies", Contract: "Contract", PaperlessBilling: "Paperless billing", PaymentMethod: "Payment method",
};
const PRESETS = {
  new: { tenure: 2, Contract: "Month-to-month", InternetService: "Fiber optic", phone: "one", PaymentMethod: "Electronic check", gender: "Female", on: ["StreamingTV", "PaperlessBilling"] },
  middle: { tenure: 18, Contract: "Month-to-month", InternetService: "DSL", phone: "one", PaymentMethod: "Credit card (automatic)", gender: "Male", on: ["OnlineBackup", "TechSupport", "PaperlessBilling", "Partner"] },
  loyal: { tenure: 60, Contract: "Two year", InternetService: "Fiber optic", phone: "many", PaymentMethod: "Bank transfer (automatic)", gender: "Female", on: ["OnlineSecurity", "TechSupport", "DeviceProtection", "StreamingTV", "Partner", "Dependents"] },
};
const form = $("form");

/* ---------- The field of customers ---------- */
function drawField(customers) {
  const canvas = $("field");
  const tip = $("tip");
  const n = customers.length;
  let geo;
  function draw() {
    const width = canvas.parentElement.clientWidth;
    const rows = width < 600 ? 40 : 20;
    const cols = Math.ceil(n / rows);
    const step = width / cols;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = width * ratio;
    canvas.height = rows * step * ratio;
    canvas.style.height = `${rows * step}px`;
    const c = canvas.getContext("2d");
    c.scale(ratio, ratio);
    customers.forEach(([, left], i) => {
      c.fillStyle = left ? COLORS.left : COLORS.stayed;
      c.beginPath();
      c.arc((Math.floor(i / rows) + 0.5) * step, rows * step - ((i % rows) + 0.5) * step, step * 0.39, 0, 7);
      c.fill();
    });
    geo = { rows, step };
  }
  draw();
  new ResizeObserver(draw).observe(canvas.parentElement);
  canvas.addEventListener("pointermove", (e) => {
    const { rows, step } = geo;
    const col = Math.floor(e.offsetX / step);
    const row = rows - 1 - Math.floor(e.offsetY / step);
    const hit = customers[col * rows + row];
    tip.hidden = !hit;
    if (!hit) return;
    tip.textContent = `Predicted ${pct(hit[0])}, ${hit[1] ? "left" : "stayed"}`;
    tip.style.left = `${Math.min(Math.max((col + 0.5) * step, 80), canvas.clientWidth - 80)}px`;
    tip.style.top = `${(rows - row - 1) * step}px`;
  });
  canvas.addEventListener("pointerleave", () => { tip.hidden = true; });

  const fifth = Math.floor(n / 5);
  const rate = (group) => pct(group.filter((c) => c[1]).length / group.length);
  const low = rate(customers.slice(0, fifth));
  const high = rate(customers.slice(-fifth));
  $("field-caption").textContent = `Among the fifth of customers the model rated safest, ${low} left. Among the fifth it rated riskiest, ${high} did.`;
  canvas.setAttribute("aria-label", `${n} customers ordered by predicted risk. ${low} of the safest fifth left, compared with ${high} of the riskiest fifth.`);
}

/* ---------- Results ---------- */
function drawOdds(rows) {
  const at = (v) => (Math.log(v / 0.15) / Math.log(3.2 / 0.15)) * 100;
  const ticks = [0.25, 0.5, 1, 2];
  const grid = ticks.map((t) => `<i class="${t === 1 ? "one" : ""}" style="left:${at(t)}%"></i>`).join("");
  $("odds").innerHTML = rows.map((r) => {
    const color = r.ci_low > 1 ? "var(--orange)" : r.ci_high < 1 ? "var(--blue)" : "var(--grey)";
    return `<div class="odd" title="${r.factor}: ${r.odds_ratio.toFixed(2)} (95% CI ${r.ci_low.toFixed(2)} to ${r.ci_high.toFixed(2)})"><span>${r.factor}</span>
      <div class="lane">${grid}<div class="ci" style="left:${at(r.ci_low)}%;width:${at(r.ci_high) - at(r.ci_low)}%;background:${color}"></div>
      <div class="pt" style="left:${at(r.odds_ratio)}%;background:${color}"></div></div><b>${r.odds_ratio.toFixed(2)}</b></div>`;
  }).join("") + `<div class="odd axis"><span></span><div class="lane">${ticks.map((t) => `<span style="left:${at(t)}%">${t}</span>`).join("")}</div></div>`;
}

function drawCalibration(points) {
  const w = Math.min($("calibration").clientWidth, 600);
  const [h, l, b] = [Math.max(300, w * 0.75), 44, 46];
  const x = (v) => l + (v / 0.8) * (w - l - 10);
  const y = (v) => h - b - (v / 0.8) * (h - b - 10);
  const ticks = [0, 0.2, 0.4, 0.6, 0.8];
  $("calibration").innerHTML = `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Actual churn closely follows predicted churn in all ten groups">
    ${ticks.map((t) => `<line x1="${l}" x2="${w - 10}" y1="${y(t)}" y2="${y(t)}" stroke="#dbe3ec"/><text x="${l - 8}" y="${y(t) + 5}" text-anchor="end">${pct(t)}</text><text x="${x(t)}" y="${h - b + 20}" text-anchor="middle">${pct(t)}</text>`).join("")}
    <line x1="${x(0)}" y1="${y(0)}" x2="${x(0.8)}" y2="${y(0.8)}" stroke="#56657a" stroke-width="1.5" stroke-dasharray="6 4"/>
    <text x="${x(0.52)}" y="${y(0.41)}">Perfect match</text>
    <text x="${l}" y="${h - 4}">Predicted chance, against the share who left</text>
    <polyline points="${points.map((p) => `${x(p.predicted)},${y(p.observed)}`).join(" ")}" fill="none" stroke="#257de0" stroke-width="2"/>
    ${points.map((p) => `<circle cx="${x(p.predicted)}" cy="${y(p.observed)}" r="6" fill="#257de0" stroke="#fff" stroke-width="2"><title>Predicted ${pct(p.predicted)}, actual ${pct(p.observed)} (${p.n} customers)</title></circle>`).join("")}</svg>`;
}

function fillModels(site) {
  $("models").innerHTML = site.models.map((m) => `<tr class="${m.model === site.metrics.selected_model ? "chosen" : ""}"><th scope="row">${m.model}${m.model === site.metrics.selected_model ? " (used here)" : ""}</th><td>${m.roc_auc.toFixed(3)}</td><td>${m.log_loss.toFixed(3)}</td></tr>`).join("");
}

/* ---------- The form ---------- */
function buildForm() {
  for (const box of document.querySelectorAll(".seg")) {
    box.innerHTML = box.dataset.options.split("|").map((o) => {
      const [value, label] = o.split(":");
      return `<label><input type="radio" name="${box.dataset.name}" value="${value}"><span>${label}</span></label>`;
    }).join("");
  }
  for (const box of document.querySelectorAll(".checks")) {
    box.innerHTML = box.dataset.checks.split("|").map((o) => {
      const [name, label] = o.split(":");
      return `<label><input type="checkbox" name="${name}">${label}</label>`;
    }).join("");
  }
}

function applyPreset({ on, ...values }) {
  for (const [name, value] of Object.entries(values)) form.elements[name].value = value;
  for (const box of form.querySelectorAll("[type=checkbox]")) box.checked = on.includes(box.name);
}

function readCustomer(bill) {
  const f = form.elements;
  const yes = (name) => (f[name].checked ? "Yes" : "No");
  const c = { tenure: Number(f.tenure.value) };
  for (const name of ["gender", "InternetService", "Contract", "PaymentMethod"]) c[name] = f[name].value;
  for (const name of ["SeniorCitizen", "Partner", "Dependents", "PaperlessBilling"]) c[name] = yes(name);
  for (const name of ADD_ONS) c[name] = c.InternetService === "No" ? "No internet service" : yes(name);
  c.PhoneService = f.phone.value === "none" ? "No" : "Yes";
  c.MultipleLines = { none: "No phone service", one: "No", many: "Yes" }[f.phone.value];
  c.MonthlyCharges = monthlyBill(c, bill);
  return c;
}

const duration = (m) => {
  const plural = (n, unit) => `${n} ${unit}${n === 1 ? "" : "s"}`;
  if (m === 0) return "Just joined";
  if (m < 12) return plural(m, "month");
  return plural(Math.floor(m / 12), "year") + (m % 12 ? ` ${plural(m % 12, "month")}` : "");
};

function update(site, forest) {
  // Phone-only customers have no add-ons, and everyone buys at least one service.
  const f = form.elements;
  const noNet = f.InternetService.value === "No";
  $("addons").disabled = noNet;
  form.querySelector('[name=phone][value=none]').disabled = noNet;
  if (noNet && f.phone.value === "none") f.phone.value = "one";

  const customer = readCustomer(site.bill);
  const p = forest.predict(customer);
  $("tenure-out").textContent = duration(customer.tenure);
  $("risk").textContent = pct(p);
  const below = site.customers.filter((c) => c[0] < p).length / site.customers.length;
  $("pin").style.left = `${below * 100}%`;
  $("rank").textContent = `Riskier than ${pct(below)} of the unseen customers above.`;

  const drivers = forest.explain(customer, site.background, site.features).slice(0, 5);
  const max = Math.max(0.05, ...drivers.map((d) => Math.abs(d[1])));
  $("drivers").innerHTML = drivers.map(([name, v]) => {
    const points = Math.round(v * 100);
    const text = points === 0 ? "0" : `${v > 0 ? "+" : "−"}${Math.abs(points)}`;
    return `<div class="driver"><span>${LABELS[name]}</span><div class="track"><div class="bar ${v > 0 ? "up" : "down"}" style="width:${(Math.abs(v) / max) * 38}%"><b>${text}</b></div></div></div>`;
  }).join("");

  const a = { offer_cost: Number($("cost").value), save_rate: $("save").value / 100, months_kept: Number($("months").value) };
  $("cost-out").textContent = usd(a.offer_cost);
  $("save-out").textContent = pct(a.save_rate);
  $("months-out").textContent = a.months_kept;
  const profit = offerProfit(p, customer.MonthlyCharges, a);
  $("verdict").textContent = profit > 0 ? "Worth making an offer" : "Not worth an offer";
  $("offer-why").textContent = `Their bill is about ${usd(customer.MonthlyCharges)} a month. A ${usd(a.offer_cost)} offer would be expected to ${profit > 0 ? "earn" : "lose"} ${usd(profit)} after its cost.`;
}

/* ---------- Start ---------- */
async function get(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response;
}

try {
  const [site, buffer] = await Promise.all([
    get("data/site.json").then((r) => r.json()),
    get("data/forest.bin").then((r) => r.arrayBuffer()),
  ]);
  const forest = new Forest(site.forest, buffer);
  drawField(site.customers);
  drawOdds(site.odds_ratios);
  new ResizeObserver(() => drawCalibration(site.calibration)).observe($("calibration"));
  fillModels(site);
  const share = 100 / site.customers.length;
  $("strip").style.background = `linear-gradient(90deg, ${site.customers.map((c, i) => `${c[1] ? COLORS.left : COLORS.stayed} ${i * share}% ${(i + 1) * share}%`).join(",")})`;
  buildForm();
  applyPreset(PRESETS.new);
  const refresh = () => update(site, forest);
  refresh();
  $("try").addEventListener("input", refresh);
  for (const button of document.querySelectorAll("[data-preset]")) {
    button.addEventListener("click", () => { applyPreset(PRESETS[button.dataset.preset]); refresh(); });
  }
} catch (error) {
  console.error(error);
  $("field-caption").textContent = "The model could not be loaded. Please refresh the page to try again.";
}
