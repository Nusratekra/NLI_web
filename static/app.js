// Using @gradio/client means ZeroGPU quota is charged to the logged-in user
import { Client } from "https://cdn.jsdelivr.net/npm/@gradio/client/dist/index.min.js";

const $ = (id) => document.getElementById(id);
let script = "Bangla";
let busy = false;
let client;

async function call(name, payload) {
  client ??= await Client.connect(window.location.origin);
  const res = await client.predict("/" + name, payload);
  return res.data[0];
}

// textContent is used, so user input is never executed as HTML
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function colorFor(label) {
  const l = label.toLowerCase();
  if (l.includes("entail")) return "var(--entail)";
  if (l.includes("contra")) return "var(--contra)";
  return "var(--neutral)";
}

function showCompare({ script, results }) {
  $("cmpTitle").textContent = `Comparison of 5 models (${script})`;

  const ok = results.filter((r) => !r.error);
  const counts = {};
  ok.forEach((r) => (counts[r.label] = (counts[r.label] || 0) + 1));
  const top = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
  $("agree").replaceChildren();
  if (top) {
    const b = el("b", "", top[0]);
    b.style.color = colorFor(top[0]);
    $("agree").append(`${top[1]} of ${ok.length} models say: `, b);
  }

  $("grid").replaceChildren(...results.map((r) => {
    const card = el("div", r.main ? "card main" : "card");
    const name = el("div", "cname", r.name);
    if (r.main) name.append(el("span", "badge", "Main"));
    card.append(name);
    if (r.error) {
      card.append(el("div", "err", r.error));
      return card;
    }
    const label = el("div", "clabel", r.label);
    label.style.color = colorFor(r.label);
    card.append(label);
    for (const [k, v] of Object.entries(r.probs)) {
      const bar = el("div", "bar");
      const track = el("div", "track");
      const fill = el("div", "fill");
      fill.style.width = `${v * 100}%`;
      fill.style.background = colorFor(k);
      track.append(fill);
      bar.append(el("span", "", k), track, el("span", "", `${(v * 100).toFixed(1)}%`));
      card.append(bar);
    }
    return card;
  }));
  $("cmp").hidden = false;
}

function showExplain({ model, label, tokens }) {
  $("expTitle").textContent = `${model} (Main): how much each token influenced the prediction`;
  const max = Math.max(...tokens.map((t) => Math.abs(t.v)), 1e-9);
  const box = $("tokens");
  box.replaceChildren();

  for (const [part, title] of [["premise", "Premise"], ["hypothesis", "Hypothesis"]]) {
    const items = tokens.filter((t) => t.part === part);
    if (!items.length) continue;
    const chips = el("div", "tokens");
    for (const t of items) {
      const a = Math.min(Math.abs(t.v) / max, 1) * 0.75;
      const chip = el("span", "tok", t.t);
      chip.style.background = `rgba(var(${t.v >= 0 ? "--pos" : "--neg"}),${a})`;
      if (a > 0.5) chip.style.color = "#fff";
      // No hover on phones, so the value is shown directly
      chip.append(el("small", "", t.v.toFixed(3)));
      chips.append(chip);
    }
    box.append(el("div", "sectitle", title), chips);
  }

  const legend = el("div", "legend");
  for (const [rgb, text] of [["--pos", "Supports"], ["--neg", "Against"]]) {
    const item = el("span");
    const sw = el("i", "sw");
    sw.style.background = `rgb(var(${rgb}))`;
    item.append(sw, `${text} "${label}"`);
    legend.append(item);
  }
  box.append(legend);
  $("exp").hidden = false;
}

function update(stage = "") {
  busy = stage !== "";
  $("go").disabled = busy || !$("h").value.trim();
  document.querySelectorAll(".seg button").forEach((b) => (b.disabled = busy));
  $("go").textContent = stage === "compare" ? "Running 5 models..."
    : stage === "explain" ? "Computing SHAP..." : "Analyze";
}

function clear() {
  $("cmp").hidden = $("exp").hidden = $("error").hidden = true;
}

document.querySelectorAll(".seg button").forEach((btn) => {
  btn.addEventListener("click", () => {
    script = btn.dataset.script;
    document.querySelectorAll(".seg button").forEach((b) => {
      b.classList.toggle("on", b === btn);
      b.setAttribute("aria-pressed", b === btn);
    });
    clear();
  });
});

$("h").addEventListener("input", () => { if (!busy) update(); });

$("form").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (busy || !$("h").value.trim()) return;
  clear();
  const payload = { script, premise: $("p").value, hypothesis: $("h").value };
  const withShap = $("shap").checked;
  try {
    update("compare");
    showCompare(await call("compare", payload));
    if (withShap) {
      update("explain");
      showExplain(await call("explain", payload));
    }
  } catch (err) {
    $("error").textContent = `Analysis failed: ${err.message || "server error"}`;
    $("error").hidden = false;
  } finally {
    update();
  }
});

update();
