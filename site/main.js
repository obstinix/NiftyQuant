// Draws the page from data.json, which build_data.py generates from the notebook's result files.

const get = (id) => document.getElementById(id);

function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  Object.assign(node, props);
  node.append(...children);
  return node;
}

function s(tag, props = {}, ...children) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(props)) node.setAttribute(name, value);
  node.append(...children);
  return node;
}

const signed = (value, digits = 1) => `${value < 0 ? "−" : "+"}${Math.abs(value).toFixed(digits)}%`;
const words = { LinearRegression: "Linear regression", Ridge: "Ridge", ElasticNet: "Elastic net", RandomForest: "Random forest", HistGradientBoosting: "Gradient boosting" };

function drawError({ test, finalModel }) {
  const reference = test.find((row) => row.model === "zero").rmse;
  const extra = (row) => 100 * (row.rmse / reference - 1);
  const learned = test.filter((row) => row.model in words).sort((a, b) => a.rmse - b.rmse);
  const largest = Math.max(...learned.map(extra));
  const chosen = learned.find((row) => row.model === finalModel);
  const persistence = test.find((row) => row.model === "persistence");
  return h(
    "div",
    {},
    h("div", { className: "bars" }, ...learned.map((row) => {
      const bar = h("i");
      bar.style.width = `${(100 * extra(row)) / largest}%`;
      return h("div", { className: row.model === finalModel ? "chosen" : "" }, h("span", {}, words[row.model] + (row.model === finalModel ? ", chosen" : "")), h("span", { className: "track" }, bar), h("span", { className: "number" }, signed(extra(row), 2)));
    })),
    h("p", { className: "note" }, `Assuming that last week's return simply repeats is ${extra(persistence).toFixed(0)}% worse. The chosen model also gets the direction right only ${(100 * chosen.direction).toFixed(1)}% of the time, less than a coin toss. It was chosen for its ranking, not for this.`),
  );
}

function columns(entries, { label, format, className = () => "" }) {
  const width = innerWidth < 640 ? 440 : 640; // keeps the labels readable on phones
  const height = 200;
  const low = Math.min(0, ...entries.map((e) => e.value));
  const high = Math.max(0, ...entries.map((e) => e.value));
  const y = (value) => 24 + ((high - value) / (high - low)) * (height - 48);
  const step = width / entries.length;
  return h("figure", {}, s(
    "svg",
    { viewBox: `0 0 ${width} ${height + 24}`, role: "img", "aria-label": `${label}: ${entries.map((e) => `${e.name} ${format(e.value)}`).join(", ")}` },
    ...entries.flatMap(({ name, value }, i) => {
      const x = i * step + step / 2;
      const top = Math.min(y(value), y(0));
      return [
        s("rect", { class: `column ${className(i)}`, x: x - step * 0.36, width: step * 0.72, y: top, height: Math.max(Math.abs(y(value) - y(0)), 1) }),
        s("text", { x, y: value >= 0 ? top - 6 : y(value) + 16, "text-anchor": "middle", class: "strong" }, format(value)),
        s("text", { x, y: height + 20, "text-anchor": "middle" }, name),
      ];
    }),
    s("line", { class: "zero", x1: 0, x2: width, y1: y(0), y2: y(0) }),
  ));
}

const portfolios = {
  long_short_net: { name: "Buy top fifth, bet against bottom fifth", short: "Top minus bottom", color: "var(--blue)" },
  long_only_net: { name: "Buy top fifth", short: "Top fifth", color: "var(--orange)" },
  ew_buy_hold: { name: "Hold all 150 equally", short: "Hold all", color: "var(--aqua)" },
};

function drawCurves(title, { start, dates, curves }, [low, high]) {
  const width = 480;
  const height = 300;
  const left = 34;
  const all = [start, ...dates];
  const x = (i) => left + (i / dates.length) * (width - left);
  const y = (value) => 10 + ((high - value) / (high - low)) * (height - 40);
  const values = Object.fromEntries(Object.keys(portfolios).map((name) => [name, [1, ...curves[name]]]));
  const ticks = [];
  for (let tick = Math.ceil(low * 2) / 2; tick <= high; tick += 0.5) ticks.push(tick);
  const years = [...new Set(all.map((date) => date.slice(0, 4)))].map((year) => [year, all.findIndex((date) => date.startsWith(year))]);
  const cursor = s("line", { class: "cursor", y1: 10, y2: height - 30 });
  const reading = h("p", { className: "reading" });
  const read = (i) => {
    reading.textContent = `${new Date(all[i]).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" })}: ${Object.entries(portfolios).map(([name, { short }]) => `${short} ${values[name][i].toFixed(2)}`).join(", ")}`;
    cursor.setAttribute("x1", x(i));
    cursor.setAttribute("x2", x(i));
  };
  const svg = s(
    "svg",
    { viewBox: `0 0 ${width} ${height}`, role: "img", tabindex: 0, "aria-label": `${title}. Final values: ${Object.entries(portfolios).map(([name, p]) => `${p.name} ${values[name].at(-1).toFixed(2)}`).join(", ")}. Use the left and right arrow keys to read values.` },
    ...ticks.flatMap((tick) => [s("line", { class: tick === 1 ? "zero" : "grid", x1: left, x2: width, y1: y(tick), y2: y(tick) }), s("text", { x: left - 6, y: y(tick) + 4, "text-anchor": "end" }, tick.toFixed(1))]),
    ...years.map(([year, i]) => s("text", { x: x(i), y: height - 6 }, year)),
    ...Object.entries(portfolios).map(([name, { color }]) => s("path", { class: "line", style: `stroke:${color}`, d: values[name].map((value, i) => `${i ? "L" : "M"}${x(i).toFixed(1)} ${y(value).toFixed(1)}`).join("") })),
    cursor,
  );
  let at = dates.length;
  const move = (i) => {
    at = Math.min(Math.max(i, 0), dates.length);
    cursor.style.visibility = "visible";
    read(at);
  };
  const leave = () => {
    cursor.style.visibility = "hidden";
    read(at = dates.length);
  };
  svg.addEventListener("pointermove", (event) => {
    const box = svg.getBoundingClientRect();
    move(Math.round((((event.clientX - box.left) / box.width) * width - left) / (width - left) * dates.length));
  });
  svg.addEventListener("pointerleave", leave);
  svg.addEventListener("blur", leave);
  svg.addEventListener("keydown", (event) => {
    const by = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (by) {
      event.preventDefault();
      move(at + by);
    }
  });
  read(at);
  return h("figure", {}, h("figcaption", {}, title), svg, reading);
}

function drawSummary(summary) {
  const find = (portfolio, period) => summary.find((entry) => entry.portfolio === portfolio && entry.period === period);
  const cell = (value) => h("td", {}, signed(100 * value));
  const head = ["After costs", "Return 2015–17", "Worst fall 2015–17", "Return 2018–20", "Worst fall 2018–20"];
  const box = h("div", { className: "scroll", tabIndex: 0 }, h(
    "table",
    {},
    h("thead", {}, h("tr", {}, ...head.map((text) => h("th", { scope: "col" }, text)))),
    h("tbody", {}, ...Object.entries(portfolios).map(([name, p]) => h("tr", {}, h("th", { scope: "row" }, p.name), ...["validation", "test"].flatMap((period) => [cell(find(name, period).total), cell(find(name, period).drawdown)])))),
  ));
  box.setAttribute("role", "group");
  box.setAttribute("aria-label", "Backtest summary");
  return box;
}

try {
  const response = await fetch("data.json");
  if (!response.ok) throw new Error(`data.json: HTTP ${response.status}`);
  const data = await response.json();
  get("error").replaceChildren(drawError(data));
  const drawColumns = () => {
    get("ranking").replaceChildren(
      columns(data.ranking.map(({ year, ic }) => ({ name: year, value: ic })), { label: "Rank agreement per year", format: (v) => v.toFixed(3), className: (i) => (data.ranking[i].test ? "" : "learned") }),
      h("p", { className: "note" }, "Grey years were used to choose the model. Blue years are the test. 2020 ends in June."),
    );
    get("deciles").replaceChildren(
      columns(data.deciles.map((mean, i) => ({ name: i === 0 ? "Lowest" : i === 9 ? "Highest" : String(i + 1), value: 100 * mean })), { label: "Average five-day return in percent, by predicted rank", format: (v) => signed(v, 2).slice(0, -1) }),
      h("p", { className: "note" }, "Average return over the next five days in percent, for ten equal groups of stocks from the lowest to the highest predicted return."),
    );
  };
  drawColumns();
  matchMedia("(max-width: 639px)").addEventListener("change", drawColumns);
  const values = Object.values(data.backtest).flatMap(({ curves }) => Object.values(curves).flat());
  const range = [Math.min(...values) - 0.05, Math.max(...values) + 0.05];
  get("legend").append(...Object.values(portfolios).map(({ name, color }) => {
    const entry = h("span", {}, name);
    entry.style.setProperty("--color", color);
    return entry;
  }));
  get("backtest").append(drawCurves("2015 to 2017, used to compare models", data.backtest.validation, range), drawCurves("2018 to June 2020, test", data.backtest.test, range));
  get("summary").append(drawSummary(data.summary));
} catch (error) {
  console.error(error);
  get("error").replaceChildren(h("p", {}, "The results could not be loaded. Reload the page, or read the same numbers in the README on GitHub."));
}
