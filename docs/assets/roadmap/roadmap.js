// <molcrafts-roadmap src="roadmap.json"> draws the map of `molci roadmap render`.
// Add `full` for the search field and the list of the chosen chapter; `theme="dark|light"` fixes the colors.
const SVG = "http://www.w3.org/2000/svg";
const make = (tag, attrs = {}, ...kids) => {
  const node = ["svg", "g", "circle", "text", "path"].includes(tag) ? document.createElementNS(SVG, tag) : document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) key.startsWith("on") ? node.addEventListener(key.slice(2), value) : node.setAttribute(key, value);
  node.append(...kids);
  return node;
};
const CSS = `
:host{display:block;container-type:inline-size;--bg:#F5F7FB;--deep:#E4EAF7;--ink:var(--brand);--soft:#41527F;--line:#8595BF;--d0:var(--brand);--d1:#6E97F0;--d2:#EB5E30;
background:var(--bg);color:var(--ink);font:500 16px/1.5 "Red Hat Display","Segoe UI",system-ui,sans-serif}
:host([data-dark]){--bg:var(--brand);--deep:color-mix(in srgb,var(--brand),#000 26%);--ink:#F5F7FB;--soft:#C9D6F7;--line:#8FA5DD;--d0:#FFF;--d1:#7FA8FF;--d2:#FF8A66}
*{box-sizing:border-box;min-width:0}
.top,.list{padding:clamp(20px,4cqw,56px) clamp(16px,5cqw,72px)}
.top{display:flex;flex-wrap:wrap;align-items:center;gap:28px 48px;max-width:1360px;margin:auto}
.say{flex:1 1 320px;display:grid;gap:20px}.map{flex:1.3 1 460px;max-width:760px;margin:auto}
@container(max-width:560px){.say,.map{flex-basis:100%}}
h2{margin:0;font-size:clamp(28px,5cqw,54px);line-height:1.06;font-weight:800;letter-spacing:-.02em}
h3{margin:0;font-size:28px;line-height:1.15;font-weight:800}p{margin:0}
.row{display:flex;flex-wrap:wrap;gap:8px}
button{display:inline-flex;align-items:center;gap:8px;min-height:44px;padding:0 16px;border:1.5px solid var(--line);border-radius:22px;background:none;color:inherit;font:inherit;font-size:15px;cursor:pointer}
.chapters button{border-color:transparent;font-weight:700}button[aria-pressed=true]{background:var(--ink);color:var(--bg);border-color:var(--ink)}
button:focus-visible,input:focus-visible{outline:3px solid var(--d2);outline-offset:2px}
input{width:100%;max-width:380px;height:48px;padding:0 18px;border:1.5px solid var(--line);border-radius:24px;background:var(--deep);color:inherit;font:inherit}input::placeholder{color:var(--soft);opacity:1}
svg{display:block;width:100%;height:auto}button svg,h4 svg{width:14px;height:14px;flex:none}text{fill:var(--soft);font-size:15.5px}text.on{fill:var(--ink);font-weight:800}
circle{stroke-width:1.7}.l0{fill:var(--d0);stroke:var(--d0)}.l1{fill:var(--d1);stroke:var(--d1)}.l2{fill:var(--d2);stroke:var(--d2)}.l3{fill:transparent;stroke:var(--line)}
.map circle{cursor:pointer;transition:opacity .25s}.off{opacity:.13}.logo{fill:var(--ink)}
.info{min-height:52px;text-align:center}.info b{display:block;font-size:17px}.info span{color:var(--soft);font-size:15px}
.list{background:var(--deep);display:grid;gap:24px}.list>*{width:100%;max-width:1216px;margin-inline:auto}
.group{display:grid;gap:10px}h4{display:flex;align-items:center;gap:10px;margin:0;font-size:16px}.names span{padding:6px 14px;border-radius:18px;background:var(--bg);font-size:15px}
@media(prefers-reduced-motion:reduce){.map circle{transition:none}}`;
const dot = (level) => make("svg", { viewBox: "0 0 14 14", "aria-hidden": "true" }, make("circle", { cx: 7, cy: 7, r: 5.5, class: `l${level}` }));

class Roadmap extends HTMLElement {
  async connectedCallback() {
    if (this.shadowRoot) return;
    const root = this.attachShadow({ mode: "open" });
    try {
      const answer = await fetch(new URL(this.getAttribute("src") ?? "roadmap.json", document.baseURI));
      if (!answer.ok) throw new Error(`HTTP ${answer.status}`);
      this.data = await answer.json();
    } catch (error) {
      root.append(make("p", {}, `The roadmap could not be loaded (${error.message}).`));
      return;
    }
    this.chosen = 0;
    this.only = -1;
    this.query = "";
    this.style.setProperty("--brand", this.data.color);
    const media = matchMedia("(prefers-color-scheme: dark)");
    // Zensical and Material name their dark scheme on the body, other pages use data-theme on the root.
    const theme = () => {
      const named = this.getAttribute("theme") ?? document.documentElement.dataset.theme ?? document.body.dataset.mdColorScheme;
      this.toggleAttribute("data-dark", named ? /dark|slate/.test(named) : media.matches);
    };
    theme();
    media.addEventListener("change", theme);
    this.watch = new MutationObserver(theme);
    for (const node of [document.documentElement, document.body]) this.watch.observe(node, { attributes: true, attributeFilter: ["data-theme", "data-md-color-scheme"] });
    root.append(make("style", {}, CSS), ...this.build());
    this.update();
  }

  build() {
    const { data } = this;
    const all = data.chapters.flatMap((chapter) => chapter.items);
    const count = data.labels.map((_, level) => all.filter((item) => item.level === level).length);
    this.total = all.length;
    this.keys = data.labels.map((label, level) => make("button", { type: "button", onclick: () => this.set({ only: this.only === level ? -1 : level }) }, dot(level), label, make("b", {}, count[level])));
    this.info = make("div", { class: "info", "aria-live": "polite" });
    this.tabs = data.chapters.map((chapter, i) => make("button", { type: "button", onclick: () => this.set({ chosen: i }) }, chapter.name));
    this.detail = make("div", { style: "display:grid;gap:24px" });
    const say = make("div", { class: "say" }, make("h2", {}, `${count[0]} of ${all.length} capabilities are done on ${data.labels[0]}`), make("div", { class: "row" }, ...this.keys));
    const full = this.hasAttribute("full");
    if (full) say.append(make("input", { type: "search", placeholder: "Find a capability", "aria-label": "Find a capability", oninput: (event) => this.set({ query: event.target.value.trim().toLowerCase() }) }));
    const parts = [make("div", { class: "top" }, say, make("div", { class: "map" }, this.draw(), this.info))];
    if (full) parts.push(make("div", { class: "list" }, make("div", { class: "row chapters" }, ...this.tabs), this.detail));
    return parts;
  }

  draw() {
    const { chapters, symbol } = this.data;
    const step = 17;
    const turn = (2 * Math.PI) / chapters.length;
    this.dots = [];
    this.names = [];
    const map = make("svg", { viewBox: "-400 -350 800 700", role: "img", "aria-label": "One petal per chapter, one dot per capability" });
    chapters.forEach((chapter, i) => {
      const middle = turn * i - Math.PI / 2;
      let radius = Math.max(100, 8 * chapters.length);
      for (let from = 0; from < chapter.items.length; radius += step) {
        const ring = chapter.items.slice(from, from + Math.floor((radius * (turn - Math.PI / 30)) / step) + 1);
        ring.forEach((item, j) => {
          const angle = middle + ((j - (ring.length - 1) / 2) * step) / radius;
          const node = make("circle", { cx: radius * Math.cos(angle), cy: radius * Math.sin(angle), r: 6, class: `l${item.level}`, onpointerenter: () => this.tell(item), onpointerleave: () => this.tell(), onclick: () => this.set({ chosen: i }) });
          this.dots.push([node, item]);
          map.append(node);
        });
        from += ring.length;
      }
      const [x, y] = [Math.cos(middle), Math.sin(middle)];
      const name = make("text", { x: (radius + 6) * x, y: (radius + 6) * y + (y > 0.5 ? 14 : y < -0.5 ? -4 : 5), "text-anchor": x > 0.2 ? "start" : x < -0.2 ? "end" : "middle" }, chapter.name);
      this.names.push(name);
      map.append(name);
    });
    if (symbol) {
      const [x, y, w, h] = symbol.box;
      map.append(make("g", { class: "logo", transform: `scale(${115 / Math.max(w, h)}) translate(${-x - w / 2},${-y - h / 2})` }, ...symbol.paths.map((d) => make("path", { d }))));
    }
    return map;
  }

  shows(item) {
    return (this.only < 0 || item.level === this.only) && (!this.query || item.name.toLowerCase().includes(this.query));
  }

  tell(item) {
    const found = this.dots.filter(([, other]) => this.shows(other)).length;
    const filtered = this.only >= 0 || this.query;
    this.info.replaceChildren(
      make("b", {}, item ? item.name : filtered ? `${found} of ${this.total} shown` : "Point at a dot to name it"),
      make("span", {}, item ? `${this.data.labels[item.level]}${item.section ? `, ${item.section}` : ""}` : "Finished work sits at the centre."),
    );
  }

  set(change) {
    Object.assign(this, change);
    this.update();
  }

  update() {
    const chapter = this.data.chapters[this.chosen];
    this.dots.forEach(([node, item]) => node.classList.toggle("off", !this.shows(item)));
    this.names.forEach((node, i) => node.classList.toggle("on", i === this.chosen));
    this.keys.forEach((node, i) => node.setAttribute("aria-pressed", i === this.only));
    this.tabs.forEach((node, i) => node.setAttribute("aria-pressed", i === this.chosen));
    const items = chapter.items.filter((item) => this.shows(item));
    const groups = this.data.labels.map((label, level) => [label, level, items.filter((item) => item.level === level)]).filter(([, , group]) => group.length);
    this.detail.replaceChildren(
      make("h3", {}, `${chapter.name}: ${chapter.items.filter((item) => item.level === 0).length} of ${chapter.items.length} done`),
      ...groups.map(([label, level, group]) => make("div", { class: "group" }, make("h4", {}, dot(level), `${label} (${group.length})`), make("div", { class: "row names" }, ...group.map((item) => make("span", {}, item.name))))),
    );
    if (!groups.length) this.detail.append(make("p", {}, "Nothing in this chapter matches."));
    this.tell();
  }

  disconnectedCallback() {
    this.watch?.disconnect();
  }
}
customElements.define("molcrafts-roadmap", Roadmap);
