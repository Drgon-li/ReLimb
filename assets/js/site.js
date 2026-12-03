/* ReLimb showcase: data-driven cards, the chunked film player, lazy video, lightbox. No external dependencies. */
(() => {
  "use strict";

  const V = (id) => `assets/video/${id}.mp4`;
  const P = (id) => `assets/poster/${id}.jpg`;
  const IMG = (f) => `assets/img/${f}`;
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduceMotion) document.body.classList.add("reduce");

  /* ------------------------------------------------------------------ data */
  // glyph spec per leg: {t:n} n = 1 wheel, 2 + steering, 3 + lower leg, 4 whole leg removed; "unp" unpowered; "limp"; {u:n} last n motors unpowered
  const DRIVE = "While driving, damage at t = 5 s";
  const START = "From the start";
  const SIM = [
    { id: "sim_fl_wheel", title: "Front-left wheel lost", g: { FL: { t: 1 } }, meta: `${DRIVE} · forward 0.3 m/s`, tags: ["driving"] },
    { id: "sim_fl_steer", title: "Front-left wheel and steering lost", g: { FL: { t: 2 } }, meta: `${DRIVE} · forward 0.3 m/s`, tags: ["driving"] },
    { id: "sim_fl_calf", title: "Front-left lower leg cut", g: { FL: { t: 3 } }, meta: `${DRIVE} · forward 0.3 m/s`, note: "Slowed down at the cut. The stump stays clear of the ground and the robot keeps going.", tags: ["driving"] },
    { id: "sim_fl_unpower", title: "Front-left leg unpowered", g: { FL: "unp" }, meta: `${DRIVE} · forward 0.3 m/s`, note: "No torque and no feedback from the leg's four motors.", tags: ["driving"] },
    { id: "sim_fl_limp", title: "Front-left leg goes limp", g: { FL: "limp" }, meta: `${DRIVE} · forward 0.3 m/s`, note: "Zero torque while the encoders keep reporting: no fault signal at all.", tags: ["driving"] },
    { id: "sim_rl_calf", title: "Rear-left lower leg cut", g: { RL: { t: 3 } }, meta: `${DRIVE} · forward 0.3 m/s`, tags: ["driving"] },
    { id: "sim_rl_leg", title: "Rear-left leg lost", g: { RL: { t: 4 } }, meta: `${DRIVE} · forward 0.3 m/s`, note: "Three legs left, all still rolling.", tags: ["driving"] },
    { id: "sim_all1", title: "All four wheels lost", g: { FL: { t: 1 }, FR: { t: 1 }, RL: { t: 1 }, RR: { t: 1 } }, meta: `${DRIVE} · forward 0.3 m/s`, note: "No wheels, no rolling: the same weights switch to stepping.", tags: ["driving", "multi", "step"] },
    { id: "sim_left2_step", title: "Both left legs without wheel and steering", g: { FL: { t: 2 }, RL: { t: 2 } }, meta: `${START} · forward 0.3 m/s`, note: "The two wheel-less legs step in rhythm while the right wheels roll.", tags: ["start", "multi", "step"] },
    { id: "sim_fl_born6", title: "Front-left leg, six kinds of damage", count: "6", meta: `${START} · forward 0.3 m/s`, note: "Wheel, wheel and steering, lower leg, whole leg, unpowered, limp.", tags: ["start"], wide: false },
    { id: "sim_mirror", title: "Trained side and untrained side", count: "2×2", meta: `${DRIVE} · forward 0.3 m/s`, note: "Left column: damage as trained. Right column: the mirror image, never seen in training.", tags: ["driving", "mirror"] },
    { id: "sim_fr_leg_cmd", title: "Right front leg lost, forward and backward", g: { FR: { t: 4 } }, meta: `${START} · forward or backward 0.3 m/s`, flag: "untrained side", tags: ["start", "mirror", "reverse"] },
    { id: "sim_two_born", title: "Two damaged legs", count: "6", meta: `${START} · six pairs drawn at random`, note: "Wheels, steering, lower legs or whole legs lost on two legs at once; forward and backward commands.", tags: ["start", "multi", "reverse"] },
    { id: "sim_two_mid", title: "Two damaged legs, mid-drive", count: "6", meta: `${DRIVE} · six pairs drawn at random`, note: "Parts of two legs lost, or two legs unpowered, while driving; forward and backward commands.", tags: ["driving", "multi", "reverse"] },
  ];
  const FILTERS = [
    ["all", "All"], ["driving", "While driving"], ["start", "From the start"], ["mirror", "Untrained side"],
    ["multi", "Two or more legs"], ["step", "Stepping"], ["reverse", "Backward"],
  ];
  const STILLS_SIM = [
    { src: "after_hero.jpg", w: 2148, h: 416, wide: true, cap: "Front-right lower leg cut at 5 s while driving at 0.3 m/s. The stump stays clear and the robot holds the command, on the side never trained." },
    { src: "after_lineup.jpg", w: 2148, h: 249, wide: true, cap: "One frozen policy, seven bodies: intact, wheel lost, lower leg cut on either side, leg unpowered, rear leg lost, all wheels lost." },
    { src: "after_grid.jpg", w: 2148, h: 785, wide: true, cap: "Eight kinds of damage, each one episode with its speed trace; ghosts show the last 1.5 s." },
    { src: "after_gait.jpg", w: 1035, h: 554, cap: "Both left legs without wheels: foot paths over one step cycle, red on the ground, green in the air." },
    { src: "after_mirror.jpg", w: 1035, h: 500, cap: "Trained side and untrained side, mirrored: 0.32 m/s after the cut on both." },
  ];
  const S2S_META = "Forward 0.3 m/s, damage at t = 5 s, backward from t = 11 s";
  const S2S = [
    { id: "s2s_fl_calf_mid", title: "Front-left lower leg lost", g: { FL: { t: 3 } }, meta: S2S_META },
    { id: "s2s_fr_calf_mid", title: "Front-right lower leg lost", g: { FR: { t: 3 } }, meta: S2S_META, flag: "untrained side" },
    { id: "s2s_fl_unpower_mid", title: "Front-left leg loses power", g: { FL: "unp" }, meta: S2S_META },
    { id: "s2s_all1_mid", title: "All four wheels lost", g: { FL: { t: 1 }, FR: { t: 1 }, RL: { t: 1 }, RR: { t: 1 } }, meta: S2S_META, note: "It steps forward, then steps backward." },
    { id: "s2s_rl_leg_mid", title: "Rear-left leg lost", g: { RL: { t: 4 } }, meta: S2S_META },
    { id: "s2s_right2_mid", title: "Both right wheels and steering lost", g: { FR: { t: 2 }, RR: { t: 2 } }, meta: S2S_META },
    { id: "s2s_front2_born", title: "Both front wheels and steering missing", g: { FL: { t: 2 }, FR: { t: 2 } }, meta: "From the start · forward 0.3 m/s, backward from t = 9 s" },
    { id: "s2s_rl_limp_mid", title: "Rear-left leg goes limp", g: { RL: "limp" }, meta: S2S_META, note: "No fault signal reaches the policy." },
  ];
  const HW_REMOVE = "Removed with the robot standing, policy running · then forward and back";
  const HW = [
    {
      id: "hw-removed", title: "Parts removed, policy running",
      text: "With the robot standing and the policy running, an operator removes a part or unplugs a leg. Then it drives forward and back on command.",
      cards: [
        { id: "hw_fl_wheel", title: "Front-left wheel removed", g: { FL: { t: 1 } }, meta: HW_REMOVE },
        { id: "hw_fl_calf", title: "Front-left lower leg removed", g: { FL: { t: 3 } }, meta: HW_REMOVE, note: "The stump lifts off the ground." },
        { id: "hw_fr_calf", title: "Front-right lower leg removed", g: { FR: { t: 3 } }, meta: HW_REMOVE, flag: "untrained side" },
        { id: "hw_fl_unplug", title: "Front-left leg unplugged", g: { FL: { u: 3 } }, meta: HW_REMOVE, note: "Its calf, steering and wheel motors lose power together." },
        { id: "hw_all4", title: "All four wheels removed", g: { FL: { t: 1 }, FR: { t: 1 }, RL: { t: 1 }, RR: { t: 1 } }, meta: HW_REMOVE, note: "With no wheels left, it lifts and plants its four legs in turn." },
        { id: "hw_right2", title: "Both right wheels removed", g: { FR: { t: 1 }, RR: { t: 1 } }, meta: HW_REMOVE, note: "The wheel-less right legs step while the left wheels roll." },
        { id: "hw_front2_born", title: "Starts without both front wheels", g: { FL: { t: 1 }, FR: { t: 1 } }, meta: "Missing from the start · forward and back" },
      ],
    },
    {
      id: "hw-unplug", title: "Cable pulled while driving",
      text: "An operator pulls one leg's cable while the robot drives forward. That leg's calf, steering and wheel motors go silent at once; the robot keeps driving and reverses on command. Each leg twice: eight trials, no falls.",
      cards: [
        { id: "hw_unplug_2x4", title: "Every leg, twice", count: "8", meta: "Front-left, front-right, rear-left, rear-right · cable pulled mid-drive", wide2: true },
        { id: "hw_unplug_fl", title: "Front-left cable pulled mid-drive", g: { FL: { u: 3 } }, meta: "Real time · status in the lower-left corner" },
      ],
      stills: [],
    },
    {
      id: "hw-grinder", title: "Cut with a grinder",
      text: "With the policy running, a grinder cuts the rear-left leg twice: through the lower leg, then through the thigh. The robot keeps moving on what is left.",
      cards: [
        { id: "hw_grinder", title: "Rear-left leg, two cuts", g: { RL: { t: 3 } }, meta: "Cut 1: lower leg · cut 2: thigh · forward and back after each · sound in full view", sound: true, wide2: true },
        { img: "hw_cut_sparks.jpg", w: 1600, h: 900, title: "Second cut, close-up", meta: "Real robot · still frame" },
      ],
      stills: [
        { src: "hw_cut_after.jpg", w: 1600, h: 900, cap: "After both cuts, it drives on its three remaining wheels." },
        { src: "hw_cut_triptych.jpg", w: 2400, h: 445, wide: true, cap: "Before the cut, the second cut, and after." },
      ],
    },
    {
      id: "hw-rear", title: "Also tested: both rear wheels",
      text: "Outside the 22 trials above. Both rear wheels come off with the policy running and their wheel motors go offline; the front wheels roll while the rear legs step. The removal and the walking come from two runs on the same body.",
      cards: [{ id: "hw_rear2", title: "Both rear wheels removed", g: { RL: { t: 1 }, RR: { t: 1 } }, meta: "Removed with the policy running · then forward and back" }],
      stills: [{ src: "hw_rear_wheels.jpg", w: 1600, h: 900, cap: "Front wheels rolling, rear legs stepping." }],
    },
    {
      id: "hw-all", title: "Side by side",
      text: "Wheels, lower legs, a cable, a cut: before, during and after the damage, all sped up.",
      cards: [{ id: "hw_grid_3x5", title: "Before, during, after", count: "3×5", meta: "Real robot · sped up", wide: true }],
    },
  ];
  const INDEX = [
    ["Wheel", { FL: { t: 1 } }, "card-sim_fl_wheel"], ["Wheel + steering", { FL: { t: 2 } }, "card-sim_fl_steer"],
    ["Lower leg", { FL: { t: 3 } }, "card-sim_fl_calf"], ["Whole leg", { RL: { t: 4 } }, "card-sim_rl_leg"],
    ["Unpowered", { FL: "unp" }, "card-sim_fl_unpower"], ["Limp", { FL: "limp" }, "card-sim_fl_limp"],
    ["All four wheels", { FL: { t: 1 }, FR: { t: 1 }, RL: { t: 1 }, RR: { t: 1 } }, "card-sim_all1"],
    ["Untrained side", { FR: { t: 3 } }, "card-sim_mirror"], ["Backward", { FR: { t: 4 } }, "card-sim_fr_leg_cmd"],
    ["Cable pulled", { FL: { u: 3 } }, "hw-unplug"], ["Grinder", { RL: { t: 3 } }, "hw-grinder"],
  ];
  const FILM = {
    total: 265.8667,
    chunks: [0, 50.8667, 99.4, 141.9, 181.9, 207.3667].map((t0, i) => ({ src: V(`film_${i + 1}`), t0 })),
    chapters: [
      [0, "Opening"], [3.5, "Simulation", "front-left lower leg cut while driving"], [11.7, "Hardware", "a grinder cuts the rear-left leg twice"],
      [85.0, "Simulation", "all four wheels lost"], [93.0, "Hardware", "all four wheels removed"], [130.0, "Simulation", "both left legs without wheels"],
      [135.0, "Hardware", "both right wheels removed"], [170.1, "Hardware", "both rear wheels removed"], [195.37, "Simulation", "the untrained mirror side"],
      [201.37, "Hardware", "left and right lower legs removed"], [228.37, "Hardware", "more than twenty trials"], [262.37, "Closing"],
    ],
  };

  /* ------------------------------------------------------------------ helpers */
  const $ = (s, r = document) => r.querySelector(s);
  const el = (tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; };
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const fmt = (t) => { t = Math.max(0, Math.floor(t)); return `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`; };
  const ICON_PLAY = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5v14l11-7z"/></svg>';

  /* leg map: top view, front up, left on the left */
  function glyph(spec, dark) {
    const col = dark
      ? { body: "#3b3e44", ok: "#7a7e85", line: "#7a7e85" }
      : { body: "#cdc7b9", ok: "#8c9097", line: "#9a958a" };
    const fill = { cut: "#d55e00", unp: "#0072b2", limp: "#cc79a7", ok: col.ok };
    const seg = [[7, 5], [6, 5], [3, 5], [4, 11]]; // thigh, calf, steering, wheel (width, height)
    let s = `<svg class="glyph" viewBox="0 0 64 64" aria-hidden="true"><rect x="23" y="14" width="18" height="36" rx="3" fill="${col.body}"/>`;
    s += `<path d="M28.5 10.5 32 7l3.5 3.5" fill="none" stroke="${col.line}" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>`;
    for (const [leg, side, cy] of [["FL", -1, 21], ["FR", 1, 21], ["RL", -1, 43], ["RR", 1, 43]]) {
      const sp = spec[leg];
      const state = [0, 1, 2, 3].map((k) => {
        if (!sp) return "ok";
        if (sp === "unp") return "unp";
        if (sp === "limp") return "limp";
        if (sp.u) return k >= 4 - sp.u ? "unp" : "ok";
        if (sp.t) return k >= 4 - sp.t ? "gone" : "cut";
        return "ok";
      });
      let x = side < 0 ? 22 : 42;
      seg.forEach(([w, h], k) => {
        const rx = side < 0 ? x - w : x;
        const y = cy - h / 2;
        const r = k === 3 ? 1.6 : 0.8;
        if (state[k] === "gone") s += `<rect x="${rx + 0.5}" y="${y + 0.5}" width="${w - 1}" height="${h - 1}" rx="${r}" fill="none" stroke="${col.line}" stroke-width="1" stroke-dasharray="1.6 1.4"/>`;
        else s += `<rect x="${rx}" y="${y}" width="${w}" height="${h}" rx="${r}" fill="${fill[state[k]]}"/>`;
        x += side * (w + 1);
      });
    }
    return s + "</svg>";
  }
  function countGlyph(n, dark) {
    const c = dark ? "#ece9e1" : "#17191c", b = dark ? "#3b3e44" : "#cdc7b9";
    const fs = n.length > 2 ? 15 : 22;
    return `<svg class="glyph" viewBox="0 0 64 64" aria-hidden="true"><rect x="4" y="4" width="56" height="56" rx="8" fill="none" stroke="${b}" stroke-width="2"/><text x="32" y="${32 + fs * 0.36}" text-anchor="middle" font-family="Libertinus Serif, Georgia, serif" font-size="${fs}" fill="${c}">${esc(n)}</text></svg>`;
  }

  /* ------------------------------------------------------------------ cards + lazy video */
  const io = "IntersectionObserver" in window ? new IntersectionObserver((entries) => {
    for (const e of entries) {
      const v = e.target;
      if (e.isIntersecting) {
        if (!v.getAttribute("src")) v.src = v.dataset.src;
        if (!reduceMotion) v.play().catch(() => {});
      } else if (!v.paused) v.pause();
    }
  }, { threshold: 0.3 }) : null;

  function imageCard(d) {
    const a = el("article", "card");
    const btn = el("button", "card-media");
    btn.type = "button";
    btn.setAttribute("aria-label", `Enlarge image: ${d.title}`);
    btn.innerHTML = `<img src="${IMG(d.img)}" alt="${esc(d.title)}" width="${d.w}" height="${d.h}" loading="lazy">`;
    btn.addEventListener("click", () => openLightbox({ image: IMG(d.img), title: d.title, meta: d.meta }));
    const body = el("div", "card-body noglyph", `<div><h4>${esc(d.title)}</h4>${d.meta ? `<p class="meta">${esc(d.meta)}</p>` : ""}</div>`);
    a.append(btn, body);
    return a;
  }
  function card(d, kind, dark) {
    if (d.img) return imageCard(d);
    const a = el("article", "card" + (d.wide ? " wide" : "") + (d.wide2 ? " wide2" : ""));
    a.id = `card-${d.id}`;
    if (d.tags) a.dataset.tags = d.tags.join(" ");
    const btn = el("button", "card-media");
    btn.type = "button";
    btn.setAttribute("aria-label", `Enlarge: ${d.title} (${kind === "sim" ? "simulation" : kind === "s2s" ? "sim-to-sim" : "real robot"})`);
    btn.innerHTML = `<video muted loop playsinline preload="none" poster="${P(d.id)}" data-src="${V(d.id)}" width="1280" height="720"></video>` +
      `<span class="play">${ICON_PLAY}</span>`;
    btn.addEventListener("click", () => openLightbox({ video: V(d.id), poster: P(d.id), title: d.title, meta: d.meta, note: d.note, sound: d.sound }));
    a.append(btn);
    const g = d.g ? glyph(d.g, dark) : d.count ? countGlyph(d.count, dark) : "";
    const body = el("div", "card-body" + (g ? "" : " noglyph"));
    body.innerHTML = `${g}<div><h4>${esc(d.title)}${d.flag ? `<span class="flag">${esc(d.flag)}</span>` : ""}</h4>` +
      `${d.meta ? `<p class="meta">${esc(d.meta)}</p>` : ""}${d.note ? `<p class="note">${esc(d.note)}</p>` : ""}</div>`;
    a.append(body);
    const v = $("video", btn);
    if (io) io.observe(v); else v.src = v.dataset.src;
    return a;
  }
  function still(d) {
    const f = el("figure", "still" + (d.wide ? " wide" : ""));
    const b = el("button");
    b.type = "button";
    b.setAttribute("aria-label", "Enlarge image");
    b.innerHTML = `<img src="${IMG(d.src)}" alt="${esc(d.cap)}" width="${d.w}" height="${d.h}" loading="lazy">`;
    b.addEventListener("click", () => openLightbox({ image: IMG(d.src), title: "", note: d.cap }));
    f.append(b, el("figcaption", null, esc(d.cap)));
    return f;
  }

  /* atlas */
  const atlas = $("#atlas-grid");
  SIM.forEach((d) => atlas.append(card(d, "sim", false)));
  STILLS_SIM.forEach((d) => $("#atlas-stills").append(still(d)));
  const filterBox = $("#atlas .filters");
  FILTERS.forEach(([key, label], i) => {
    const b = el("button", null, esc(label));
    b.type = "button";
    b.setAttribute("aria-pressed", i === 0 ? "true" : "false");
    b.addEventListener("click", () => setFilter(key));
    b.dataset.key = key;
    filterBox.append(b);
  });
  function setFilter(key) {
    filterBox.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.key === key)));
    atlas.querySelectorAll(".card").forEach((c) => {
      const show = key === "all" || c.dataset.tags.split(" ").includes(key);
      c.hidden = !show;
      if (!show) $("video", c).pause();
    });
  }

  /* sim-to-sim */
  S2S.forEach((d) => $("#s2s-grid").append(card(d, "s2s", false)));

  /* hardware */
  const hw = $("#hw-groups");
  HW.forEach((grp) => {
    const head = el("div", "sub");
    head.id = grp.id;
    head.innerHTML = `<h3>${esc(grp.title)}</h3><p>${esc(grp.text)}</p>`;
    const grid = el("div", "grid three");
    grp.cards.forEach((d) => grid.append(card(d, "hw", true)));
    hw.append(head, grid);
    if (grp.stills && grp.stills.length) {
      const st = el("div", "stills");
      st.style.marginTop = "clamp(16px, 2vw, 24px)";
      grp.stills.forEach((d) => st.append(still(d)));
      hw.append(st);
    }
  });

  /* damage index in the hero */
  const idx = $("#damage-index");
  INDEX.forEach(([label, g, target]) => {
    const a = el("a", null, `${glyph(g, true)}<span>${esc(label)}</span>`);
    a.href = `#${target}`;
    a.addEventListener("click", () => {
      if (target.startsWith("card-sim")) setFilter("all");
    });
    idx.append(a);
  });

  /* ------------------------------------------------------------------ lightbox */
  const lb = $("#lightbox");
  function openLightbox(o) {
    film.pause();
    const m = $(".lb-media", lb);
    m.innerHTML = "";
    if (o.video) {
      const v = document.createElement("video");
      v.controls = true; v.playsInline = true; v.loop = !o.sound; v.preload = "auto"; v.poster = o.poster; v.src = o.video;
      if (!o.sound) v.muted = true;
      m.append(v);
      v.play().catch(() => {});
    } else {
      const i = document.createElement("img");
      i.src = o.image; i.alt = o.note || "";
      m.append(i);
    }
    $("h4", lb).textContent = o.title || "";
    $(".lb-meta", lb).textContent = o.meta || "";
    $(".lb-note", lb).textContent = o.note || "";
    if (typeof lb.showModal === "function") lb.showModal(); else lb.setAttribute("open", "");
  }
  function closeLightbox() {
    const v = $(".lb-media video", lb);
    if (v) { v.pause(); v.removeAttribute("src"); v.load(); }
    if (lb.open && typeof lb.close === "function") lb.close(); else lb.removeAttribute("open");
  }
  $(".lb-close", lb).addEventListener("click", closeLightbox);
  lb.addEventListener("click", (e) => { if (e.target === lb) closeLightbox(); });
  lb.addEventListener("close", () => { const v = $(".lb-media video", lb); if (v) { v.pause(); v.removeAttribute("src"); } });

  /* ------------------------------------------------------------------ film: six files, one timeline */
  const film = (() => {
    const root = $("#film");
    const vids = [...root.querySelectorAll(".film-v")];
    const range = $(".fb-track input", root), timeEl = $(".fb-time", root);
    const playBtn = $(".fb-play", root), muteBtn = $(".fb-mute", root), fullBtn = $(".fb-full", root);
    const chapList = $(".film-chapters", root), ticks = $(".fb-ticks", root);
    const { chunks, total, chapters } = FILM;
    let act = 0, cur = 0, started = false, dragging = false;
    const A = () => vids[act], B = () => vids[1 - act];
    range.max = total.toFixed(1);
    const chunkAt = (t) => { let i = 0; chunks.forEach((c, k) => { if (t >= c.t0 - 1e-3) i = k; }); return i; };
    const load = (v, i) => { if (v.dataset.i !== String(i)) { v.dataset.i = String(i); v.src = chunks[i].src; v.preload = "auto"; v.load(); } };

    chapters.forEach(([t, a, b]) => {
      const li = el("li");
      const btn = el("button", null, `<time>${fmt(t)}</time><span>${esc(a)}${b ? ` <em>· ${esc(b)}</em>` : ""}</span>`);
      btn.type = "button"; btn.dataset.t = t;
      btn.addEventListener("click", () => seek(t + 0.05, true));
      li.append(btn); chapList.append(li);
      if (t > 0) { const i = el("i"); i.style.left = `${(t / total) * 100}%`; ticks.append(i); }
    });
    const chapBtns = [...chapList.querySelectorAll("button")];

    function ui(t) {
      if (!dragging) range.value = t.toFixed(1);
      range.style.setProperty("--p", `${(t / total) * 100}%`);
      timeEl.textContent = `${fmt(t)} / ${fmt(Math.ceil(total))}`;
      let k = 0; chapters.forEach(([ct], j) => { if (t >= ct - 0.01) k = j; });
      chapBtns.forEach((b, j) => b.classList.toggle("is-now", j === k));
    }
    function icon() {
      const playing = !A().paused;
      $(".i-play", playBtn).style.display = playing ? "none" : "";
      $(".i-pause", playBtn).style.display = playing ? "" : "none";
      playBtn.setAttribute("aria-label", playing ? "Pause" : "Play");
    }
    function start() { if (!started) { started = true; root.classList.add("is-started"); } }
    function seek(t, play) {
      start();
      t = Math.min(Math.max(t, 0), total - 0.1);
      const i = chunkAt(t), local = t - chunks[i].t0, v = A();
      const wasPlaying = play || !v.paused;
      if (v.dataset.i !== String(i)) { v.pause(); load(v, i); cur = i; }
      const go = () => { try { v.currentTime = local; } catch (e) { /* not seekable yet */ } if (wasPlaying) v.play().catch(() => {}); ui(t); };
      if (v.readyState >= 1) go(); else v.addEventListener("loadedmetadata", go, { once: true });
    }
    vids.forEach((v) => {
      v.addEventListener("timeupdate", () => {
        if (v !== A()) return;
        ui(chunks[cur].t0 + v.currentTime);
        if (cur + 1 < chunks.length && v.duration && v.duration - v.currentTime < 5) load(B(), cur + 1);
      });
      v.addEventListener("play", () => { if (v === A()) icon(); });
      v.addEventListener("pause", () => { if (v === A()) icon(); });
      v.addEventListener("ended", () => {
        if (v !== A()) return;
        if (cur + 1 >= chunks.length) { icon(); return; }
        const n = B();
        load(n, cur + 1);
        n.muted = v.muted; n.volume = v.volume;
        try { n.currentTime = 0; } catch (e) { /* ignore */ }
        n.play().catch(() => {});
        n.classList.add("is-active"); v.classList.remove("is-active");
        act = 1 - act; cur += 1;
        icon();
      });
    });
    $(".film-cover", root).addEventListener("click", () => seek(0, true));
    playBtn.addEventListener("click", () => {
      if (!started) return seek(0, true);
      const v = A();
      if (v.paused) v.play().catch(() => {}); else v.pause();
    });
    muteBtn.addEventListener("click", () => {
      const m = !A().muted;
      vids.forEach((v) => { v.muted = m; });
      $(".i-vol", muteBtn).style.display = m ? "none" : "";
      $(".i-muted", muteBtn).style.display = m ? "" : "none";
      muteBtn.setAttribute("aria-label", m ? "Unmute" : "Mute");
    });
    range.addEventListener("input", () => { dragging = true; const t = +range.value; timeEl.textContent = `${fmt(t)} / ${fmt(Math.ceil(total))}`; range.style.setProperty("--p", `${(t / total) * 100}%`); });
    range.addEventListener("change", () => { dragging = false; seek(+range.value, !A().paused || !started); });
    const fsTarget = root;
    if (fsTarget.requestFullscreen || fsTarget.webkitRequestFullscreen) {
      fullBtn.addEventListener("click", () => {
        if (document.fullscreenElement || document.webkitFullscreenElement) (document.exitFullscreen || document.webkitExitFullscreen).call(document);
        else (fsTarget.requestFullscreen || fsTarget.webkitRequestFullscreen).call(fsTarget).catch?.(() => {});
      });
    } else if (A().webkitEnterFullscreen) {
      fullBtn.addEventListener("click", () => A().webkitEnterFullscreen());
    } else fullBtn.hidden = true;
    ui(0);
    return { pause: () => vids.forEach((v) => v.pause()) };
  })();

  /* ------------------------------------------------------------------ interactive preview, nav state */
  $("#try-preview").addEventListener("click", () => {
    const f = $("#try-frame");
    if ($("iframe", f)) return;
    const i = document.createElement("iframe");
    i.src = "interactive/index.html";
    i.title = "Interactive MuJoCo simulator";
    i.loading = "lazy";
    i.allow = "fullscreen";
    f.innerHTML = "";
    f.append(i);
  });
  const links = [...document.querySelectorAll(".nav li a")];
  if ("IntersectionObserver" in window) {
    const so = new IntersectionObserver((es) => es.forEach((e) => {
      if (e.isIntersecting) links.forEach((a) => a.classList.toggle("is-here", a.getAttribute("href") === `#${e.target.id}`));
    }), { rootMargin: "-45% 0px -50% 0px" });
    ["top", "framework", "atlas", "sim2sim", "hardware", "try"].forEach((id) => so.observe(document.getElementById(id)));
  }
})();
