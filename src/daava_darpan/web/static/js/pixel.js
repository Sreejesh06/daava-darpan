// Pixel art drawn from small character maps: the sky by time of day, the road home, and icons.
// Each map is rows of characters; "." is empty and every other character is a palette key.

(function () {
  "use strict";

  const NS = "http://www.w3.org/2000/svg";

  function rects(map, palette, x0, y0, px) {
    let out = "";
    map.forEach((row, y) => {
      let start = 0;
      for (let x = 1; x <= row.length; x++) {
        if (x < row.length && row[x] === row[start]) continue;
        const fill = palette[row[start]];
        if (row[start] !== "." && fill) {
          out += `<rect x="${x0 + start * px}" y="${y0 + y * px}" width="${(x - start) * px}" height="${px}" fill="${fill}"/>`;
        }
        start = x;
      }
    });
    return out;
  }

  function svg(w, h, body, attrs) {
    return `<svg xmlns="${NS}" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" shape-rendering="crispEdges" ${attrs || ""}>${body}</svg>`;
  }

  // A tiny seeded random so the dithering is the same on every load.
  function rng(seed) {
    let s = seed >>> 0;
    return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  }

  // ---------------- sprites ----------------
  const CLOUD_A = [
    ".....WWWW.......",
    "...WWWWWWWW.WW..",
    "..WWWWWWWWWWWWW.",
    "WWWWWWWWWWWWWWWW",
    ".SSSSSSSSSSSSSS.",
  ];
  const CLOUD_B = [
    "...WWW.....",
    ".WWWWWWWW..",
    "WWWWWWWWWWW",
    ".SSSSSSSSS.",
  ];
  const SUN = [
    "...YYY...",
    ".YYYYYYY.",
    ".YYYYYYY.",
    "YYYYYYYYY",
    "YYYYYYYYY",
    "YYYYYYYYY",
    ".YYYYYYY.",
    ".YYYYYYY.",
    "...YYY...",
  ];
  const MOON = [
    "..MMM..",
    ".MMM...",
    "MMM....",
    "MMM....",
    "MMM....",
    ".MMM...",
    "..MMM..",
  ];
  const BIRD = ["K...K", ".K.K.", "..K.."];

  const PALM = [
    "....GG..GG...",
    "..GGGGGGGGGG.",
    ".GG.GGGGG..GG",
    "G...GGTGG...G",
    "...G..T..G...",
    "......T......",
    ".....T.......",
    ".....T.......",
    ".....T.......",
    ".....T.......",
    "....TT.......",
    "....TT.......",
  ];
  const TREE = [
    "...HHHHH...",
    ".HHHHHHHHH.",
    "HHHHHGHHHHH",
    "HHHGHHHHHHH",
    ".HHHHHHHGH.",
    "..HHHHHHH..",
    ".....T.....",
    ".....T.....",
    "....TT.....",
  ];
  const HOUSE = [
    ".....RRRRRR.....",
    "....RRRRRRRR....",
    "...RRRRRRRRRR...",
    "..RRRRRRRRRRRR..",
    ".rrrrrrrrrrrrrr.",
    "..WWWWWWWWWWWW..",
    "..WBBWWWWWWBBW..",
    "..WBBWWDDWWBBW..",
    "..WWWWWDDWWWWW..",
    "..WWWWWDDWWWWW..",
  ];
  const HOSPITAL = [
    "........CCCC........",
    "........CCCC........",
    "......CCCCCCCC......",
    "......CCCCCCCC......",
    "........CCCC........",
    "..LLLLLLLLLLLLLLLL..",
    "..LWWWWWWWWWWWWWWL..",
    "..LWBBWWBBWWBBWWBL..",
    "..LWBBWWBBWWBBWWBL..",
    "..LWWWWWWWWWWWWWWL..",
    "..LWBBWWBBWWBBWWBL..",
    "..LWBBWWBBWWBBWWBL..",
    "..LWWWWWWWWWWWWWWL..",
    "..LWBBWWWDDDDWWBBL..",
    "..LWWWWWWDDDDWWWWL..",
  ];
  const AUTO = [
    "...YYYYYYYYYY...",
    "..YYYYYYYYYYYY..",
    "..K.BBBK.BBBBK..",
    "..K.BBBK.BBBBKK.",
    "..GGGGGGGGGGGGG.",
    ".GGGGGGGGGGGGGGG",
    "..GGGGGGGGGGGGG.",
    "...OO......OO...",
  ];
  const POLE = ["P..P", "PPPP", ".P..", ".P..", ".P..", ".P..", ".P..", ".P..", ".P..", ".P..", ".P..", ".P.."];

  const SPRITE_PAL = {
    W: "#ffffff", S: "#dfe9f3", Y: "#f6c64a", M: "#f4efd8", K: "#2a2c31",
    G: "#2f7a4b", H: "#3d8a55", T: "#7a5230", R: "#c4643b", r: "#9e4a2a",
    B: "#6f9fcf", D: "#6b4423", C: "#b8323a", L: "#9aa3ad", O: "#16171a", P: "#5b5e66",
  };

  // ---------------- sky ----------------
  const SKIES = {
    morning: { top: "#8fc1ea", mid: "#bcd9f1", body: SUN, sunPal: { Y: "#f8d56a" }, cloud: "#ffffff", shade: "#dbe8f4" },
    afternoon: { top: "#7fb2e6", mid: "#b6d3f0", body: SUN, sunPal: { Y: "#f6c64a" }, cloud: "#ffffff", shade: "#d9e5f2" },
    evening: { top: "#e9946a", mid: "#f3c39a", body: SUN, sunPal: { Y: "#fbe3a3" }, cloud: "#fde8d6", shade: "#f2cdb5" },
    night: { top: "#1f2b57", mid: "#3c4a7e", body: MOON, sunPal: { M: "#f4efd8" }, cloud: "#56649a", shade: "#46548a" },
  };

  function partOfDay(d) {
    const h = d.getHours();
    if (h >= 5 && h < 11) return "morning";
    if (h >= 11 && h < 16) return "afternoon";
    if (h >= 16 && h < 19) return "evening";
    return "night";
  }

  function drawSky(el, when) {
    const sky = SKIES[when];
    const W = 1440, H = 300, px = 8;
    const rand = rng(7);
    let body = `<rect width="${W}" height="${H}" fill="transparent"/>`;
    // Stepped bands from the sky colour down to the paper, then a dithered edge.
    const mix = (a, b, t) => {
      const pa = a.match(/\w\w/g).map((x) => parseInt(x, 16)), pb = b.match(/\w\w/g).map((x) => parseInt(x, 16));
      return "#" + pa.map((v, i) => Math.round(v + (pb[i] - v) * t).toString(16).padStart(2, "0")).join("");
    };
    const steps = 7, bandH = 24;
    for (let i = 0; i < steps; i++) {
      const c = i < 3 ? mix(sky.top, sky.mid, i / 3) : mix(sky.mid, "#f4f4f1", (i - 3) / 5);
      body += `<rect x="0" y="${i * bandH}" width="${W}" height="${bandH}" fill="${c}"/>`;
    }
    const edge = mix(sky.mid, "#f4f4f1", 0.75);
    for (let row = 0; row < 10; row++) {
      const y = steps * bandH + row * px;
      const keep = 1 - row / 10;
      for (let x = 0; x < W; x += px) {
        if (rand() < keep * keep * 0.7) body += `<rect x="${x}" y="${y}" width="${px}" height="${px}" fill="${edge}"/>`;
      }
    }
    if (when === "night") {
      for (let i = 0; i < 46; i++) {
        const x = Math.floor(rand() * (W / px)) * px, y = Math.floor(rand() * 18) * px;
        body += `<rect x="${x}" y="${y}" width="4" height="4" fill="#f4efd8" opacity="${(0.4 + rand() * 0.6).toFixed(2)}"/>`;
      }
    }
    const sunX = when === "evening" ? 1180 : when === "morning" ? 150 : 210;
    const sunY = when === "evening" ? 104 : 30;
    body += rects(sky.body, Object.assign({}, SPRITE_PAL, sky.sunPal), sunX, sunY, px);
    const cloudPal = { W: sky.cloud, S: sky.shade };
    body += `<g class="drift">${rects(CLOUD_A, cloudPal, 420, 46, px)}${rects(CLOUD_B, cloudPal, 980, 26, px)}</g>`;
    body += `<g class="drift slow">${rects(CLOUD_B, cloudPal, 700, 112, 6)}${rects(CLOUD_A, cloudPal, 1250, 128, 6)}${rects(CLOUD_B, cloudPal, 80, 140, 6)}</g>`;
    if (when !== "night") body += rects(BIRD, { K: "#3a3c42" }, 860, 92, 4) + rects(BIRD, { K: "#3a3c42" }, 900, 80, 4);
    el.innerHTML = svg(W, H, body, `preserveAspectRatio="xMidYMin slice" aria-hidden="true"`);
  }

  // ---------------- ground: the road home ----------------
  function drawGround(el) {
    const W = 1440, H = 196, px = 4;
    const rand = rng(11);
    let body = "";
    const base = 96; // top of the grass line
    // grass edge with uneven tufts
    for (let x = 0; x < W; x += px) {
      const tuft = Math.floor(rand() * 3);
      body += `<rect x="${x}" y="${base - tuft * px}" width="${px}" height="${(tuft + 1) * px}" fill="#8cc56a"/>`;
    }
    body += `<rect x="0" y="${base + px}" width="${W}" height="20" fill="#7ab55a"/>`;
    // paddy rows
    for (let y = base + 24; y < base + 44; y += 8) {
      body += `<rect x="0" y="${y}" width="${W}" height="4" fill="#5f9e45"/><rect x="0" y="${y + 4}" width="${W}" height="4" fill="#9bd07a"/>`;
    }
    // road
    const roadY = base + 44;
    body += `<rect x="0" y="${roadY}" width="${W}" height="28" fill="#4a4d55"/>`;
    body += `<rect x="0" y="${roadY}" width="${W}" height="4" fill="#5b5e66"/>`;
    for (let x = 8; x < W; x += 48) body += `<rect x="${x}" y="${roadY + 12}" width="24" height="4" fill="#f4f4f1"/>`;
    // earth
    body += `<rect x="0" y="${roadY + 28}" width="${W}" height="${H - roadY - 28}" fill="#8a5a36"/>`;
    for (let i = 0; i < 160; i++) {
      const x = Math.floor(rand() * (W / px)) * px, y = roadY + 32 + Math.floor(rand() * 5) * px;
      body += `<rect x="${x}" y="${y}" width="${px}" height="${px}" fill="${rand() < 0.5 ? "#9e6b43" : "#6f4527"}"/>`;
    }
    // scenery along the road, left to right: hospital, poles, houses, palms, trees
    const pal = SPRITE_PAL;
    const items = [
      [HOSPITAL, 40], [POLE, 170], [PALM, 230], [HOUSE, 300], [TREE, 400], [POLE, 470], [PALM, 540],
      [HOUSE, 620], [HOUSE, 700], [PALM, 790], [POLE, 860], [TREE, 930], [HOUSE, 1010], [PALM, 1100],
      [POLE, 1170], [TREE, 1230], [HOUSE, 1300], [PALM, 1390],
    ];
    let poles = [];
    items.forEach(([map, x]) => {
      const y = base - map.length * px + px;
      body += rects(map, pal, x, y, px);
      if (map === POLE) poles.push([x + px, y]);
    });
    // power lines between poles
    for (let i = 0; i < poles.length - 1; i++) {
      const [x1, y1] = poles[i], [x2] = poles[i + 1];
      for (let x = x1; x < x2 + px * 3; x += px) {
        const t = (x - x1) / (x2 - x1 + px * 3);
        const sag = Math.round((Math.sin(Math.PI * t) * 3)) * px;
        body += `<rect x="${x}" y="${y1 + sag}" width="${px}" height="2" fill="#5b5e66" opacity=".7"/>`;
      }
    }
    const auto = `<g class="auto">${rects(AUTO, pal, 0, roadY - 6, px)}</g>`;
    el.innerHTML = svg(W, H, body + auto, `preserveAspectRatio="xMidYMax slice" role="img" aria-label="A pixel drawing of the road home from the hospital, past houses and palm trees, with an auto-rickshaw driving along it"`);
  }

  // ---------------- icons (16 x 16 maps at 2 px) ----------------
  const ICONS = {
    mirror: [
      "....KKKKKK......",
      "...KTTTTTTK.....",
      "..KTWWWTTTTK....",
      "..KTWWTTTTTK....",
      "..KTWTTTTTTK....",
      "..KTTTTTTTTK....",
      "..KTTTTTTTTK....",
      "...KTTTTTTK.....",
      "....KKKKKK......",
      "......KK........",
      "......KK........",
      "......KK........",
      "......KK........",
      ".....KKKK.......",
      "................",
      "................",
    ],
    clock: [
      ".....KKKKK......", "...KKWWWWWKK....", "..KWWWWKWWWWK...", ".KWWWWWKWWWWWK..",
      ".KWWWWWKWWWWWK..", "KWWWWWWKWWWWWWK.", "KWWWWWWKKKKWWWK.", "KWWWWWWWWWWWWWK.",
      "KWWWWWWWWWWWWWK.", ".KWWWWWWWWWWWK..", ".KWWWWWWWWWWWK..", "..KWWWWWWWWWK...",
      "...KKWWWWWKK....", ".....KKKKK......", "................", "................",
    ],
    calendar: [
      "..K.....K.......", ".KKKKKKKKKKKK...", ".KCCCCCCCCCCK...", ".KKKKKKKKKKKK...",
      ".KWWWWWWWWWWK...", ".KWKKWKKWKKWK...", ".KWWWWWWWWWWK...", ".KWKKWKKWCCWK...",
      ".KWWWWWWWCCWK...", ".KWKKWKKWKKWK...", ".KWWWWWWWWWWK...", ".KKKKKKKKKKKK...",
      "................", "................", "................", "................",
    ],
    bed: [
      "................", "................", "K...............", "K...............",
      "K.KKK...........", "KKKKKKKKKKKKKKK.", "KWWWWBBBBBBBBBK.", "KWWWWBBBBBBBBBK.",
      "KKKKKKKKKKKKKKK.", "K.............K.", "K.............K.", "................",
      "................", "................", "................", "................",
    ],
    bill: [
      "..KKKKKKKKKK....", "..KWWWWWWWWK....", "..KWKKKKWWWK....", "..KWWWWWWWWK....",
      "..KWKKKKKKWK....", "..KWWWWWWWWK....", "..KWKKKWWKKK....", "..KWWWWWWWWK....",
      "..KWKKKWWKKK....", "..KWWWWWWWWK....", "..KWWWWKKKKK....", "..KWWWWWWWWK....",
      "..KWKWKWKWKK....", "...K.K.K.K......", "................", "................",
    ],
    stamp: [
      "....CCCCCC......", "..CC......CC....", ".C..CCCCCC..C...", ".C.C......C.C...",
      "C..C.CCCC.C..C..", "C..C.C..C.C..C..", "C..C.CCCC.C..C..", ".C.C......C.C...",
      ".C..CCCCCC..C...", "..CC......CC....", "....CCCCCC......", "................",
      "................", "................", "................", "................",
    ],
    pen: [
      "...........KK...", "..........KWWK..", ".........KWWK...", "........KWWK....",
      ".......KWWK.....", "......KWWK......", ".....KWWK.......", "....KWWK........",
      "...KKWK.........", "...KKK..........", "..K.............", "................",
      ".BB.BBB.BB.BB...", "................", "................", "................",
    ],
    flask: [
      ".....KKKK.......", "......KK........", "......KK........", "......KK........",
      ".....KWWK.......", "....KWWWWK......", "...KWWWWWWK.....", "..KBBBBBBBBK....",
      ".KBBWBBBBBBBK...", ".KBBBBBBWBBBK...", ".KKKKKKKKKKKK...", "................",
      "................", "................", "................", "................",
    ],
    eye: [
      "................", "................", "....KKKKKKK.....", "..KKWWWWWWWKK...",
      ".KWWWWKKKWWWWK..", "KWWWWKKBKKWWWWK.", ".KWWWWKKKWWWWK..", "..KKWWWWWWWKK...",
      "....KKKKKKK.....", "................", "................", "................",
      "................", "................", "................", "................",
    ],
    lock: [
      ".....KKKKK......", "....K.....K.....", "....K.....K.....", "....K.....K.....",
      "..KKKKKKKKKKK...", "..KYYYYYYYYYK...", "..KYYYYKYYYYK...", "..KYYYKKKYYYK...",
      "..KYYYYKYYYYK...", "..KYYYYKYYYYK...", "..KYYYYYYYYYK...", "..KKKKKKKKKKK...",
      "................", "................", "................", "................",
    ],
    scroll: [
      ".KKKKKKKKKKK....", "KWWWWWWWWWWWK...", ".KWKKKKKKKKWK...", ".KWWWWWWWWWWK...",
      ".KWKKKKKKWWWK...", ".KWWWWWWWWWWK...", ".KWKKKKKKKKWK...", ".KWWWWWWWWWWK...",
      ".KWKKKKWWWWWK...", ".KWWWWWWWWWWK...", "KWWWWWWWWWWWK...", ".KKKKKKKKKKK....",
      "................", "................", "................", "................",
    ],
    scale: [
      ".......K........", "..KKKKKKKKKKK...", "..K....K....K...", ".K.K...K...K.K..",
      "K...K..K..K...K.", "KKKKK..K..KKKKK.", ".KKK...K...KKK..", ".......K........",
      ".......K........", ".......K........", ".....KKKKK......", "....KKKKKKK.....",
      "................", "................", "................", "................",
    ],
    check: [
      "................", "................", "..............K.", ".............KK.",
      "............KK..", "...........KK...", "..K.......KK....", "..KK.....KK.....",
      "...KK...KK......", "....KK.KK.......", ".....KKK........", "......K.........",
      "................", "................", "................", "................",
    ],
  };
  const ICON_PAL = { K: "#16171a", W: "#ffffff", T: "#9fc7d6", C: "#b8323a", B: "#6f9fcf", Y: "#f6c64a" };

  function icon(name, label) {
    const map = ICONS[name];
    if (!map) return "";
    const a = label ? `role="img" aria-label="${label}"` : `aria-hidden="true"`;
    return svg(32, 32, rects(map, ICON_PAL, 0, 0, 2), a);
  }

  function greeting(d) {
    const when = partOfDay(d);
    return { morning: "Good morning", afternoon: "Good afternoon", evening: "Good evening", night: "Still at the hospital" }[when];
  }

  function init() {
    const now = new Date();
    const when = partOfDay(now);
    document.querySelectorAll("[data-sky]").forEach((el) => drawSky(el, el.dataset.sky || when));
    document.querySelectorAll("[data-ground]").forEach(drawGround);
    document.querySelectorAll("[data-icon]").forEach((el) => {
      el.innerHTML = icon(el.dataset.icon, el.dataset.label);
    });
    document.querySelectorAll("[data-greeting]").forEach((el) => { el.textContent = greeting(now); });
    document.querySelectorAll("[data-clock]").forEach((el) => {
      const t = now.toLocaleTimeString("en-IN", { hour: "numeric", minute: "2-digit", hour12: true });
      el.textContent = t.replace(/\s?(am|pm)$/i, (m) => " " + m.trim().toLowerCase());
    });
    // Left rail: mark the section in view.
    const links = [...document.querySelectorAll(".rail a")];
    if (links.length && "IntersectionObserver" in window) {
      const byId = new Map(links.map((a) => [a.getAttribute("href").slice(1), a]));
      const io = new IntersectionObserver((entries) => {
        entries.forEach((e) => {
          if (e.isIntersecting) {
            links.forEach((a) => a.classList.remove("on"));
            byId.get(e.target.id)?.classList.add("on");
          }
        });
      }, { rootMargin: "-45% 0px -50% 0px" });
      byId.forEach((_, id) => { const s = document.getElementById(id); if (s) io.observe(s); });
    }
  }

  window.Pixel = { icon, init };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
