// A tiny flour-dusted robot proudly hoisting a hilariously lopsided sourdough.
// Pure code drawing: analytic shapes rasterised with 3x3 supersampling,
// encoded as a 1024x1024 PNG with only the Node standard library.
import { deflateSync } from "node:zlib";
import { writeFileSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";

const W = 1024, H = 1024;
const buf = new Float32Array(W * H * 3);

type RGB = [number, number, number];
const hex = (s: string): RGB => [
  parseInt(s.slice(1, 3), 16), parseInt(s.slice(3, 5), 16), parseInt(s.slice(5, 7), 16),
];
const mix = (a: RGB, b: RGB, t: number): RGB => [
  a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t,
];
const clamp01 = (v: number) => Math.max(0, Math.min(1, v));

// ---------- shape predicates ----------
type Shape = (x: number, y: number) => boolean;
const rot = (x: number, y: number, cx: number, cy: number, deg: number): [number, number] => {
  const a = (-deg * Math.PI) / 180, dx = x - cx, dy = y - cy;
  return [cx + dx * Math.cos(a) - dy * Math.sin(a), cy + dx * Math.sin(a) + dy * Math.cos(a)];
};
const ellipse = (cx: number, cy: number, rx: number, ry: number, deg = 0): Shape => (x, y) => {
  const [px, py] = deg ? rot(x, y, cx, cy, deg) : [x, y];
  const dx = (px - cx) / rx, dy = (py - cy) / ry;
  return dx * dx + dy * dy <= 1;
};
const circle = (cx: number, cy: number, r: number): Shape => ellipse(cx, cy, r, r);
const rrect = (cx: number, cy: number, w: number, h: number, r: number, deg = 0): Shape => (x, y) => {
  const [px, py] = deg ? rot(x, y, cx, cy, deg) : [x, y];
  const dx = Math.abs(px - cx) - (w / 2 - r), dy = Math.abs(py - cy) - (h / 2 - r);
  const ox = Math.max(dx, 0), oy = Math.max(dy, 0);
  return ox * ox + oy * oy <= r * r && Math.abs(px - cx) <= w / 2 && Math.abs(py - cy) <= h / 2;
};
const poly = (pts: [number, number][]): Shape => (x, y) => {
  let inside = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const [xi, yi] = pts[i], [xj, yj] = pts[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
};
const segDist = (x: number, y: number, ax: number, ay: number, bx: number, by: number): number => {
  const dx = bx - ax, dy = by - ay;
  const t = clamp01(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy || 1));
  const px = ax + t * dx - x, py = ay + t * dy - y;
  return Math.hypot(px, py);
};
const capsule = (ax: number, ay: number, bx: number, by: number, r: number): Shape =>
  (x, y) => segDist(x, y, ax, ay, bx, by) <= r;
const union = (...ss: Shape[]): Shape => (x, y) => ss.some((s) => s(x, y));
const inter = (a: Shape, b: Shape): Shape => (x, y) => a(x, y) && b(x, y);
const minus = (a: Shape, b: Shape): Shape => (x, y) => a(x, y) && !b(x, y);

// cubic bezier -> polyline points
function bez(p: [number, number][], n = 28): [number, number][] {
  const out: [number, number][] = [];
  for (let i = 0; i <= n; i++) {
    const t = i / n, u = 1 - t;
    out.push([
      u ** 3 * p[0][0] + 3 * u * u * t * p[1][0] + 3 * u * t * t * p[2][0] + t ** 3 * p[3][0],
      u ** 3 * p[0][1] + 3 * u * u * t * p[1][1] + 3 * u * t * t * p[2][1] + t ** 3 * p[3][1],
    ]);
  }
  return out;
}
const pathShape = (pts: [number, number][], r: number): Shape => (x, y) => {
  for (let i = 0; i < pts.length - 1; i++)
    if (segDist(x, y, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]) <= r) return true;
  return false;
};

// ---------- rasteriser ----------
type Paint = RGB | ((x: number, y: number) => RGB);
function fill(shape: Shape, bbox: [number, number, number, number], paint: Paint, alpha = 1): void {
  const x0 = Math.max(0, Math.floor(bbox[0])), y0 = Math.max(0, Math.floor(bbox[1]));
  const x1 = Math.min(W - 1, Math.ceil(bbox[2])), y1 = Math.min(H - 1, Math.ceil(bbox[3]));
  // big soft shapes need fewer samples than small crisp ones
  const SS = (x1 - x0) * (y1 - y0) > 90000 ? 2 : 3;
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      let hits = 0;
      for (let sy = 0; sy < SS; sy++)
        for (let sx = 0; sx < SS; sx++)
          if (shape(x + (sx + 0.5) / SS, y + (sy + 0.5) / SS)) hits++;
      if (!hits) continue;
      const a = (hits / (SS * SS)) * alpha;
      const c = typeof paint === "function" ? paint(x + 0.5, y + 0.5) : paint;
      const i = (y * W + x) * 3;
      buf[i] += (c[0] - buf[i]) * a;
      buf[i + 1] += (c[1] - buf[i + 1]) * a;
      buf[i + 2] += (c[2] - buf[i + 2]) * a;
    }
  }
}
const bboxOf = (cx: number, cy: number, r: number): [number, number, number, number] =>
  [cx - r, cy - r, cx + r, cy + r];

// deterministic pseudo-random for flour specks
let seed = 1234567;
const rnd = () => {
  seed = (seed * 1103515245 + 12345) & 0x7fffffff;
  return seed / 0x7fffffff;
};

// ---------- palette ----------
const INK = hex("#4a2c1a");       // warm brown outline
const CREAM = hex("#fff6e8");
const MINT = hex("#6fc7b8");
const MINT_D = hex("#4da394");
const CORAL = hex("#f2785c");
const CORAL_D = hex("#d95a3e");
const GOLD = hex("#e8a34e");

// ---------- background: warm kitchen wall + arch window ----------
for (let y = 0; y < H; y++) {
  for (let x = 0; x < W; x++) {
    const t = y / H;
    let c = mix(hex("#fbe3bb"), hex("#f3c48d"), t);
    // gentle radial glow behind the heroes
    const d = Math.hypot(x - 512, y - 430) / 720;
    c = mix(hex("#fff3d6"), c, clamp01(d));
    const i = (y * W + x) * 3;
    buf[i] = c[0]; buf[i + 1] = c[1]; buf[i + 2] = c[2];
  }
}
// arched window halo
const arch = union(
  rrect(512, 470, 760, 700, 40),
  ellipse(512, 140, 380, 130),
);
fill(arch, [120, 0, 904, 830], (x, y) => mix(hex("#fff8e6"), hex("#ffe9c4"), clamp01((y - 40) / 760)));
fill(minus(arch, union(rrect(512, 478, 724, 684, 34), ellipse(512, 150, 362, 118))),
  [120, 0, 904, 830], hex("#e5b57e"));
// window cross bars, soft
fill(rrect(512, 430, 16, 700, 8), [500, 60, 524, 790], hex("#f0cd9c"), 0.55);
fill(rrect(512, 330, 724, 14, 7), [150, 320, 874, 342], hex("#f0cd9c"), 0.45);
// sun disc top right inside arch
fill(circle(742, 168, 58), bboxOf(742, 168, 60), hex("#ffd873"), 0.85);
fill(circle(742, 168, 44), bboxOf(742, 168, 46), hex("#ffe79a"), 0.9);

// bunting across the top corners for kitchen-party charm
const flagCols = [CORAL, hex("#f2b04e"), MINT, hex("#e88ca0"), hex("#7fb3d9")];
function bunting(x0: number, y0: number, x1: number, y1: number, sag: number): void {
  const pts = bez([[x0, y0], [x0 + (x1 - x0) * 0.33, y0 + sag], [x0 + (x1 - x0) * 0.66, y1 + sag], [x1, y1]], 40);
  fill(pathShape(pts, 3), [Math.min(x0, x1) - 6, Math.min(y0, y1) - 6, Math.max(x0, x1) + 6, Math.max(y0, y1) + sag + 60], hex("#b07a45"));
  for (let k = 0; k < 5; k++) {
    const t = 0.08 + k * 0.21;
    const idx = Math.min(pts.length - 2, Math.floor(t * (pts.length - 1)));
    const [px, py] = pts[idx];
    const [qx, qy] = pts[idx + 1];
    const ang = Math.atan2(qy - py, qx - px);
    const ux = Math.cos(ang), uy = Math.sin(ang);
    const tri: [number, number][] = [
      [px - ux * 26, py - uy * 26], [px + ux * 26, py + uy * 26], [px - uy * 4, py + 52],
    ];
    fill(poly(tri), [px - 34, py - 10, px + 34, py + 58], flagCols[k % flagCols.length], 0.95);
  }
}
bunting(-10, 26, 400, 8, 74);
bunting(624, 8, 1034, 30, 74);

// ---------- wooden table ----------
fill(rrect(512, 930, 1100, 220, 10), [0, 818, 1024, 1024], (x, y) =>
  mix(hex("#b5763f"), hex("#8a5527"), clamp01((y - 820) / 204)));
fill(rrect(512, 826, 1100, 26, 8), [0, 810, 1024, 845], hex("#c98a4e"));
for (const px of [170, 420, 670, 900])
  fill(rrect(px, 940, 7, 180, 3), [px - 5, 848, px + 5, 1024], hex("#7c4c22"), 0.5);
fill(rrect(512, 900, 1100, 5, 2), [0, 896, 1024, 906], hex("#7c4c22"), 0.35);

// soft shadows on the table
fill(ellipse(400, 876, 230, 34), [160, 838, 640, 914], hex("#6e421c"), 0.35);
fill(ellipse(830, 884, 130, 24), [690, 856, 970, 912], hex("#6e421c"), 0.3);

// ---------- the lopsided loaf (drawn later, after arms' roots) ----------
// Loaf blob: a modest left dome, a huge drooping right bulge, tilted.
const loafParts = (s: number): Shape => {
  const cx = 638, cy = 268;
  const sc = (v: number, c: number) => c + (v - c) * s;
  return union(
    ellipse(sc(575, cx), sc(252, cy), 205 * s, 138 * s, -10),
    ellipse(sc(765, cx), sc(302, cy), 172 * s, 172 * s, 8),   // the great drooping bulge
    ellipse(sc(445, cx), sc(282, cy), 92 * s, 80 * s, -14),   // shy little end, held high
    ellipse(sc(685, cx), sc(368, cy), 215 * s, 84 * s, -4),   // sagging belly
  );
};
const loaf = loafParts(1);

// ---------- robot: legs and feet (one toe up, leaning with effort) ----------
function shoe(cx: number, cy: number, deg: number): void {
  fill(ellipse(cx, cy, 66, 30, deg), bboxOf(cx, cy, 72), INK);
  fill(ellipse(cx, cy - 4, 58, 24, deg), bboxOf(cx, cy, 66),
    (x, y) => mix(CORAL, CORAL_D, clamp01((y - (cy - 26)) / 48)));
  fill(ellipse(cx - 18, cy - 14, 22, 8, deg), bboxOf(cx - 18, cy - 14, 26), hex("#ffb59d"), 0.8);
}
// planted leg + shoe
fill(capsule(356, 756, 348, 838, 27), [316, 724, 390, 868], INK);
fill(capsule(356, 756, 348, 838, 19), [316, 724, 390, 868], MINT_D);
shoe(338, 862, -3);
// lifted leg, toe pointing, counterbalancing the loaf
fill(capsule(452, 748, 522, 806, 27), [420, 716, 556, 840], INK);
fill(capsule(452, 748, 522, 806, 19), [420, 716, 556, 840], MINT_D);
shoe(548, 822, 34);

// ---------- robot body: round mint belly in a floury apron ----------
const bodyCx = 402, bodyCy = 672;
fill(ellipse(bodyCx, bodyCy, 148, 138, -4), bboxOf(bodyCx, bodyCy, 160), INK);
fill(ellipse(bodyCx, bodyCy, 138, 128, -4), bboxOf(bodyCx, bodyCy, 150),
  (x, y) => mix(hex("#93d8c9"), MINT, clamp01((y - 550) / 250)));
// apron
const apron = inter(
  ellipse(bodyCx, bodyCy + 34, 118, 104, -4),
  rrect(bodyCx, bodyCy + 62, 260, 190, 30),
);
fill(apron, [270, 600, 540, 830], (x, y) => mix(CREAM, hex("#f3e2c8"), clamp01((y - 620) / 200)));
fill(minus(apron, inter(ellipse(bodyCx, bodyCy + 34, 108, 94, -4), rrect(bodyCx, bodyCy + 66, 244, 182, 26))),
  [270, 600, 540, 830], hex("#e8d3ae"));
// apron pocket with a tiny wheat sprig
fill(rrect(402, 756, 92, 62, 14), [350, 720, 456, 792], hex("#f7ead2"));
fill(minus(rrect(402, 756, 92, 62, 14), rrect(402, 758, 80, 52, 11)), [350, 720, 456, 792], hex("#dfc69c"));
fill(pathShape(bez([[402, 782], [400, 762], [403, 748], [402, 736]]), 3.4), [388, 730, 416, 788], hex("#c98a2e"));
for (const [gx, gy, gd] of [[390, 748, -38], [414, 748, 38], [392, 762, -38], [412, 762, 38]] as const)
  fill(ellipse(gx, gy, 11, 5.5, gd), bboxOf(gx, gy, 14), GOLD);
// chest heart-light above the apron
fill(circle(402, 592, 17), bboxOf(402, 592, 19), INK);
fill(circle(402, 592, 12), bboxOf(402, 592, 14), hex("#ff8a70"));
fill(circle(398, 588, 4), bboxOf(398, 588, 6), hex("#ffd9cd"));

// neckerchief knot
fill(poly([[352, 566], [452, 560], [404, 616]]), [346, 554, 458, 622], INK);
fill(poly([[360, 568], [444, 563], [404, 606]]), [354, 557, 450, 612], CORAL);
fill(circle(404, 572, 13), bboxOf(404, 572, 15), CORAL_D);

// ---------- arms raised high, holding the loaf like a trophy ----------
// left arm reaches up-left under the shy end; right arm stretches far right
function arm(pts: [number, number][], cuffX: number, cuffY: number): void {
  const path = bez(pts, 22);
  fill(pathShape(path, 31), [180, 360, 840, 700], INK);
  fill(pathShape(path, 22), [180, 360, 840, 700],
    (x, y) => mix(hex("#93d8c9"), MINT_D, clamp01((y - 420) / 260)));
  // cream cuff near the wrist
  fill(circle(cuffX, cuffY, 29), bboxOf(cuffX, cuffY, 32), CREAM);
  fill(minus(circle(cuffX, cuffY, 29), circle(cuffX, cuffY, 22)),
    bboxOf(cuffX, cuffY, 32), hex("#e8d3ae"));
}
// one hand on hip, chest out: the loaf is hoisted one-handed like a trophy
arm([[300, 640], [220, 662], [236, 728], [302, 744]], 278, 740);
arm([[498, 632], [612, 586], [716, 518], [788, 468]], 762, 478);
// mitten hands are drawn after the loaf so the grip reads over the crust
function hand(handX: number, handY: number): void {
  fill(ellipse(handX, handY, 40, 34, -12), bboxOf(handX, handY, 46), INK);
  fill(ellipse(handX, handY - 3, 33, 27, -12), bboxOf(handX, handY, 40), hex("#ffe3c2"));
  for (const [fx, fy] of [[-24, -22], [-4, -30], [17, -26]] as const) {
    fill(circle(handX + fx, handY + fy, 13), bboxOf(handX + fx, handY + fy, 15), INK);
    fill(circle(handX + fx, handY + fy - 2, 9.5), bboxOf(handX + fx, handY + fy, 12), hex("#ffe3c2"));
  }
}

// ---------- head: big, earnest, gazing up at the loaf ----------
const headCx = 392, headCy = 468;
// ear knobs
for (const ex of [headCx - 168, headCx + 168]) {
  fill(circle(ex, headCy + 6, 34), bboxOf(ex, headCy + 6, 37), INK);
  fill(circle(ex, headCy + 6, 26), bboxOf(ex, headCy + 6, 29), CORAL);
  fill(circle(ex, headCy + 6, 11), bboxOf(ex, headCy + 6, 13), CORAL_D);
}
fill(rrect(headCx, headCy, 338, 292, 118, -3), [210, 310, 580, 630], INK);
fill(rrect(headCx, headCy, 320, 274, 108, -3), [210, 310, 580, 630],
  (x, y) => mix(hex("#a5e0d2"), MINT, clamp01((y - 330) / 280)));
// cream face screen
fill(rrect(headCx, headCy + 8, 272, 222, 92, -3), [246, 352, 542, 596],
  (x, y) => mix(hex("#fffaf0"), hex("#ffeeda"), clamp01((y - 360) / 220)));
fill(minus(rrect(headCx, headCy + 8, 272, 222, 92, -3), rrect(headCx, headCy + 8, 258, 208, 86, -3)),
  [246, 352, 542, 596], hex("#f0dcba"));

// eyes: huge, pupils up and to the right toward the loaf, starry highlights
function eye(cx: number, cy: number): void {
  fill(ellipse(cx, cy, 34, 44), bboxOf(cx, cy, 48), hex("#3a2415"));
  fill(ellipse(cx + 9, cy - 13, 15, 19), bboxOf(cx + 9, cy - 13, 22), hex("#5a3a22"));
  fill(circle(cx + 13, cy - 20, 10), bboxOf(cx + 13, cy - 20, 12), hex("#ffffff"));
  fill(circle(cx - 8, cy + 14, 5.5), bboxOf(cx - 8, cy + 14, 7), hex("#ffffff"), 0.9);
}
eye(336, 452);
eye(448, 444);
// raised earnest brows
fill(pathShape(bez([[302, 410], [324, 394], [352, 392], [370, 404]]), 8), [294, 384, 378, 418], INK);
fill(pathShape(bez([[416, 402], [440, 386], [468, 386], [484, 398]]), 8), [408, 378, 492, 410], INK);
// rosy cheeks, one dusted with flour
fill(ellipse(296, 520, 30, 17, -8), bboxOf(296, 520, 34), hex("#ffb59d"), 0.85);
fill(ellipse(492, 512, 30, 17, 8), bboxOf(492, 512, 34), hex("#ffb59d"), 0.85);
// proud open smile with a little tongue
const mouth = inter(ellipse(394, 512, 46, 40), rrect(394, 534, 110, 56, 10));
fill(mouth, [344, 500, 446, 566], hex("#7a3b26"));
fill(inter(ellipse(394, 548, 30, 17), mouth), [360, 526, 430, 566], hex("#f28b82"));
fill(pathShape(bez([[350, 508], [372, 534], [416, 534], [438, 506]]), 7), [342, 498, 446, 544], INK);
// flour blob on the nose bridge and forehead
fill(ellipse(394, 486, 15, 9, -10), bboxOf(394, 486, 18), hex("#ffffff"), 0.92);
fill(ellipse(318, 392, 26, 13, -18), bboxOf(318, 392, 30), hex("#ffffff"), 0.75);

// chef hat, knocked crooked to the left, floury
const hatTilt = -14;
fill(union(
  ellipse(300, 322, 86, 62, hatTilt),
  ellipse(366, 300, 74, 66, hatTilt),
  ellipse(252, 352, 58, 46, hatTilt),
), [170, 220, 460, 420], INK);
fill(union(
  ellipse(300, 322, 76, 53, hatTilt),
  ellipse(366, 300, 65, 57, hatTilt),
  ellipse(252, 352, 49, 38, hatTilt),
), [170, 220, 460, 420], (x, y) => mix(hex("#ffffff"), hex("#f1e4cc"), clamp01((y - 240) / 170)));
fill(rrect(322, 384, 196, 52, 20, hatTilt), [210, 330, 440, 440], INK);
fill(rrect(322, 384, 184, 42, 16, hatTilt), [210, 330, 440, 440], CREAM);
fill(pathShape(bez([[258, 392], [322, 404], [388, 388], [410, 376]]), 4), [250, 368, 418, 412], hex("#e3cfa6"));
// flour smear across the hat band
fill(ellipse(300, 378, 44, 12, hatTilt), bboxOf(300, 378, 48), hex("#ffffff"), 0.9);

// ---------- THE LOAF, hoisted high ----------
fill(loafParts(1.045), [300, 80, 980, 500], INK);
fill(loaf, [300, 80, 980, 500], (x, y) => {
  // golden crust: pale gold on top, deep amber in the sagging belly
  const t = clamp01((y - 118) / 330);
  let c = mix(hex("#f0b45e"), hex("#c97a2e"), t);
  const glow = clamp01(1 - Math.hypot(x - 600, y - 188) / 380);
  c = mix(c, hex("#f8cd82"), glow * 0.55);
  return c;
});
// darker toasted underside
fill(inter(loaf, ellipse(670, 440, 300, 90, -4)), [340, 350, 960, 500], hex("#a85f22"), 0.55);
// flour dusting patches on the crust
for (const [fx, fy, frx, fry, fd] of [
  [540, 164, 92, 30, -12], [740, 186, 78, 34, 10], [448, 232, 52, 22, -16], [840, 272, 46, 26, 18],
] as const)
  fill(inter(loaf, ellipse(fx, fy, frx, fry, fd)), bboxOf(fx, fy, frx + 4), hex("#fdf3df"), 0.5);
// score slashes: three pale ears, comically uneven, following the tilt
function slash(cx: number, cy: number, len: number, deg: number): void {
  const a = (deg * Math.PI) / 180;
  const dx = Math.cos(a) * len / 2, dy = Math.sin(a) * len / 2;
  fill(capsule(cx - dx, cy - dy + 7, cx + dx, cy + dy + 7, 15), bboxOf(cx, cy, len / 2 + 24), hex("#9c5a20"), 0.65);
  fill(capsule(cx - dx, cy - dy, cx + dx, cy + dy, 14), bboxOf(cx, cy, len / 2 + 22),
    (x, y) => mix(hex("#ffe9bd"), hex("#f7d493"), clamp01((y - (cy - 16)) / 32)));
  fill(capsule(cx - dx * 0.7, cy - dy * 0.7 - 6, cx + dx * 0.7, cy + dy * 0.7 - 6, 6),
    bboxOf(cx, cy, len / 2 + 16), hex("#fff6dd"), 0.9);
}
slash(502, 206, 118, -24);
slash(652, 180, 168, -18);
slash(806, 232, 96, -6);
// one heroic bubble blister on the bulge
fill(circle(870, 356, 21), bboxOf(870, 356, 24), hex("#b06a26"), 0.7);
fill(circle(864, 348, 8), bboxOf(864, 348, 10), hex("#f8cd82"), 0.9);
// gripping hand over the crust, fingers curled on top of the loaf edge;
// the other mitten rests on the hip
hand(802, 452);
hand(316, 742);

// steam curls rising off the loaf, one shaped like a heart-ish loop
function steam(cx: number, cy: number, s: number, alpha: number): void {
  const pts = bez([[cx, cy], [cx - 34 * s, cy - 44 * s], [cx + 36 * s, cy - 78 * s], [cx - 6 * s, cy - 122 * s]], 36);
  fill(pathShape(pts, 11 * s), [cx - 60 * s, cy - 140 * s, cx + 60 * s, cy + 14], hex("#ffffff"), alpha);
}
steam(540, 118, 0.9, 0.75);
steam(700, 100, 1.1, 0.85);
steam(848, 166, 0.8, 0.65);

// sparkles of pride around the loaf
function sparkle(cx: number, cy: number, r: number, col: RGB): void {
  const pts: [number, number][] = [];
  for (let k = 0; k < 8; k++) {
    const a = (k * Math.PI) / 4 - Math.PI / 2;
    const rr = k % 2 === 0 ? r : r * 0.32;
    pts.push([cx + Math.cos(a) * rr, cy + Math.sin(a) * rr]);
  }
  fill(poly(pts), bboxOf(cx, cy, r + 2), col, 0.95);
}
sparkle(330, 196, 30, hex("#f7b733"));
sparkle(916, 150, 36, hex("#f7b733"));
sparkle(946, 330, 24, hex("#ffffff"));
sparkle(286, 330, 20, hex("#ffffff"));
sparkle(612, 84, 22, hex("#f7b733"));

// ---------- flour everywhere: the evidence of effort ----------
// tipped flour sack, bottom right, spilling a white pile
fill(ellipse(838, 872, 118, 26), [714, 842, 962, 902], hex("#ffffff"), 0.92);
fill(ellipse(792, 858, 66, 20), [720, 834, 866, 882], hex("#fffaf0"));
const sack = union(rrect(862, 786, 128, 142, 34, 10), ellipse(862, 724, 58, 30, 10));
fill(sack, [786, 688, 946, 866], INK);
fill(union(rrect(862, 786, 116, 130, 30, 10), ellipse(862, 726, 50, 24, 10)),
  [786, 688, 946, 866], (x, y) => mix(hex("#e8cf9f"), hex("#d3ae72"), clamp01((y - 700) / 160)));
fill(ellipse(862, 722, 44, 18, 10), bboxOf(862, 722, 50), hex("#ffffff"));
fill(rrect(862, 796, 84, 58, 10, 10), [812, 762, 914, 834], hex("#f7ead2"));
fill(pathShape(bez([[862, 820], [860, 800], [863, 788], [862, 778]]), 3), [848, 772, 876, 826], hex("#c98a2e"));
for (const [gx, gy, gd] of [[852, 790, -38], [872, 790, 38]] as const)
  fill(ellipse(gx, gy, 9, 4.5, gd), bboxOf(gx, gy, 12), GOLD);
// rolling pin resting on the table, left
fill(capsule(96, 884, 268, 852, 21), [70, 824, 296, 912], INK);
fill(capsule(96, 884, 268, 852, 14), [70, 824, 296, 912],
  (x, y) => mix(hex("#e3b87e"), hex("#c99a5b"), clamp01((y - 838) / 56)));
fill(capsule(70, 890, 98, 884, 9), [56, 868, 112, 904], hex("#a8743c"));
fill(capsule(266, 852, 294, 846, 9), [254, 832, 308, 866], hex("#a8743c"));
// flour pile and handprint smears on the table
fill(ellipse(560, 884, 92, 18), [462, 862, 658, 906], hex("#ffffff"), 0.8);
fill(ellipse(180, 918, 60, 12), [114, 902, 248, 934], hex("#ffffff"), 0.55);

// flour dust on the robot: apron smears, cheek, arms, shoes
for (const [fx, fy, frx, fry, fd, fa] of [
  [340, 700, 40, 17, -14, 0.55], [452, 660, 30, 14, 12, 0.5], [392, 806, 44, 13, -4, 0.5],
  [300, 540, 24, 11, -20, 0.45], [338, 852, 24, 8, -3, 0.55], [700, 512, 28, 11, -24, 0.4],
  [366, 728, 26, 11, 8, 0.45], [428, 694, 20, 9, -10, 0.4],
] as const)
  fill(ellipse(fx, fy, frx, fry, fd), bboxOf(fx, fy, frx + 4), hex("#ffffff"), fa);
// a clear little handprint on the apron
fill(ellipse(452, 726, 17, 20, 10), bboxOf(452, 726, 24), hex("#ffffff"), 0.9);
for (const [hx, hy] of [[434, 700], [448, 694], [463, 696], [475, 704]] as const)
  fill(ellipse(hx, hy, 6.5, 11, 8), bboxOf(hx, hy, 14), hex("#ffffff"), 0.9);

// airborne flour motes drifting around robot and loaf
for (let i = 0; i < 130; i++) {
  const cx = 180 + rnd() * 700, cy = 120 + rnd() * 680;
  const r = 2 + rnd() * 5;
  fill(circle(cx, cy, r), bboxOf(cx, cy, r + 2), hex("#ffffff"), 0.35 + rnd() * 0.5);
}
// a few bigger soft puffs near the loaf's shy end
for (const [px, py, pr] of [[356, 420, 22], [322, 452, 15], [880, 470, 18], [908, 440, 12]] as const)
  fill(circle(px, py, pr), bboxOf(px, py, pr + 2), hex("#ffffff"), 0.4);

// gentle vignette to finish
for (let y = 0; y < H; y++) {
  for (let x = 0; x < W; x++) {
    const d = Math.hypot(x - 512, y - 500) / 780;
    const v = 1 - 0.16 * clamp01(d - 0.55) ** 1.5;
    const i = (y * W + x) * 3;
    buf[i] *= v; buf[i + 1] *= v; buf[i + 2] *= v;
  }
}

// ---------- PNG encoder (stdlib only) ----------
const crcTable = new Int32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  crcTable[n] = c;
}
function crc32(data: Buffer): number {
  let c = 0xffffffff;
  for (let i = 0; i < data.length; i++) c = crcTable[(c ^ data[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}
function chunk(type: string, data: Buffer): Buffer {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length);
  const body = Buffer.concat([Buffer.from(type, "ascii"), data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body));
  return Buffer.concat([len, body, crc]);
}
const raw = Buffer.alloc(H * (1 + W * 3));
for (let y = 0; y < H; y++) {
  raw[y * (1 + W * 3)] = 0;
  for (let x = 0; x < W; x++) {
    const si = (y * W + x) * 3, di = y * (1 + W * 3) + 1 + x * 3;
    raw[di] = Math.round(Math.max(0, Math.min(255, buf[si])));
    raw[di + 1] = Math.round(Math.max(0, Math.min(255, buf[si + 1])));
    raw[di + 2] = Math.round(Math.max(0, Math.min(255, buf[si + 2])));
  }
}
const ihdr = Buffer.alloc(13);
ihdr.writeUInt32BE(W, 0);
ihdr.writeUInt32BE(H, 4);
ihdr[8] = 8; // bit depth
ihdr[9] = 2; // colour type RGB
const png = Buffer.concat([
  Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
  chunk("IHDR", ihdr),
  chunk("IDAT", deflateSync(raw, { level: 9 })),
  chunk("IEND", Buffer.alloc(0)),
]);

const out = process.env.OUTPUT_PATH || "/output/entry.png";
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, png);
console.log(`wrote ${out} (${png.length} bytes, ${W}x${H})`);
