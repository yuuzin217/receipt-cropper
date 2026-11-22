'use strict';

// receipt-cropper MVP (Issue #1)
// 撮影後の静止画に対して四隅検出 -> 台形補正 -> 四隅ドラッグ微調整 -> ダウンロード。
// 処理はすべて端末内で行い、画像を外部送信しない。
// 検出・補正は純 JS 実装（外部エンジンなし）。OpenCV.js は iPhone で
// 初期化が完了しなかったため廃止した（2026-11-21 実機検証）。

const MAX_DETECT_DIM = 1000; // 検出時に縮小する最大辺
const MAX_PREVIEW_DIM = 1000; // プレビュー補正の最大辺
const MAX_OUT_DIM = 2400;    // 保存時の出力の最大辺

const els = {
  status: document.getElementById('engineStatus'),
  inputCamera: document.getElementById('inputCamera'),
  inputFile: document.getElementById('inputFile'),
  editor: document.getElementById('editorSection'),
  empty: document.getElementById('emptySection'),
  img: document.getElementById('sourceImg'),
  overlay: document.getElementById('overlay'),
  quad: document.getElementById('quad'),
  handles: Array.from(document.querySelectorAll('#overlay .handle')),
  btnRedetect: document.getElementById('btnRedetect'),
  btnReset: document.getElementById('btnReset'),
  detectMsg: document.getElementById('detectMsg'),
  mode: document.getElementById('modeSelect'),
  result: document.getElementById('resultCanvas'),
  download: document.getElementById('btnDownload'),
};

const state = {
  imgLoaded: false,
  W: 0,
  H: 0,
  corners: null, // [{x,y} x4] 元画像座標, 順序は TL,TR,BR,BL
  srcCanvas: document.createElement('canvas'), // 元解像度
  srcData: null, // 元解像度の ImageData（補正のサンプリング用に保持）
  colorCanvas: document.createElement('canvas'), // プレビュー補正後のカラー結果
  warpQueued: false,
};

els.status.textContent = '自動検出が使えます（端末内処理・読み込み不要）';
els.status.className = 'status ready';

// === PURE BEGIN ===
// 純粋関数群（DOM 非依存）。Node ハーネスからもそのまま検証する。

function orderPoints(pts) {
  // 重心まわりの角度順（画像座標では時計回り）に並べ、和が最小の点を TL とする。
  // sum/diff の独立選択だと45度傾きで同点タイになり同じ頂点を二重に選ぶため、
  // 角度順で必ず相異なる4頂点の巡回順を作る。
  const cx = pts.reduce((s, p) => s + p.x, 0) / pts.length;
  const cy = pts.reduce((s, p) => s + p.y, 0) / pts.length;
  const sorted = pts.slice().sort(
    (a, b) => Math.atan2(a.y - cy, a.x - cx) - Math.atan2(b.y - cy, b.x - cx),
  );
  let start = 0;
  for (let i = 1; i < sorted.length; i++) {
    if (sorted[i].x + sorted[i].y < sorted[start].x + sorted[start].y) start = i;
  }
  return sorted.map((_, i) => sorted[(start + i) % sorted.length]);
}

function quadArea(pts) {
  let a = 0;
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i], q = pts[(i + 1) % pts.length];
    a += p.x * q.y - q.x * p.y;
  }
  return Math.abs(a) / 2;
}

// 分離型ボックスぼかし（src: Float32Array, 半径 r）
function boxBlur(src, w, h, r) {
  const tmp = new Float32Array(src.length);
  const out = new Float32Array(src.length);
  const win = 2 * r + 1;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let acc = 0;
    for (let i = -r; i <= r; i++) acc += src[row + Math.min(w - 1, Math.max(0, i))];
    for (let x = 0; x < w; x++) {
      tmp[row + x] = acc / win;
      const xa = Math.max(0, x - r), xb = Math.min(w - 1, x + r + 1);
      acc += src[row + xb] - src[row + xa];
    }
  }
  for (let x = 0; x < w; x++) {
    let acc = 0;
    for (let i = -r; i <= r; i++) acc += tmp[Math.min(h - 1, Math.max(0, i)) * w + x];
    for (let y = 0; y < h; y++) {
      out[y * w + x] = acc / win;
      const ya = Math.max(0, y - r), yb = Math.min(h - 1, y + r + 1);
      acc += tmp[yb * w + x] - tmp[ya * w + x];
    }
  }
  return out;
}

// 3x3 膨張/収縮（mask: Uint8Array 0/1）
function dilate3(mask, w, h) {
  const out = new Uint8Array(mask.length);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let v = 0;
      for (let dy = -1; dy <= 1 && !v; dy++) {
        const yy = y + dy; if (yy < 0 || yy >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx; if (xx < 0 || xx >= w) continue;
          if (mask[yy * w + xx]) { v = 1; break; }
        }
      }
      out[y * w + x] = v;
    }
  }
  return out;
}
function erode3(mask, w, h) {
  const out = new Uint8Array(mask.length);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let v = 1;
      for (let dy = -1; dy <= 1 && v; dy++) {
        const yy = y + dy; if (yy < 0 || yy >= h) { v = 0; break; }
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx; if (xx < 0 || xx >= w) { v = 0; break; }
          if (!mask[yy * w + xx]) { v = 0; break; }
        }
      }
      out[y * w + x] = v;
    }
  }
  return out;
}

// 最大連結成分を返す（{mask, area}）。成分が無ければ null。
function largestComponent(mask, w, h) {
  const labels = new Int32Array(mask.length);
  const stack = new Int32Array(mask.length);
  let bestLabel = 0, bestArea = 0, label = 0;
  for (let i = 0; i < mask.length; i++) {
    if (!mask[i] || labels[i]) continue;
    label++;
    let sp = 0, area = 0;
    stack[sp++] = i; labels[i] = label;
    while (sp > 0) {
      const cur = stack[--sp];
      area++;
      const cx = cur % w, cy = (cur / w) | 0;
      if (cx > 0 && mask[cur - 1] && !labels[cur - 1]) { labels[cur - 1] = label; stack[sp++] = cur - 1; }
      if (cx < w - 1 && mask[cur + 1] && !labels[cur + 1]) { labels[cur + 1] = label; stack[sp++] = cur + 1; }
      if (cy > 0 && mask[cur - w] && !labels[cur - w]) { labels[cur - w] = label; stack[sp++] = cur - w; }
      if (cy < h - 1 && mask[cur + w] && !labels[cur + w]) { labels[cur + w] = label; stack[sp++] = cur + w; }
    }
    if (area > bestArea) { bestArea = area; bestLabel = label; }
  }
  if (!bestLabel) return null;
  const out = new Uint8Array(mask.length);
  for (let i = 0; i < mask.length; i++) if (labels[i] === bestLabel) out[i] = 1;
  return { mask: out, area: bestArea };
}

function boundaryPoints(mask, w, h) {
  const pts = [];
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      if (!mask[y * w + x]) continue;
      if (x === 0 || y === 0 || x === w - 1 || y === h - 1 ||
          !mask[y * w + x - 1] || !mask[y * w + x + 1] ||
          !mask[(y - 1) * w + x] || !mask[(y + 1) * w + x]) {
        pts.push({ x, y });
      }
    }
  }
  return pts;
}

// Andrew's monotone chain（反時計回りの凸包）
function convexHull(points) {
  const pts = points.slice().sort((a, b) => a.x - b.x || a.y - b.y);
  if (pts.length < 3) return pts;
  const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
  const lower = [], upper = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  for (let i = pts.length - 1; i >= 0; i--) {
    const p = pts[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  lower.pop(); upper.pop();
  return lower.concat(upper);
}

// 開ポリラインの Douglas-Peucker 簡略化
function approxChain(chain, eps) {
  const keep = new Uint8Array(chain.length);
  keep[0] = 1; keep[chain.length - 1] = 1;
  const seg = (a, b) => {
    const pa = chain[a], pb = chain[b];
    let dmax = 0, idx = -1;
    const dx = pb.x - pa.x, dy = pb.y - pa.y;
    const len = Math.hypot(dx, dy) || 1;
    for (let i = a + 1; i < b; i++) {
      const p = chain[i];
      const d = Math.abs((p.x - pa.x) * dy - (p.y - pa.y) * dx) / len;
      if (d > dmax) { dmax = d; idx = i; }
    }
    if (idx >= 0 && dmax > eps) { keep[idx] = 1; seg(a, idx); seg(idx, b); }
  };
  seg(0, chain.length - 1);
  return chain.filter((_, i) => keep[i]);
}

// 閉ポリゴン（リング）の簡略化: 最遠点で2本のチェーンに割ってから DP する
function approxPolygon(poly, eps) {
  if (poly.length < 4) return poly.slice();
  let far = 0, fd = -1;
  for (let i = 1; i < poly.length; i++) {
    const d = (poly[i].x - poly[0].x) ** 2 + (poly[i].y - poly[0].y) ** 2;
    if (d > fd) { fd = d; far = i; }
  }
  const r1 = approxChain(poly.slice(0, far + 1), eps);
  const r2 = approxChain(poly.slice(far).concat([poly[0]]), eps);
  return r1.slice(0, -1).concat(r2.slice(0, -1));
}

// 5点以上残った場合の保険: 隣接三角形の面積が最小の頂点を順に落として4点にする
function reduceToQuad(pts) {
  const arr = pts.slice();
  while (arr.length > 4) {
    let minI = -1, minA = Infinity;
    for (let i = 0; i < arr.length; i++) {
      const a = arr[(i + arr.length - 1) % arr.length], b = arr[i], c = arr[(i + 1) % arr.length];
      const area = Math.abs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)) / 2;
      if (area < minA) { minA = area; minI = i; }
    }
    arr.splice(minI, 1);
  }
  return arr;
}

function quadFromMask(mask, w, h) {
  const comp = largestComponent(mask, w, h);
  if (!comp || comp.area < w * h * 0.06) return null;
  const bpts = boundaryPoints(comp.mask, w, h);
  if (bpts.length < 20) return null;
  // ハル計算を軽くするため境界点を間引く
  const step = Math.max(1, Math.floor(bpts.length / 4000));
  const sampled = [];
  for (let i = 0; i < bpts.length; i += step) sampled.push(bpts[i]);
  const hull = convexHull(sampled);
  if (hull.length < 4) return null;
  let peri = 0;
  for (let i = 0; i < hull.length; i++) {
    const a = hull[i], b = hull[(i + 1) % hull.length];
    peri += Math.hypot(b.x - a.x, b.y - a.y);
  }
  let coarse = null;
  for (const epsFrac of [0.01, 0.015, 0.02, 0.03, 0.045, 0.06]) {
    const approx = approxPolygon(hull, epsFrac * peri);
    if (approx.length === 4) return orderPoints(approx);
    if (approx.length < 4) break;
    coarse = approx;
  }
  if (coarse && coarse.length >= 5 && coarse.length <= 8) {
    return orderPoints(reduceToQuad(coarse));
  }
  if (hull.length >= 5 && hull.length <= 10) {
    return orderPoints(reduceToQuad(hull));
  }
  return null;
}

function quadSanity(quad, w, h) {
  const areaRatio = quadArea(quad) / (w * h);
  if (areaRatio < 0.10 || areaRatio > 0.97) return -1;
  // 凸性と内角
  let sign = 0;
  for (let i = 0; i < 4; i++) {
    const a = quad[i], b = quad[(i + 1) % 4], c = quad[(i + 2) % 4];
    const cr = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x);
    if (cr !== 0) {
      if (sign === 0) sign = Math.sign(cr);
      else if (Math.sign(cr) !== sign) return -1;
    }
    const v1x = a.x - b.x, v1y = a.y - b.y, v2x = c.x - b.x, v2y = c.y - b.y;
    const cos = (v1x * v2x + v1y * v2y) / ((Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y)) || 1);
    const ang = Math.acos(Math.min(1, Math.max(-1, cos))) * 180 / Math.PI;
    if (ang < 40 || ang > 140) return -1;
  }
  return areaRatio;
}

// 候補の辺が実在のエッジにどれだけ支持されているか（0..1）
function edgeSupport(quad, mag, w, h, thr) {
  let hit = 0, total = 0;
  for (let e = 0; e < 4; e++) {
    const a = quad[e], b = quad[(e + 1) % 4];
    const len = Math.hypot(b.x - a.x, b.y - a.y);
    const steps = Math.max(2, Math.floor(len / 4));
    for (let s = 0; s <= steps; s++) {
      const x = Math.round(a.x + (b.x - a.x) * s / steps);
      const y = Math.round(a.y + (b.y - a.y) * s / steps);
      let m = 0;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx, yy = y + dy;
          if (xx >= 0 && yy >= 0 && xx < w && yy < h) m = Math.max(m, mag[yy * w + xx]);
        }
      }
      total++;
      if (m > thr) hit++;
    }
  }
  return total ? hit / total : 0;
}

// 選ばれた四角形の各辺を、勾配が最も強い直線位置へ寄せる（エッジスナップ）。
// 辺を法線方向にずらしながら沿線の平均勾配を測り、最良のオフセットを採用する。
// 隣接辺の交点を新しい隅にする。改善しない辺は元のまま。
function refineQuadWithEdges(quad, mag, w, h, edgeThr) {
  const lines = [];
  for (let e = 0; e < 4; e++) {
    const a = quad[e], b = quad[(e + 1) % 4];
    const dx = b.x - a.x, dy = b.y - a.y;
    const len = Math.hypot(dx, dy) || 1;
    const ux = dx / len, uy = dy / len;
    const nx = -uy, ny = ux;
    const maxShift = Math.round(Math.min(w, h) * 0.05);
    const meanAt = (t) => {
      let sum = 0, n = 0;
      const steps = Math.max(4, Math.floor(len / 6));
      for (let s = 0; s <= steps; s++) {
        const x = Math.round(a.x + dx * s / steps + nx * t);
        const y = Math.round(a.y + dy * s / steps + ny * t);
        if (x < 0 || y < 0 || x >= w || y >= h) continue;
        sum += mag[y * w + x]; n++;
      }
      return n ? sum / n : 0;
    };
    let bestT = 0, bestMean = meanAt(0);
    for (let t = -maxShift; t <= maxShift; t += 3) {
      if (t === 0) continue;
      const m = meanAt(t);
      if (m > bestMean) { bestMean = m; bestT = t; }
    }
    const keep = bestMean >= Math.max(edgeThr * 0.8, bestMean * 0) && bestT !== 0 ? bestT : 0;
    lines.push({ px: a.x + nx * keep, py: a.y + ny * keep, ux, uy });
  }
  const intersect = (l1, l2) => {
    const den = l1.ux * l2.uy - l1.uy * l2.ux;
    if (Math.abs(den) < 1e-9) return null;
    const dx = l2.px - l1.px, dy = l2.py - l1.py;
    const s = (dx * l2.uy - dy * l2.ux) / den;
    return { x: l1.px + l1.ux * s, y: l1.py + l1.uy * s };
  };
  const out = [];
  for (let i = 0; i < 4; i++) {
    const prev = lines[(i + 3) % 4], cur = lines[i];
    const p = intersect(prev, cur);
    if (!p) return quad;
    // 元の隅から大きく離れる交点は信用しない
    if (Math.hypot(p.x - quad[i].x, p.y - quad[i].y) > Math.min(w, h) * 0.12) return quad;
    out.push(p);
  }
  return out;
}

// gray: Uint8Array（作業サイズ）。四隅（作業座標）か null を返す。
function detectQuadFromGray(gray, w, h) {
  const base = boxBlur(Float32Array.from(gray), w, h, 2);

  // Sobel 勾配とその Otsu しきい値（候補生成と辺の支持度計算で共用）
  const mag = new Float32Array(w * h);
  const hist = new Float64Array(256);
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const gx = -base[i - w - 1] - 2 * base[i - 1] - base[i + w - 1]
                 + base[i - w + 1] + 2 * base[i + 1] + base[i + w + 1];
      const gy = -base[i - w - 1] - 2 * base[i - w] - base[i - w + 1]
                 + base[i + w - 1] + 2 * base[i + w] + base[i + w + 1];
      const m = Math.min(255, Math.hypot(gx, gy) / 4);
      mag[i] = m;
      hist[m | 0]++;
    }
  }
  const total = w * h;
  let sumAll = 0;
  for (let i = 0; i < 256; i++) sumAll += i * hist[i];
  let sumB = 0, wB = 0, best = -1, otsuThr = 40;
  for (let i = 0; i < 256; i++) {
    wB += hist[i]; sumB += i * hist[i];
    if (wB === 0 || total - wB === 0) continue;
    const mB = sumB / wB, mF = (sumAll - sumB) / (total - wB);
    const between = wB * (total - wB) * (mB - mF) * (mB - mF);
    if (between > best) { best = between; otsuThr = i; }
  }
  const edgeThr = Math.max(otsuThr, 24);

  const candidates = [];
  const consider = (q) => {
    if (!q) return;
    const areaRatio = quadSanity(q, w, h);
    if (areaRatio <= 0) return;
    const sup = edgeSupport(q, mag, w, h, edgeThr);
    if (sup < 0.25) return; // 辺の実在が弱すぎる候補は漏れ・誤検出として捨てる
    candidates.push({ q, score: areaRatio * (0.35 + 0.65 * sup) });
  };

  // 候補A: 紙は局所背景より明るい（適応しきい値）
  const bg = boxBlur(base, w, h, Math.max(10, Math.round(w / 9)));
  for (const off of [5, 9, 13]) {
    let mask = new Uint8Array(w * h);
    for (let i = 0; i < mask.length; i++) mask[i] = base[i] > bg[i] + off ? 1 : 0;
    mask = erode3(erode3(dilate3(dilate3(mask, w, h), w, h), w, h), w, h);
    consider(quadFromMask(mask, w, h));
  }

  // 候補B: エッジの最大ループ
  let emask = new Uint8Array(w * h);
  for (let i = 0; i < emask.length; i++) emask[i] = mag[i] > edgeThr ? 1 : 0;
  emask = dilate3(emask, w, h);
  consider(quadFromMask(emask, w, h));

  if (!candidates.length) return null;
  candidates.sort((a, b) => b.score - a.score);
  const winner = candidates[0].q;
  const refined = refineQuadWithEdges(winner, mag, w, h, edgeThr);
  if (refined !== winner && quadSanity(refined, w, h) > 0) {
    const supBefore = edgeSupport(winner, mag, w, h, edgeThr);
    const supAfter = edgeSupport(refined, mag, w, h, edgeThr);
    if (supAfter >= supBefore) return refined;
  }
  return winner;
}

// 8x8 連立方程式を解く（ガウス消去）
function solve8(A, b) {
  const n = 8;
  const M = A.map((row, i) => row.concat(b[i]));
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    if (Math.abs(M[piv][col]) < 1e-12) return null;
    [M[col], M[piv]] = [M[piv], M[col]];
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col] / M[col][col];
      for (let c = col; c <= n; c++) M[r][c] -= f * M[col][c];
    }
  }
  return M.map((row, i) => row[n] / row[i]);
}

// dst(出力) -> src(入力) のホモグラフィ（逆写像用）
function homographyDstToSrc(srcQuad, dstW, dstH) {
  const dst = [
    { x: 0, y: 0 }, { x: dstW - 1, y: 0 },
    { x: dstW - 1, y: dstH - 1 }, { x: 0, y: dstH - 1 },
  ];
  const A = [], b = [];
  for (let i = 0; i < 4; i++) {
    const { x, y } = dst[i], { x: sx, y: sy } = srcQuad[i];
    A.push([x, y, 1, 0, 0, 0, -sx * x, -sx * y]); b.push(sx);
    A.push([0, 0, 0, x, y, 1, -sy * x, -sy * y]); b.push(sy);
  }
  const hh = solve8(A, b);
  if (!hh) return null;
  return [hh[0], hh[1], hh[2], hh[3], hh[4], hh[5], hh[6], hh[7], 1];
}

// RGBA をホモグラフィで補正する。範囲外は白。
function warpImageData(src, sw, sh, srcQuad, outW, outH) {
  const H = homographyDstToSrc(srcQuad, outW, outH);
  if (!H) return null;
  const out = new Uint8ClampedArray(outW * outH * 4);
  const [a, b, c, d, e, f, g, hh] = H;
  for (let y = 0; y < outH; y++) {
    for (let x = 0; x < outW; x++) {
      const den = g * x + hh * y + 1;
      const sx = (a * x + b * y + c) / den;
      const sy = (d * x + e * y + f) / den;
      const o = (y * outW + x) * 4;
      if (sx < 0 || sy < 0 || sx > sw - 1 || sy > sh - 1) {
        out[o] = out[o + 1] = out[o + 2] = 255; out[o + 3] = 255;
        continue;
      }
      const x0 = sx | 0, y0 = sy | 0;
      const x1 = Math.min(x0 + 1, sw - 1), y1 = Math.min(y0 + 1, sh - 1);
      const fx = sx - x0, fy = sy - y0;
      const i00 = (y0 * sw + x0) * 4, i10 = (y0 * sw + x1) * 4;
      const i01 = (y1 * sw + x0) * 4, i11 = (y1 * sw + x1) * 4;
      for (let ch = 0; ch < 4; ch++) {
        const top = src[i00 + ch] * (1 - fx) + src[i10 + ch] * fx;
        const bot = src[i01 + ch] * (1 - fx) + src[i11 + ch] * fx;
        out[o + ch] = top * (1 - fy) + bot * fy;
      }
    }
  }
  return out;
}
// === PURE END ===

// ---------- 画像読み込み ----------
function onFileChosen(file) {
  if (!file) return;
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    state.W = img.naturalWidth;
    state.H = img.naturalHeight;
    state.imgLoaded = true;
    state.srcCanvas.width = state.W;
    state.srcCanvas.height = state.H;
    const sctx = state.srcCanvas.getContext('2d', { willReadFrequently: true });
    sctx.drawImage(img, 0, 0);
    state.srcData = sctx.getImageData(0, 0, state.W, state.H);
    els.img.src = url;
    els.overlay.setAttribute('viewBox', `0 0 ${state.W} ${state.H}`);
    els.editor.hidden = false;
    els.empty.hidden = true;
    state.corners = defaultCorners();
    drawOverlay();
    scheduleWarp();
    els.detectMsg.textContent = '自動検出しています…';
    setTimeout(runDetect, 30);
  };
  img.onerror = () => {
    URL.revokeObjectURL(url);
    els.detectMsg.textContent = '画像を読み込めませんでした。別の写真で試してください。';
  };
  img.src = url;
}

function defaultCorners() {
  const mx = state.W * 0.08, my = state.H * 0.08;
  return [
    { x: mx, y: my },
    { x: state.W - mx, y: my },
    { x: state.W - mx, y: state.H - my },
    { x: mx, y: state.H - my },
  ];
}

// ---------- 四隅の自動検出（純 JS） ----------
function runDetect() {
  const scale = Math.min(1, MAX_DETECT_DIM / Math.max(state.W, state.H));
  const dw = Math.round(state.W * scale), dh = Math.round(state.H * scale);
  const small = document.createElement('canvas');
  small.width = dw; small.height = dh;
  const ctx = small.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(state.srcCanvas, 0, 0, dw, dh);
  const data = ctx.getImageData(0, 0, dw, dh).data;
  const gray = new Uint8Array(dw * dh);
  for (let i = 0, j = 0; i < gray.length; i++, j += 4) {
    gray[i] = (data[j] * 299 + data[j + 1] * 587 + data[j + 2] * 114) / 1000;
  }
  let quad = null;
  try {
    quad = detectQuadFromGray(gray, dw, dh);
  } catch (e) {
    console.warn('detect failed', e);
  }
  if (quad) {
    state.corners = quad.map(p => ({ x: p.x / scale, y: p.y / scale }));
    els.detectMsg.textContent = '自動検出しました。ずれている隅があればドラッグで直してください。';
  } else {
    els.detectMsg.textContent = '自動検出できませんでした。枠を手で合わせてください。';
  }
  drawOverlay();
  scheduleWarp();
}

// ---------- オーバーレイ表示とドラッグ ----------
function drawOverlay() {
  if (!state.corners) return;
  els.quad.setAttribute('points', state.corners.map(p => `${p.x},${p.y}`).join(' '));
  const r = Math.max(state.W, state.H) * 0.022;
  els.handles.forEach((h, i) => {
    h.setAttribute('cx', state.corners[i].x);
    h.setAttribute('cy', state.corners[i].y);
    h.setAttribute('r', r);
  });
}

let dragIdx = null;
els.handles.forEach(h => {
  h.addEventListener('pointerdown', e => {
    dragIdx = Number(h.dataset.idx);
    h.setPointerCapture(e.pointerId);
    e.preventDefault();
  });
  h.addEventListener('pointermove', e => {
    if (dragIdx !== Number(h.dataset.idx)) return;
    const rect = els.overlay.getBoundingClientRect();
    const x = (e.clientX - rect.left) * (state.W / rect.width);
    const y = (e.clientY - rect.top) * (state.H / rect.height);
    state.corners[dragIdx] = {
      x: Math.min(Math.max(x, 0), state.W),
      y: Math.min(Math.max(y, 0), state.H),
    };
    drawOverlay();
    scheduleWarp();
  });
  const end = () => { dragIdx = null; };
  h.addEventListener('pointerup', end);
  h.addEventListener('pointercancel', end);
});

// ---------- 台形補正 ----------
function dist(a, b) { return Math.hypot(a.x - b.x, a.y - b.y); }

function outputSize(cap) {
  const [tl, tr, br, bl] = state.corners;
  const w = Math.max(dist(tl, tr), dist(bl, br));
  const h = Math.max(dist(tl, bl), dist(tr, br));
  const scale = Math.min(1, cap / Math.max(w, h));
  return { w: Math.max(2, Math.round(w * scale)), h: Math.max(2, Math.round(h * scale)) };
}

function scheduleWarp() {
  if (state.warpQueued) return;
  state.warpQueued = true;
  requestAnimationFrame(() => {
    state.warpQueued = false;
    doWarp();
  });
}

function doWarp() {
  if (!state.imgLoaded || !state.corners || !state.srcData) return;
  const { w, h } = outputSize(MAX_PREVIEW_DIM);
  const out = warpImageData(state.srcData.data, state.W, state.H, state.corners, w, h);
  if (!out) return;
  state.colorCanvas.width = w;
  state.colorCanvas.height = h;
  state.colorCanvas.getContext('2d').putImageData(new ImageData(out, w, h), 0, 0);
  renderResult();
}

// ---------- 結果表示（カラー／スキャン風） ----------
function applyMode(canvas) {
  if (els.mode.value !== 'scan') return;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const px = imageData.data;
  for (let i = 0; i < px.length; i += 4) {
    let g = 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
    g = (g - 60) * (255 / 170); // 60..230 を 0..255 に引き伸ばす
    g = g < 0 ? 0 : g > 255 ? 255 : g;
    px[i] = px[i + 1] = px[i + 2] = g;
  }
  ctx.putImageData(imageData, 0, 0);
}

function renderResult() {
  const src = state.colorCanvas;
  els.result.width = src.width;
  els.result.height = src.height;
  const ctx = els.result.getContext('2d');
  ctx.drawImage(src, 0, 0);
  applyMode(els.result);
}

// ---------- イベント ----------
els.inputCamera.addEventListener('change', e => { onFileChosen(e.target.files[0]); e.target.value = ''; });
els.inputFile.addEventListener('change', e => { onFileChosen(e.target.files[0]); e.target.value = ''; });
els.btnRedetect.addEventListener('click', () => {
  els.detectMsg.textContent = '自動検出しています…';
  setTimeout(runDetect, 30);
});
els.btnReset.addEventListener('click', () => {
  state.corners = defaultCorners();
  drawOverlay();
  scheduleWarp();
});
els.mode.addEventListener('change', renderResult);
els.download.addEventListener('click', e => {
  e.preventDefault();
  if (!state.imgLoaded || !state.corners || !state.srcData) return;
  const original = els.download.textContent;
  els.download.textContent = '生成中…';
  setTimeout(() => {
    try {
      const { w, h } = outputSize(MAX_OUT_DIM);
      const out = warpImageData(state.srcData.data, state.W, state.H, state.corners, w, h);
      if (!out) return;
      const canvas = document.createElement('canvas');
      canvas.width = w; canvas.height = h;
      canvas.getContext('2d').putImageData(new ImageData(out, w, h), 0, 0);
      applyMode(canvas);
      canvas.toBlob(blob => {
        if (!blob) return;
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = 'receipt-cropped.jpg';
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 5000);
      }, 'image/jpeg', 0.92);
    } finally {
      els.download.textContent = original;
    }
  }, 30);
});
