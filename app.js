'use strict';

// receipt-cropper MVP (Issue #1)
// 撮影後の静止画に対して四隅検出 -> 台形補正 -> 四隅ドラッグ微調整 -> ダウンロード。
// 処理はすべて端末内で行い、画像を外部送信しない。

const MAX_DETECT_DIM = 1000; // 検出時に縮小する最大辺
const MAX_OUT_DIM = 2400;    // 出力の最大辺（元解像度が大きい場合の上限）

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
  cvReady: false,
  cvFailed: false,
  imgLoaded: false,
  W: 0,
  H: 0,
  corners: null, // [{x,y} x4] 元画像座標, 順序は TL,TR,BR,BL
  srcCanvas: document.createElement('canvas'), // 元解像度
  colorCanvas: document.createElement('canvas'), // 補正後のカラー結果（表示前）
  warpQueued: false,
  downloadUrl: null,
};

// ---------- OpenCV.js の読み込み（失敗しても手動モードで使える） ----------
function loadOpenCV() {
  const script = document.createElement('script');
  script.src = 'https://docs.opencv.org/4.8.0/opencv.js';
  script.async = true;
  script.onload = () => {
    if (typeof cv === 'undefined') return onCvFailed();
    if (cv.getBuildInformation) return onCvReady(); // 既に初期化済みの場合
    cv['onRuntimeInitialized'] = onCvReady;
    // onRuntimeInitialized が発火しないビルドへの保険
    setTimeout(() => { if (!state.cvReady && cv.Mat) onCvReady(); }, 8000);
  };
  script.onerror = onCvFailed;
  document.head.appendChild(script);
  setTimeout(() => { if (!state.cvReady) onCvFailed(); }, 30000);
}
function onCvReady() {
  if (state.cvReady) return;
  state.cvReady = true;
  els.status.textContent = '検出エンジン準備OK（自動検出が使えます）';
  els.status.className = 'status ready';
  if (state.imgLoaded && state.corners) runDetect();
}
function onCvFailed() {
  if (state.cvReady || state.cvFailed) return;
  state.cvFailed = true;
  els.status.textContent = '検出エンジンを読み込めませんでした。手動モード（枠を手で合わせる）で使えます。';
  els.status.className = 'status fallback';
}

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
    state.srcCanvas.getContext('2d').drawImage(img, 0, 0);
    els.img.src = url;
    els.overlay.setAttribute('viewBox', `0 0 ${state.W} ${state.H}`);
    els.editor.hidden = false;
    els.empty.hidden = true;
    state.corners = defaultCorners();
    drawOverlay();
    if (state.cvReady) {
      runDetect();
    } else {
      els.detectMsg.textContent = state.cvFailed
        ? '自動検出は使えません。枠を手で合わせてください。'
        : '検出エンジン読み込み中です。読み込みが終わると自動検出します。それまでの間も枠は手で動かせます。';
      scheduleWarp();
    }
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

// ---------- 四隅の自動検出（OpenCV） ----------
function orderPoints(pts) {
  const sum = pts.map(p => p.x + p.y);
  const diff = pts.map(p => p.y - p.x);
  const tl = pts[sum.indexOf(Math.min(...sum))];
  const br = pts[sum.indexOf(Math.max(...sum))];
  const tr = pts[diff.indexOf(Math.min(...diff))];
  const bl = pts[diff.indexOf(Math.max(...diff))];
  return [tl, tr, br, bl];
}

function runDetect() {
  const found = detectCorners();
  if (found) {
    state.corners = found;
    els.detectMsg.textContent = '自動検出しました。ずれている隅があればドラッグで直してください。';
  } else {
    els.detectMsg.textContent = '自動検出できませんでした。枠を手で合わせてください。';
  }
  drawOverlay();
  scheduleWarp();
}

function detectCorners() {
  if (!state.cvReady) return null;
  const scale = Math.min(1, MAX_DETECT_DIM / Math.max(state.W, state.H));
  const dw = Math.round(state.W * scale), dh = Math.round(state.H * scale);
  const small = document.createElement('canvas');
  small.width = dw; small.height = dh;
  small.getContext('2d').drawImage(state.srcCanvas, 0, 0, dw, dh);

  let src, gray, blur, edges, contours, hierarchy;
  try {
    src = cv.imread(small);
    gray = new cv.Mat();
    cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
    blur = new cv.Mat();
    cv.GaussianBlur(gray, blur, new cv.Size(5, 5), 0);
    edges = new cv.Mat();
    cv.Canny(blur, edges, 50, 150);
    contours = new cv.MatVector();
    hierarchy = new cv.Mat();
    cv.findContours(edges, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

    const candidates = [];
    for (let i = 0; i < contours.size(); i++) {
      const cnt = contours.get(i);
      candidates.push({ cnt, area: cv.contourArea(cnt) });
    }
    candidates.sort((a, b) => b.area - a.area);

    let quad = null;
    for (const { cnt, area } of candidates.slice(0, 5)) {
      if (area < dw * dh * 0.15) break; // 小さすぎる輪郭はレシートではない
      const peri = cv.arcLength(cnt, true);
      const approx = new cv.Mat();
      cv.approxPolyDP(cnt, approx, 0.02 * peri, true);
      if (approx.rows === 4) {
        const d = approx.data32S;
        quad = [0, 1, 2, 3].map(i => ({ x: d[i * 2] / scale, y: d[i * 2 + 1] / scale }));
        approx.delete();
        break;
      }
      approx.delete();
    }
    for (const { cnt } of candidates) cnt.delete();
    return quad ? orderPoints(quad) : null;
  } catch (e) {
    console.warn('detect failed', e);
    return null;
  } finally {
    for (const m of [src, gray, blur, edges, contours, hierarchy]) {
      if (m) { try { m.delete(); } catch (_) {} }
    }
  }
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

function outputSize() {
  const [tl, tr, br, bl] = state.corners;
  let w = Math.max(dist(tl, tr), dist(bl, br));
  let h = Math.max(dist(tl, bl), dist(tr, br));
  const scale = Math.min(1, MAX_OUT_DIM / Math.max(w, h));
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
  if (!state.imgLoaded || !state.corners) return;
  const { w, h } = outputSize();
  let warped = null;
  if (state.cvReady) warped = warpWithOpenCV(w, h);
  if (!warped) warped = warpFallback(w, h);
  if (!warped) return;
  state.colorCanvas.width = warped.width;
  state.colorCanvas.height = warped.height;
  state.colorCanvas.getContext('2d').drawImage(warped, 0, 0);
  renderResult();
}

function warpWithOpenCV(w, h) {
  let src, dst, srcTri, dstTri, M;
  try {
    src = cv.imread(state.srcCanvas);
    dst = new cv.Mat();
    const c = state.corners;
    srcTri = cv.matFromArray(4, 1, cv.CV_32FC2, [c[0].x, c[0].y, c[1].x, c[1].y, c[2].x, c[2].y, c[3].x, c[3].y]);
    dstTri = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, w - 1, 0, w - 1, h - 1, 0, h - 1]);
    M = cv.getPerspectiveTransform(srcTri, dstTri);
    cv.warpPerspective(src, dst, M, new cv.Size(w, h));
    const out = document.createElement('canvas');
    cv.imshow(out, dst);
    return out;
  } catch (e) {
    console.warn('warp failed, fallback', e);
    return null;
  } finally {
    for (const m of [src, dst, srcTri, dstTri, M]) {
      if (m) { try { m.delete(); } catch (_) {} }
    }
  }
}

// OpenCV が無い場合のフォールバック: 四角形を2つの三角形に割り、
// 各三角形のアフィン変換で貼る（継ぎ目が出ることがある簡易実装）。
function warpFallback(w, h) {
  const out = document.createElement('canvas');
  out.width = w; out.height = h;
  const ctx = out.getContext('2d');
  const [tl, tr, br, bl] = state.corners;
  const D = [[0, 0], [w, 0], [w, h], [0, h]];
  const S = [[tl.x, tl.y], [tr.x, tr.y], [br.x, br.y], [bl.x, bl.y]];
  drawTriangle(ctx, [S[0], S[1], S[3]], [D[0], D[1], D[3]]);
  drawTriangle(ctx, [S[1], S[2], S[3]], [D[1], D[2], D[3]]);
  return out;
}

function drawTriangle(ctx, s, d) {
  const [x0, y0] = s[0], [x1, y1] = s[1], [x2, y2] = s[2];
  const [u0, v0] = d[0], [u1, v1] = d[1], [u2, v2] = d[2];
  const p = x0 - x2, q = y0 - y2, r = x1 - x2, t = y1 - y2;
  const det = p * t - r * q;
  if (!det) return;
  const U0 = u0 - u2, U1 = u1 - u2, V0 = v0 - v2, V1 = v1 - v2;
  const m00 = (U0 * t - U1 * q) / det;
  const m01 = (p * U1 - r * U0) / det;
  const m10 = (V0 * t - V1 * q) / det;
  const m11 = (p * V1 - r * V0) / det;
  const m02 = u2 - m00 * x2 - m01 * y2;
  const m12 = v2 - m10 * x2 - m11 * y2;
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(u0, v0); ctx.lineTo(u1, v1); ctx.lineTo(u2, v2); ctx.closePath();
  ctx.clip();
  ctx.setTransform(m00, m10, m01, m11, m02, m12);
  ctx.drawImage(state.srcCanvas, 0, 0);
  ctx.restore();
}

// ---------- 結果表示（カラー／スキャン風）とダウンロード ----------
function renderResult() {
  const src = state.colorCanvas;
  els.result.width = src.width;
  els.result.height = src.height;
  const ctx = els.result.getContext('2d');
  ctx.drawImage(src, 0, 0);
  if (els.mode.value === 'scan') {
    const imageData = ctx.getImageData(0, 0, src.width, src.height);
    const px = imageData.data;
    for (let i = 0; i < px.length; i += 4) {
      let g = 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
      g = (g - 60) * (255 / 170); // 60..230 を 0..255 に引き伸ばす
      g = g < 0 ? 0 : g > 255 ? 255 : g;
      px[i] = px[i + 1] = px[i + 2] = g;
    }
    ctx.putImageData(imageData, 0, 0);
  }
  if (state.downloadUrl) URL.revokeObjectURL(state.downloadUrl);
  els.result.toBlob(blob => {
    if (!blob) return;
    state.downloadUrl = URL.createObjectURL(blob);
    els.download.href = state.downloadUrl;
  }, 'image/jpeg', 0.92);
}

// ---------- イベント ----------
els.inputCamera.addEventListener('change', e => { onFileChosen(e.target.files[0]); e.target.value = ''; });
els.inputFile.addEventListener('change', e => { onFileChosen(e.target.files[0]); e.target.value = ''; });
els.btnRedetect.addEventListener('click', () => {
  if (state.cvReady) runDetect();
  else els.detectMsg.textContent = '検出エンジンが使えないため、自動検出はできません。枠を手で合わせてください。';
});
els.btnReset.addEventListener('click', () => {
  state.corners = defaultCorners();
  drawOverlay();
  scheduleWarp();
});
els.mode.addEventListener('change', renderResult);

loadOpenCV();
