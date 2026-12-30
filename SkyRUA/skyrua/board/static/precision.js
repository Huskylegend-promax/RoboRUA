'use strict';

// Both simulation workbenches pass the decoded view and reuse their regular
// locate endpoint. All crop calculations are in fractions of the source image.
function createPrecisionViewer({locate, pin, title, visible, toggleMarkers, markersOn, translate, cameraStatus}) {
  const tr = translate || ((zh) => zh);
  const dialog = document.createElement('dialog');
  dialog.className = 'precision-viewer';
  dialog.innerHTML = `
    <div class="precision-bar">
      <strong></strong><span data-lens="size"></span><span data-lens="status" role="status" hidden></span>
      <button type="button" data-lens="lock"></button>
      <div class="precision-scales">
        <button type="button" data-scale="1"></button>
        <button type="button" data-scale="2">2×</button>
        <button type="button" data-scale="4">4×</button>
        <button type="button" data-scale="8">8×</button>
      </div>
      <button type="button" data-lens="marks"></button>
      <button type="button" data-lens="close"></button>
    </div>
    <div class="precision-field">
      <div class="precision-crop">
        <img draggable="false" alt="">
        <div class="precision-overlays" aria-hidden="true"></div>
      </div>
    </div>
    <div class="precision-foot">
      <span data-lens="pixel"></span>
      <span data-lens="result" role="status"></span>
    </div>`;
  document.body.append(dialog);
  const part = name => dialog.querySelector('[data-lens="' + name + '"]');
  const field = dialog.querySelector('.precision-field');
  const crop = dialog.querySelector('.precision-crop');
  const overlay = dialog.querySelector('.precision-overlays');
  const image = crop.querySelector('img');
  const scales = [...dialog.querySelectorAll('[data-scale]')];
  const lock = part('lock'), marks = part('marks');
  const result = part('result'), pixel = part('pixel');
  const heading = dialog.querySelector('strong');
  let view, latest, drag, anchor, locked, zoom, left, top;
  let generation = 0, query = 0;
  const clamp = (v, max) => Math.max(0, Math.min(v, max));

  function paintMarkers() {
    overlay.replaceChildren();
    if (!view || !view.frame) return;
    marks.textContent = markersOn() ? tr('隐藏标记', 'Hide marks') : tr('显示标记', 'Show marks');
    if (!markersOn()) return;
    const {width, height} = crop.getBoundingClientRect();
    const labels = [], reserved = [];
    for (const marker of view.markers || []) {
      if (!visible(marker)) continue;
      const x = ((marker.xy[0] + .5) / view.width - left) * zoom * width;
      const y = ((marker.xy[1] + .5) / view.height - top) * zoom * height;
      if (!(x >= 0 && x <= width && y >= 0 && y <= height)) continue;
      const dot = document.createElement('i');
      dot.dataset.status = marker.status;
      dot.style.left = x + 'px';
      dot.style.top = y + 'px';
      const label = document.createElement('span');
      label.textContent = [marker.name, marker.keypoint].filter(Boolean).join(' · ');
      overlay.append(dot, label);
      reserved.push([x - 7, y - 7, x + 7, y + 7]);
      labels.push({x, y, label});
    }
    for (const {x, y, label} of labels) {
      const w = label.offsetWidth, h = label.offsetHeight;
      for (const [dx, dy] of [[1, -1], [-1, -1], [1, 1], [-1, 1], [1, 0], [-1, 0], [0, -1], [0, 1]]) {
        const l = x - w / 2 + dx * (w / 2 + 13);
        const t = y - h / 2 + dy * (h / 2 + 10);
        if (l < 0 || t < 0 || l + w > width || t + h > height) continue;
        if (reserved.some(([a, b, c, d]) => l < c && l + w > a && t < d && t + h > b)) continue;
        reserved.push([l - 2, t - 2, l + w + 2, t + h + 2]);
        label.style.left = l + 'px';
        label.style.top = t + 'px';
        label.style.visibility = 'visible';
        break;
      }
    }
  }

  function updateStatus() {
    if (!dialog.open) return;
    const status = part('status');
    const message = view?.camera && !locked ? cameraStatus?.() : '';
    status.hidden = !message;
    status.textContent = message || '';
  }

  function draw() {
    if (!dialog.open || !view?.width || !view?.height) return;
    const scale = Math.min(field.clientWidth / view.width, field.clientHeight / view.height);
    crop.style.width = view.width * scale + 'px';
    crop.style.height = view.height * scale + 'px';
    image.style.width = zoom * 100 + '%';
    image.style.left = -left * zoom * 100 + '%';
    image.style.top = -top * zoom * 100 + '%';
    crop.classList.toggle('magnified', zoom > 1);
    for (const button of scales) button.setAttribute('aria-pressed', Number(button.dataset.scale) === zoom);
    lock.setAttribute('aria-pressed', locked);
    lock.textContent = locked ? tr('恢复实时', 'Resume live') : tr('锁定当前帧', 'Lock frame');
    const time = Number.isFinite(view.simTime) ? ' · ' + view.simTime.toFixed(3) + ' s' : '';
    part('size').textContent = view.width + ' × ' + view.height + time;
    updateStatus();
    paintMarkers();
  }

  function display(next) {
    view = next;
    image.src = next.src;
    draw();
  }

  function setZoom(next, x = .5, y = .5) {
    const focus = anchor || [left + x / zoom, top + y / zoom];
    left = clamp(focus[0] - x / next, 1 - 1 / next);
    top = clamp(focus[1] - y / next, 1 - 1 / next);
    zoom = next;
    if (next === 1) anchor = null;
    draw();
  }

  function pointer(event) {
    const rect = crop.getBoundingClientRect();
    return [(event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height];
  }

  function source(event) {
    const [x, y] = pointer(event);
    if (x < 0 || x >= 1 || y < 0 || y >= 1) return null;
    return [Math.floor((left + x / zoom) * view.width), Math.floor((top + y / zoom) * view.height)];
  }

  function resetHint() {
    pixel.textContent = tr('点选定位 · 滚轮缩放 · 拖动平移', 'Click a point · Scroll to zoom · Drag to pan');
  }

  crop.onpointerdown = event => {
    if (!event.isPrimary || event.button !== 0 || !view?.width) return;
    crop.setPointerCapture(event.pointerId);
    drag = {x: event.clientX, y: event.clientY, left, top, point: source(event), view};
  };
  crop.onpointermove = event => {
    if (!view?.width || !event.isPrimary) return;
    if (drag && zoom > 1) {
      const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
      if (Math.hypot(dx, dy) > 3 || drag.pan) {
        drag.pan = true;
        const rect = crop.getBoundingClientRect();
        left = clamp(drag.left - dx / (rect.width * zoom), 1 - 1 / zoom);
        top = clamp(drag.top - dy / (rect.height * zoom), 1 - 1 / zoom);
        anchor = null;
        draw();
      }
    }
    const point = source(event);
    if (point) pixel.textContent = '(' + point.join(', ') + ') px';
  };
  crop.onpointercancel = () => { drag = null; };
  crop.onpointerleave = resetHint;
  crop.onpointerup = async event => {
    if (!event.isPrimary || !drag) return;
    const {point, view: pressed, pan} = drag;
    drag = null;
    if (!point || pan) return;
    anchor = [(point[0] + .5) / pressed.width, (point[1] + .5) / pressed.height];
    result.textContent = '(' + point.join(', ') + ') px';
    if (!pressed.frame) return;
    const id = ++query;
    try {
      const text = await locate(pressed, point);
      if (id === query && text) result.textContent = text;
    } catch {
      if (id === query) result.textContent = tr('定位失败，请重新选点', 'Location unavailable. Select again.');
    }
  };
  crop.addEventListener('wheel', event => {
    event.preventDefault();
    if (!event.deltaY) return;
    const next = clamp(event.deltaY < 0 ? zoom * 2 : zoom / 2, 8);
    if (next >= 1 && next !== zoom) {
      anchor = null;
      setZoom(next, ...pointer(event));
    }
  }, {passive: false});
  for (const button of scales) button.onclick = () => setZoom(Number(button.dataset.scale));
  lock.onclick = async () => {
    locked = !locked;
    const id = ++generation;
    if (!locked) {
      ++query;
      result.textContent = '';
      display(latest);
      return;
    }
    draw();
    let ok = false;
    try {
      ok = await pin(view);
    } catch { /* A previous server can still display the frozen image. */ }
    if (!ok && id === generation) {
      result.textContent = tr('已锁定图像，深度可能过期。请恢复实时后重试。', 'Frame held. Depth may expire. Resume live and retry.');
    }
  };
  marks.onclick = () => { toggleMarkers(); paintMarkers(); };
  part('close').onclick = () => dialog.close();
  dialog.onclose = () => {
    if (dialog.open) return;
    ++generation;
    ++query;
    view = drag = latest = anchor = null;
    image.onload = image.onerror = null;
    image.removeAttribute('src');
    overlay.replaceChildren();
  };
  new ResizeObserver(draw).observe(field);

  function open(next) {
    if (!next?.src) return;
    ++generation;
    ++query;
    locked = false;
    zoom = 1;
    left = top = 0;
    drag = anchor = null;
    latest = next;
    heading.textContent = next.caption || title(next.camera);
    image.alt = heading.textContent;
    scales[0].textContent = tr('完整视野', 'Fit image');
    part('close').textContent = tr('关闭', 'Close');
    part('size').textContent = result.textContent = '';
    lock.hidden = marks.hidden = !next.frame;
    resetHint();
    dialog.showModal();
    image.onload = () => {
      if (view && (!view.width || !view.height)) {
        view = {...view, width: image.naturalWidth, height: image.naturalHeight};
        draw();
      }
    };
    image.onerror = () => { result.textContent = tr('图像暂不可用', 'Image unavailable'); };
    display(next);
  }

  function refresh(next) {
    if (!dialog.open || !view?.camera || next.camera !== view.camera) return;
    latest = next;
    if (!locked) display(next);
  }
  return {open, refresh, updateStatus, redraw: draw, close: () => dialog.close()};
}
