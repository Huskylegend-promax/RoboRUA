'use strict';
// One manual RoboRUA Sim session. Observation requests never execute robot code.
function spatialBoard(ui, api, select, insert, insertPixel, onUnsupported, formatChanged) {
  const imageId = /^[0-9a-f]{32}$/;
  const defaultOrder = ['external', 'wrist', 'head', 'left_wrist', 'right_wrist'];
  const hidden = new Set(), cameras = new Map(), entries = new Map();
  let request, locating, latest, result, primary = '', retryAfter = 0, viewer, timer;
  const title = (name) => {
    const labels = {external: ['外部相机', 'External'], wrist: ['腕部相机', 'Wrist'],
      head: ['头部相机', 'Head'], left_wrist: ['左腕相机', 'Left wrist'], right_wrist: ['右腕相机', 'Right wrist']};
    return Object.hasOwn(labels, name) ? L(labels[name]) : name;
  };
  function preview(view) {
    if (!viewer) {
      viewer = createPrecisionViewer({
        locate: (view, [x, y]) => locate({frame: view.frame, camera: view.camera, x, y}),
        async pin(view) {
          const query = new URLSearchParams({frame: view.frame, camera: view.camera});
          const response = await fetch(api() + 'pin?' + query, {signal: AbortSignal.timeout(10000)});
          return response.ok && (await response.json()).ok === true;
        },
        visible: (marker) => !hidden.has(marker.name),
        cameraStatus: () => ui.spatialerror.textContent,
        markersOn: () => ui.projections.checked,
        toggleMarkers: () => { ui.projections.checked = !ui.projections.checked; drawMarkers(); },
        translate: (zh, en) => L([zh, en]), title,
      });
    }
    viewer.open(view);
  }
  const vector = (values) => values.map((n) => Number(n).toFixed(5)).join(', ');
  const status = (entry) => {
    if (entry.status === 'confirmed') return L(['已确认', 'Confirmed']);
    if (entry.status === 'predicted') return L(['预测', 'Predicted']);
    return L(['待复核', 'Needs review']);
  };

  function reset() {
    setLive(false);
    locating?.abort();
    request = locating = latest = result = null;
    retryAfter = 0;
    primary = '';
    viewer?.close();
    resize.disconnect();
    cameras.clear();
    entries.clear();
    hidden.clear();
    ui.spatial.scrollTop = 0;
    ui.viewgrid.replaceChildren();
    ui.viewgrid.classList.remove('focus-pair');
    ui.memorylist.replaceChildren();
    ui.projections.checked = true;
    ui.spatialtime.textContent = ui.spatialerror.textContent = ui.memorycount.textContent = ui.memorybadge.textContent = '';
    showResult();
  }

  function showResult() {
    const box = ui.location;
    box.replaceChildren();
    if (!result) {
      box.textContent = L(['点图定位 XYZ', 'Click to locate XYZ']);
      return;
    }
    const {camera, x, y, answer} = result;
    const point = `${title(camera)} (${x}, ${y})`;
    const text = make('span', 'num cut', point + ' · ');
    box.append(text);
    if (!answer) {
      text.append(L(['正在定位…', 'Locating…']));
      return;
    }
    const pixel = make('button', '', L(['插入像素', 'Insert pixel']));
    pixel.onclick = () => insertPixel([camera, x, y]);
    box.append(pixel);
    if (!answer.ok) {
      text.classList.add('bad');
      text.append(answer.error || L(['定位失败，请重新选点', 'Could not locate this point. Click again.']));
      text.title = text.textContent;
      return;
    }
    text.append(`XYZ (${vector(answer.xyz)}) m`);
    text.title = text.textContent;
    const coordinates = make('button', '', L(['插入 XYZ', 'Insert XYZ']));
    coordinates.onclick = () => insert(`xyz = ${JSON.stringify(answer.xyz)}`);
    const memory = make('button', 'act', L(['插入记忆', 'Insert memory']));
    memory.onclick = () => {
      const source = imageId.test(answer.image_id)
        ? `camera=${JSON.stringify(camera)}, pixel=(${x}, ${y}), image_id="${answer.image_id}"`
        : `xyz=${JSON.stringify(answer.xyz)}`;
      insert(`robot.memory.save("target", ${source})`, 'target');
    };
    box.append(coordinates, memory);
  }

  function pixelAt(area, view, event) {
    const rect = area.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const x = Math.floor((event.clientX - rect.left) * view.width / rect.width);
    const y = Math.floor((event.clientY - rect.top) * view.height / rect.height);
    if (x < 0 || y < 0 || x >= view.width || y >= view.height) return;
    return {frame: view.frame, camera: view.camera, x, y};
  }

  async function locate({frame, camera, x, y}) {
    select(camera);
    locating?.abort();
    const controller = locating = new AbortController();
    result = {camera, x, y};
    showResult();
    const timer = setTimeout(() => controller.abort(), 12000);
    try {
      const query = new URLSearchParams({frame, camera, x, y});
      const response = await fetch(api() + 'locate?' + query, {signal: controller.signal});
      const answer = await response.json();
      if (controller !== locating) return '';
      result.answer = answer;
    } catch {
      if (controller !== locating) return '';
      result.answer = {ok: false};
    } finally {
      clearTimeout(timer);
    }
    showResult();
    return ui.location.firstElementChild.textContent;
  }

  // A selected camera becomes the large left view. Every surface uses its
  // source aspect ratio, including recordings made in the older 16:9 format.
  function layout() {
    if (!latest?.views.length) return;
    const views = [...latest.views];
    if (primary) views.sort((a, b) => Number(b.camera === primary) - Number(a.camera === primary));
    const grid = ui.viewgrid, gap = 4, width = grid.clientWidth, height = grid.clientHeight;
    if (!width || !height) return;
    const [main, ...others] = views, ratio = main.width / main.height;
    const sideSpace = gap * Math.max(0, others.length - 1);
    const sideRatio = others.length ? 1 / others.reduce((sum, v) => sum + v.height / v.width, 0) : 0;
    const available = width - (others.length ? gap : 0);
    const ideal = (available + sideSpace * sideRatio) / (ratio + sideRatio);
    // Hiding the editor gives a pair enough height to enlarge the global
    // camera temporarily without changing the operator's primary selection.
    const fullHeight = ui.side.hidden && others.length === 1;
    const focusedPair = (primary || fullHeight) && others.length === 1;
    const limit = fullHeight ? available * .78 : focusedPair ? available * .64 : ideal * ratio;
    const mainWidth = Math.min(height * ratio, limit);
    const sideWidth = Math.min(available - mainWidth, (height - sideSpace) * sideRatio,
      focusedPair ? mainWidth * .78 : Infinity);
    const sizes = [mainWidth, ...others.map(() => sideWidth)];
    grid.style.gridTemplateColumns = mainWidth + 'px' + (others.length ? ' ' + sideWidth + 'px' : '');
    grid.style.gridTemplateRows = others.length < 2 ? '100%' : others.map((v) => sideWidth * v.height / v.width + 'px').join(' ');
    views.forEach((view, i) => {
      const {tile, button, zoom, label} = cameras.get(view.camera);
      tile.style.gridColumn = i ? '2' : '1';
      tile.style.gridRow = i ? String(i) : '1 / -1';
      tile.style.width = sizes[i] + 'px';
      const selected = i === 0 && (!!primary || fullHeight || others.length === 2);
      button.setAttribute('aria-pressed', String(selected));
      put(button, selected ? L(['主视角', 'Primary']) : L(['设为主视角', 'Make primary']));
      put(zoom, L(['放大', 'Zoom']));
      put(label, title(view.camera));
      label.title = `${view.camera} · ${view.width} × ${view.height}`;
    });
    arrangeLabels();
  }

  const gridResize = new ResizeObserver(layout);
  gridResize.observe(ui.viewgrid);
  function choosePrimary(name) {
    primary = name;
    select(name || latest?.views[0]?.camera || '');
    ui.viewgrid.classList.toggle('focus-pair', !!primary && latest?.views.length === 2);
    formatChanged();
    layout();
  }
  ui.restoreviews.onclick = () => choosePrimary('');

  function cameraTile(name) {
    const tile = make('div', 'spatial-camera'), toolbar = make('div', 'camera-tools');
    const label = make('b', 'camera-label'), button = make('button'), zoom = make('button');
    tile.dataset.camera = name;
    button.dataset.action = 'primary';
    zoom.dataset.action = 'zoom';
    button.onclick = () => choosePrimary(name);
    zoom.onclick = () => {
      select(name);
      preview(camera.view);
    };
    toolbar.append(label, button, zoom);
    const area = make('div', 'spatial-image');
    tile.append(area, toolbar);
    ui.viewgrid.append(tile);
    const camera = {tile, button, zoom, label, area, markers: make('div')};
    // The image can refresh between pressing and releasing the pointer. Keep
    // both the original pixel and its observation ID from the initial press.
    let pressed;
    area.onpointerdown = (event) => {
      if (event.button === 0 && event.isPrimary) pressed = pixelAt(area, camera.view, event);
    };
    area.onpointercancel = () => { pressed = null; };
    area.onclick = (event) => {
      const point = pressed || pixelAt(area, camera.view, event);
      pressed = null;
      if (point) locate(point);
    };
    resize.observe(area);
    cameras.set(name, camera);
    return camera;
  }

  // Preserve the exact projection. Reserve all dots before positioning labels,
  // giving object names priority over individual keypoints in crowded views.
  function placeLabels({area, markers, button, zoom, label}) {
    if (!markers.childElementCount) return;
    const bounds = area.getBoundingClientRect();
    if (!bounds.width) return;
    const occupied = [button, zoom, label].map((element) => element.getBoundingClientRect());
    const labels = Array.from(markers.children, (pin) => {
      const dot = pin.getBoundingClientRect(), text = pin.firstElementChild;
      occupied.push(dot);
      const {width, height} = text.getBoundingClientRect();
      return {text, width, height, x: dot.left + dot.width / 2, y: dot.top + dot.height / 2,
        keypoint: pin.classList.contains('keypoint')};
    });
    labels.sort((a, b) => Number(a.keypoint) - Number(b.keypoint));
    for (const {text, width, height, x, y, keypoint} of labels) {
      const side = keypoint ? 1 : -1;
      const slots = [[side, 0], [-side, 0], [0, -1], [0, 1],
        [side, -1], [side, 1], [-side, -1], [-side, 1]];
      text.style.visibility = 'hidden';
      for (const [dx, dy] of slots) {
        const left = x + dx * (11 + width / 2) - width / 2;
        const top = y + dy * (11 + height / 2) - height / 2;
        const right = left + width, bottom = top + height;
        if (left < bounds.left || right > bounds.right || top < bounds.top || bottom > bounds.bottom) continue;
        if (occupied.some((box) => left < box.right + 3 && right > box.left - 3 &&
            top < box.bottom + 3 && bottom > box.top - 3)) continue;
        occupied.push({left, right, top, bottom});
        text.style.left = `calc(50% + ${left - x}px)`;
        text.style.top = `calc(50% + ${top - y}px)`;
        text.style.visibility = 'visible';
        break;
      }
    }
  }
  let pendingLayout;
  function arrangeLabels() {
    if (pendingLayout) return;
    pendingLayout = requestAnimationFrame(() => {
      pendingLayout = null;
      cameras.forEach(placeLabels);
    });
  }
  const resize = new ResizeObserver(arrangeLabels);

  function drawMarkers() {
    for (const view of latest?.views || []) {
      const camera = cameras.get(view.camera);
      const {markers} = camera;
      const shown = ui.projections.checked ? (view.markers || []).filter(m => !hidden.has(m.name)) : [];
      const key = JSON.stringify([view.width, view.height, shown]);
      if (key === camera.lastMarks) continue;
      camera.lastMarks = key;
      markers.replaceChildren();
      for (const marker of shown) {
        const [x, y] = marker.xy || [];
        if (!(x >= -.5 && y >= -.5 && x <= view.width - .5 && y <= view.height - .5)) continue;
        const node = make('div', 'spatial-mark ' + marker.status);
        node.classList.toggle('keypoint', !!marker.keypoint);
        node.style.left = `${100 * (x + 0.5) / view.width}%`;
        node.style.top = `${100 * (y + 0.5) / view.height}%`;
        const label = [marker.name, marker.keypoint].filter(Boolean).join(' · ');
        node.append(make('span', '', label));
        markers.append(node);
      }
    }
    arrangeLabels();
    viewer?.redraw();
  }

  function memoryRow(name) {
    const article = make('article'), bar = make('div', 'row');
    const check = make('input'), title = make('b', 'grow cut', name), badge = make('b', 'status');
    title.title = name;
    check.type = 'checkbox';
    check.checked = !hidden.has(name);
    check.onchange = () => {
      if (check.checked) hidden.delete(name); else hidden.add(name);
      drawMarkers();
    };
    const recall = make('button'), original = make('button');
    recall.onclick = () => insert(`print(robot.memory.get(${JSON.stringify(name)}))`);
    original.onclick = () => {
      preview({src: api() + 'memory/' + original.dataset.image + '.jpg', caption: name});
    };
    bar.append(check, title, badge, recall, original);
    const details = make('details'), xyz = make('summary'), info = make('p');
    details.append(xyz, info);
    article.append(bar, details);
    ui.memorylist.append(article);
    const row = {article, check, badge, recall, original, xyz, info};
    entries.set(name, row);
    return row;
  }

  function showMemory() {
    const memory = latest.memory || [], names = new Set(memory.map((m) => m.name));
    put(ui.memorycount, String(memory.length));
    put(ui.memorybadge, String(memory.length));
    for (const [name, row] of entries) {
      if (names.has(name)) continue;
      row.article.remove();
      entries.delete(name);
      hidden.delete(name);
    }
    if (!memory.length) {
      ui.memorylist.replaceChildren(make('p', 'muted', L(['选点后插入记忆代码并运行，即可在此查看。', 'Insert and run a memory call to see the point here.'])));
      return;
    }
    if (!entries.size) ui.memorylist.replaceChildren();
    for (const item of memory) {
      const row = entries.get(item.name) || memoryRow(item.name);
      row.check.title = L(['投影', 'Project']) + ' · ' + item.name;
      row.check.setAttribute('aria-label', row.check.title);
      row.badge.className = 'status ' + item.status;
      put(row.badge, status(item));
      put(row.recall, L(['插入读取', 'Insert get']));
      put(row.original, L(['原图', 'Original']));
      row.original.hidden = !imageId.test(item.image_id);
      row.original.dataset.image = item.image_id || '';
      put(row.xyz, `XYZ (${vector(item.xyz)}) m`);
      const info = [
        item.camera && (item.pixel?.length === 2 ? `${item.camera} · (${item.pixel.join(', ')}) px` : item.camera),
        item.sim_time != null && `${L(['仿真时间', 'Simulation time'])} ${Number(item.sim_time).toFixed(3)} s`,
        item.timestamp != null && `${L(['时间戳', 'Timestamp'])} ${item.timestamp}`,
        item.arm && `${L(['跟随', 'Following'])} ${item.arm}`,
        item.rpy_deg && `RPY (${vector(item.rpy_deg)}) °`,
        item.direction && `${L(['方向', 'Direction'])} ${JSON.stringify(item.direction)}`,
        ...Object.entries(item.keypoints || {}).map(([key, xyz]) => `${key} (${vector(xyz)}) m`),
        item.reason,
      ];
      put(row.info, info.filter(Boolean).join('\n'));
    }
  }

  function setLive(enabled) {
    if (!enabled) {
      clearInterval(timer);
      timer = null;
      request?.abort();
      request = null;
    } else if (!timer) {
      timer = setInterval(refresh, 220);
      refresh();
    }
  }

  async function refresh() {
    if (request || document.hidden || Date.now() < retryAfter || !ui.spatial.getClientRects().length) return;
    const controller = request = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 12000);
    try {
      const response = await fetch(api() + 'views', {signal: controller.signal});
      if (controller !== request) return;
      if (response.status === 404) return onUnsupported();
      if (!response.ok) throw new Error();
      const batch = await response.json();
      if (!batch.views?.length || !batch.id) throw new Error();
      batch.views.sort((a, b) => defaultOrder.indexOf(a.camera) - defaultOrder.indexOf(b.camera));
      const images = await Promise.all(batch.views.map(async (view) => {
        const previous = cameras.get(view.camera);
        if (previous?.view.frame === batch.id) return previous.area.firstElementChild;
        const image = new Image();
        image.alt = view.camera;
        image.draggable = false;
        image.src = 'data:image/jpeg;base64,' + view.jpeg;
        await image.decode();
        return image;
      }));
      if (controller !== request) return;
      // Swap decoded images, their projections and their click targets together.
      const changed = !latest || latest.views.length !== batch.views.length || batch.views.some((v, i) =>
        v.camera !== latest.views[i].camera || v.width !== latest.views[i].width || v.height !== latest.views[i].height);
      latest = batch;
      ui.spatialerror.textContent = '';
      put(ui.spatialtime, `${Number(batch.sim_time).toFixed(2)} s`);
      for (const [name, camera] of cameras) {
        if (batch.views.some((view) => view.camera === name)) continue;
        resize.unobserve(camera.area);
        camera.tile.remove();
        cameras.delete(name);
        if (primary === name) primary = '';
      }
      batch.views.forEach((view, index) => {
        const camera = cameras.get(view.camera) || cameraTile(view.camera);
        camera.view = {frame: batch.id, camera: view.camera, width: view.width, height: view.height,
          src: images[index].src, markers: view.markers || [], image_id: view.image_id, simTime: batch.sim_time};
        const live = camera.area.firstElementChild;
        if (!live) camera.area.append(images[index], camera.markers);
        else if (live !== images[index]) live.src = images[index].src;
        viewer?.refresh(camera.view);
      });
      if (changed) {
        formatChanged();
        layout();
      }
      showMemory();
      drawMarkers();
    } catch {
      if (controller !== request) return;
      ui.spatialerror.textContent = L(['画面未更新，正在重试…', 'Views are stale. Retrying…']);
      viewer?.updateStatus();
      retryAfter = Date.now() + 1500;
    } finally {
      clearTimeout(timeout);
      if (request === controller) request = null;
    }
  }

  function translate() {
    showResult();
    layout();
    if (latest) showMemory();
  }

  ui.listmemory.onclick = () => insert('print(robot.memory.list())');
  ui.projections.onchange = drawMarkers;
  return {reset, setLive, translate, preview, get ready() { return !!latest; }};
}
