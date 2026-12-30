'use strict';
// The lower panel belongs to a single manual RoboRUA Sim session. Reuse the
// board's existing editor, history, robot status, task and skill components.
function simulationWorkspace(root, ui, api, describeTask, describeSkills, preview) {
  const panels = {result: ui.result, history: ui.cells, memory: ui.memorypanel, status: ui.statuspanel,
    skills: ui.library, task: ui.read, api: ui.apipanel, report: ui.reporting};
  const tabs = all('[data-tab]', ui.tabs);
  let active = false, tab = 'result', size = 'default', ratio = .3, previous = 'default', reference = '';
  let draftHeight, lastPointer, drag;

  function setup(enabled) {
    if (enabled === active) return;
    active = enabled;
    root.classList.toggle('sim-workspace', enabled);
    document.body.classList.toggle('sim-workspace-page', enabled);
    ui.console.hidden = ui.splitter.hidden = !enabled;
    ui.simpose.hidden = !enabled;
    if (enabled) {
      ui.write.hidden = false;
      ui.statuspanel.append(ui.arms);
      ui.consolebody.append(ui.cells, ui.memorypanel, ui.library, ui.read, ui.reporting);
      draftHeight = ui.code.style.height;
      ui.code.style.height = '';
      size = previous = 'default';
      reference = '';
      resize.observe(ui.work);
      selectTab('result');
      fit();
    } else {
      resize.disconnect();
      hideCalls();
      ui.work.style.removeProperty('--dock-height');
      ui.side.hidden = false;
      ui.code.style.height = draftHeight || '';
      ui.write.append(ui.cells);
      ui.spatial.append(ui.memorypanel);
      ui.below.append(ui.arms);
      ui.side.prepend(ui.library, ui.read, ui.reporting);
      ui.cells.hidden = ui.memorypanel.hidden = false;
      ui.library.hidden = ui.read.hidden = ui.reporting.hidden = true;
      ui.write.hidden = false;
    }
  }

  function fit() {
    if (!active || !ui.work.clientHeight) return;
    const height = ui.work.clientHeight, width = ui.work.clientWidth;
    const cameras = all('.spatial-camera img', ui.viewgrid);
    const focused = ui.viewgrid.classList.contains('focus-pair');
    const pair = cameras.length === 2 && !focused;
    const aspect = cameras.length && cameras[0].naturalWidth ? cameras[0].naturalWidth / cameras[0].naturalHeight : 4 / 3;
    const maxPicture = pair ? (width - 4) / (2 * aspect) : (width - 4) / (1.5 * aspect);
    const toolbar = ui.spatial.querySelector('.spatial-toolbar').offsetHeight;
    const picture = Math.min(maxPicture, innerHeight * (pair ? .68 : .75));
    const minPanel = Math.min(115, height * .25), maxPanel = Math.max(minPanel, height * .7);
    const preferred = height - picture - toolbar - ui.splitter.offsetHeight - 4;
    const requested = size === 'expanded' ? height * .62 : size === 'custom' ? height * ratio : preferred;
    const panel = size === 'collapsed' ? 0 : Math.round(Math.min(maxPanel, Math.max(minPanel, requested)));
    ui.work.style.setProperty('--dock-height', panel + 'px');
    ui.side.hidden = !panel;
    ui.splitter.setAttribute('aria-valuenow', Math.round(100 * panel / height));
    ui.splitter.setAttribute('aria-valuemin', '0');
    ui.splitter.setAttribute('aria-valuemax', '70');
    ui.expanddock.setAttribute('aria-pressed', size === 'expanded');
    ui.collapsedock.setAttribute('aria-pressed', size === 'collapsed');
    put(ui.expanddock, size === 'expanded' ? L(['还原高度', 'Restore height']) : L(['展开面板', 'Expand']));
    put(ui.collapsedock, size === 'collapsed' ? L(['显示面板', 'Show panel']) : L(['收起面板', 'Collapse']));
  }

  const resize = new ResizeObserver(fit);
  function changeSize(next) {
    if (next === 'collapsed' && size !== 'collapsed') previous = size;
    size = next;
    hideCalls();
    fit();
  }
  ui.expanddock.onclick = () => changeSize(size === 'expanded' ? 'default' : 'expanded');
  ui.collapsedock.onclick = () => changeSize(size === 'collapsed' ? previous : 'collapsed');
  ui.restoreviews.addEventListener('click', () => { if (active) changeSize('default'); });
  ui.splitter.ondblclick = () => changeSize('default');
  ui.splitter.onpointerdown = (event) => {
    if (event.button !== 0) return;
    ui.splitter.setPointerCapture(event.pointerId);
    lastPointer = event.pointerId;
    drag = {y: event.clientY, height: ui.side.offsetHeight};
  };
  function setHeight(height) {
    ratio = Math.max(0, Math.min(.7, height / ui.work.clientHeight));
    changeSize(ratio < .065 ? 'collapsed' : 'custom');
  }
  ui.splitter.onpointermove = (event) => {
    if (drag && lastPointer === event.pointerId) setHeight(drag.height + drag.y - event.clientY);
  };
  ui.splitter.onlostpointercapture = () => { drag = null; };
  ui.splitter.onkeydown = (event) => {
    if (!['ArrowUp', 'ArrowDown', 'Home', 'End', 'Enter'].includes(event.key)) return;
    event.preventDefault();
    if (event.key === 'Enter') changeSize('default');
    else if (event.key === 'Home') changeSize('collapsed');
    else if (event.key === 'End') changeSize('expanded');
    else setHeight(ui.side.offsetHeight + (event.key === 'ArrowUp' ? 48 : -48));
  };

  function hideCalls() {
    ui.calls.classList.remove('show-calls');
    ui.shortcuts.setAttribute('aria-expanded', 'false');
  }
  ui.shortcuts.onclick = () => {
    const visible = ui.calls.classList.toggle('show-calls');
    ui.shortcuts.setAttribute('aria-expanded', visible);
  };
  ui.calls.addEventListener('click', hideCalls);
  document.addEventListener('pointerdown', (event) => {
    if (active && !ui.calls.contains(event.target) && event.target !== ui.shortcuts) hideCalls();
  });

  async function describeApi() {
    const url = api() + 'prompt?lang=' + lang;
    if (reference === url) return;
    reference = url;
    const base = make('code', '', location.origin + api());
    ui.apipanel.replaceChildren(base);
    try {
      const response = await fetch(url);
      if (!response.ok) throw new Error();
      const text = await response.text();
      if (url === reference && active) ui.apipanel.append(...typeset(text));
    } catch {
      if (url !== reference) return;
      reference = '';
      ui.apipanel.append(make('p', 'bad', L(['无法载入接口说明，请重新打开此页签。', 'Reopen this tab to retry loading the API.'])));
    }
  }

  function selectTab(next) {
    if (!active) return;
    if (size === 'collapsed') changeSize(previous);
    tab = next;
    for (const [key, pane] of Object.entries(panels)) pane.hidden = key !== next;
    for (const button of tabs) button.setAttribute('aria-selected', button.dataset.tab === next);
    if (next === 'skills') describeSkills();
    if (next === 'task') describeTask();
    if (next === 'api') describeApi();
    if (next === 'report') ui.note.focus();
  }
  tabs.forEach((button) => {
    button.onclick = () => selectTab(button.dataset.tab);
  });
  ui.simtask.onclick = () => active ? selectTab('task') : describeTask();
  ui.simpose.onclick = () => selectTab('status');

  function update(state, instruction, count) {
    put(ui.simtask, instruction || state.evolution?.task?.title || L(['任务', 'Task']));
    ui.simtask.title = instruction;
    if (!active) return;
    const steps = state.steps || 0;
    const names = {left: L(['左', 'L']), right: L(['右', 'R']), arm: ''};
    const readings = Object.entries(state.arms || {}).map(([name, arm]) => {
      const xyz = arm.at.map(v => v.toFixed(3)).join(', ');
      const gap = arm.width_cm == null ? Math.round(arm.gripper * 100) + '%' : (arm.width_cm * 10).toFixed(1) + ' mm';
      return names[name] + ' TCP (' + xyz + ') m · ' + L(['夹爪 ', 'Grip ']) + gap;
    });
    put(ui.simpose, readings.join('\n'));
    ui.simpose.title = L(['查看完整机械臂状态', 'Show full arm status']);
    const elapsed = (steps * (state.step_s || .04)).toFixed(2);
    const text = L([`已执行 ${count} 段代码 · 运动 ${steps} 步 / ${elapsed} 秒 · 技能库 v${state.evolution.version}`,
      `${count} cells · ${steps} motion steps / ${elapsed} s · skills v${state.evolution.version}`]);
    put(ui.metrics, text);
    if (tab === 'skills') describeSkills();
    if (tab === 'task') describeTask();
  }

  function showResult(cell) {
    const panel = ui.result;
    panel.replaceChildren();
    if (!cell) {
      panel.append(make('p', 'muted', L(['运行代码后在这里查看输出。', 'Run a cell to see its output here.'])));
      return;
    }
    const bar = make('div', 'row result-head');
    const state = cell.running ? L(['运行中', 'Running']) : cell.error ? L(['异常', 'Error']) : L(['已完成', 'Complete']);
    bar.append(make('b', cell.error ? 'bad' : '', `#${cell.n} · ${state}`));
    if (!cell.running) bar.append(make('span', 'muted', `${cell.seconds} s`));
    const again = make('button', '', L(['放回代码框', 'Edit again']));
    again.onclick = () => { ui.code.value = cell.code; ui.code.focus(); };
    bar.append(make('span', 'grow'), again);
    panel.append(bar);
    if (cell.error) {
      const traceback = cell.error.trimEnd().split('\n');
      panel.append(make('pre', 'bad', traceback.pop()));
      if (traceback.length) {
        const details = make('details');
        details.append(make('summary', '', L(['完整异常', 'Full traceback'])), make('pre', 'bad', cell.error));
        panel.append(details);
      }
    }
    if (cell.output) {
      const output = make('pre', 'result-text', cell.output);
      const long = cell.output.length > 450 || cell.output.split('\n').length > 6;
      const values = long ? cell.output.match(/(?:^|\b)(?:ok|holding|err_mm|distance_m|xyz|gripper|width_mm|reason|warning)['"]?\s*[:=]\s*(?:\[[^\]\n]{1,90}\]|\([^\)\n]{1,90}\)|[^,;}\n)]{1,75})/gm) : null;
      if (values?.length) {
        panel.append(make('pre', 'result-values', values.slice(-8).join(' · ')));
        const details = make('details');
        details.append(make('summary', '', L(['完整输出', 'Full output'])), output);
        panel.append(details);
      } else panel.append(output);
    }
    if (cell.pictures.length) {
      const pictures = make('div', 'result-pictures');
      for (const picture of cell.pictures) {
        const button = make('button'), image = make('img');
        image.src = api() + 'picture/' + picture.n + '.jpg';
        image.alt = button.title = picture.caption;
        button.onclick = () => preview({src: image.src, width: picture.width, height: picture.height, caption: picture.caption});
        button.append(image);
        pictures.append(button);
      }
      panel.append(pictures);
    }
    if (!cell.running && !cell.output && !cell.error && !cell.pictures.length) {
      panel.append(make('span', 'muted', L(['无输出', 'No output'])));
    }
    panel.scrollTop = 0;
  }
  function translate() {
    if (!active) return;
    fit();
    if (tab === 'api') describeApi();
  }
  return {setup, fit, selectTab, showResult, update, translate, get active() { return active; }, get tab() { return tab; }};
}
