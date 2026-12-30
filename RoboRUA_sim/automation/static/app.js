'use strict';

const byId = id => document.getElementById(id);
const code = byId('code');
const report = byId('report');
const phases = {
  IDLE: '空闲', LOADING: '加载仿真', READY: '仿真就绪', WAITING_AGENT: '等待 Agent',
  RUNNING: '实验进行中', PAUSED: '实验暂停', SUCCESS: '任务成功', FAILED: '任务失败',
  TIMEOUT: '实验超时', REPORTING: '等待总结', SAVING: '保存数据',
  TRANSITIONING: '切换实验', COMPLETED: '批次完成', ERROR: '系统异常', STOPPED: '批次已停止',
  INTERRUPTED: '批次已中断', SKIPPED: '本轮已跳过'
};
const modes = {
  training: ['技能训练', '仅动作和 robot.wait(n) 消耗仿真预算，思考时场景冻结。'],
  steps: ['动作步数', '仅动作和 robot.wait(n) 推进仿真，按原生步数上限结束。'],
  realtime: ['实时评测', '场景持续推进，观察、推理和网络延迟计入原生时限。'],
  explore: ['自由探索', '场景持续推进，观察、推理和网络延迟计入本轮墙钟预算。']
};
const models = {fr3: 'Franka FR3', piper_x: 'AgileX PiPER-X'};
const cameras = {external: '外部相机', head: '头部相机', wrist: '腕部相机', left_wrist: '左腕相机', right_wrist: '右腕相机'};
const armNames = {arm: '单臂', left: '左臂', right: '右臂'};
const codePhases = new Set(['WAITING_AGENT', 'RUNNING']);
const imagePhases = new Set(['READY', 'WAITING_AGENT', 'RUNNING', 'PAUSED']);
const frozenPhases = new Set(['SUCCESS', 'FAILED', 'TIMEOUT', 'ERROR', 'REPORTING']);
const outcomeNames = {success: '成功', failed: '失败', timeout: '超时', ended: '主动结束', give_up: '主动放弃', error: '异常'};
const reasonNames = {
  native_success: '原生评测成功', native_failure: '原生评测失败', native_invalid: '原生评测无效',
  explore_success: '扩展阶段成功', explore_failure: '扩展阶段失败', explore_invalid: '扩展评分无效',
  native_timeout: '原生预算耗尽', training_timeout: '训练仿真预算耗尽',
  step_budget: '物理步数用尽', wall_timeout: '到达本轮时限',
  agent_timeout: 'Agent 长时间无操作', agent_end: 'Agent 主动结束', end: 'Agent 主动结束', give_up: 'Agent 主动放弃',
  skipped: '本轮已跳过', stopped: '桌面已终止批次', interrupted: '调度中断', error: '仿真或控制服务异常'
};
let state = {};
let online = false;
let generation = 0;
let revision = 0;
let currentCamera = '';
let mainCamera = '';
let lastFrame = 0;
let cameraChange = 0;
let frameTimer;
let frameRequest;
let frameQueued = false;
let bundle = null;
let viewMode = '';
let zoomedView = null;
let lookup = 0;
let lastMemory = '';
let measured = null;
let frozenFrame = false;
let cellsRev = -1;
let lastCell = null;
let lastDoc = '';
let lastLibrary = '';
let lastCamList = '';
let lastTelemetry = '';
let previouslySent = '';
let unknown = false;
let pending = new Set();
let pollTimer;
let requestNumber = 0;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function button(label, click) {
  const node = element('button', label, 'compact');
  node.type = 'button';
  node.onclick = click;
  return node;
}

function put(id, value, className) {
  const node = byId(id);
  const text = value == null ? '' : String(value);
  if (node.textContent !== text) node.textContent = text;
  if (className !== undefined) node.className = className;
}

function pretty(value) {
  if (Array.isArray(value)) return value.map(pretty).join('\n');
  if (value && typeof value === 'object') return value.zh || value.en || JSON.stringify(value, null, 2);
  return value == null ? '' : String(value);
}

function seconds(value) {
  if (!Number.isFinite(value)) return '—';
  const total = Math.max(0, Math.floor(value));
  const two = n => String(n).padStart(2, '0');
  const prefix = total >= 3600 ? two(Math.floor(total / 3600)) + ':' : '';
  return prefix + two(Math.floor(total / 60) % 60) + ':' + two(total % 60);
}

function hasExtension() {
  return state.mode === 'training' || state.mode === 'explore';
}

function budgetExpired() {
  return state.state === 'RUNNING' && Number.isFinite(state.remaining_s) && state.remaining_s <= 0;
}

function timingRule() {
  if (state.mode === 'steps' && state.step_budget > 0 && !Number.isFinite(state.budget_s)) {
    return '思考时场景冻结，动作和 robot.wait(n) 消耗本轮物理步数。';
  }
  return modes[state.mode]?.[1] || '';
}

function budgetValue(id, remaining, total) {
  const value = Number.isFinite(remaining) ? Math.max(0, remaining) : null;
  // Render the server clock, including sub-second native budgets. A local
  // countdown would drift during inference, a pause or a network outage.
  let text = '—';
  if (value != null) text = value > 0 && value < .01 ? '<0.01' : String(Number(value.toFixed(2)));
  put(id, text);
  byId(id).append(element('small', ' / ' + total + ' s'));
}

function renderTiming() {
  const s = state;
  const loading = s.state === 'LOADING';
  const configured = Number.isFinite(s.budget_s);
  const showBudget = configured && Boolean(s.experiment_id) && !['COMPLETED', 'STOPPED'].includes(s.state);
  const extended = s.budget_phase === 'extended';
  const showNative = showBudget && hasExtension() && Number.isFinite(s.native_budget_s);
  byId('budget').hidden = !showBudget;
  byId('native-budget').hidden = !showNative;
  byId('budget-phase').hidden = !showBudget || !s.budget_phase || loading;
  put('budget-phase', extended ? (s.mode === 'training' ? '扩展训练阶段' : '扩展探索阶段') : '原生阶段',
      extended ? 'warn' : '');
  put('time-label', loading ? '加载用时' : '墙钟用时');
  put('elapsed', seconds(loading ? s.load_s : s.elapsed_s));
  put('sim', Number.isFinite(s.sim_s) ? s.sim_s.toFixed(2) + ' s' : '—');
  put('steps', s.steps ?? '—');
  if (showBudget) {
    put('budget-label', s.budget_clock === 'wall' ? '本轮剩余 · 墙钟' : '本轮剩余 · 仿真');
    budgetValue('remaining', s.remaining_s, s.budget_s);
    if (showNative) budgetValue('native-remaining', s.native_remaining_s, s.native_budget_s);
  } else if (!configured) {
    // Older workers expose the wall timeout and a separate physical step cap.
    if (!loading && s.timeout_s > 0) byId('elapsed').append(element('small', ' / ' + seconds(s.timeout_s)));
    if (s.step_budget > 0) byId('steps').append(element('small', ' / ' + s.step_budget));
  }
}

function scoreText() {
  const s = state;
  if (!frozenPhases.has(s.state) || !('native_score' in s || 'exploration_score' in s)) return '';
  function score(value, success) {
    const result = typeof success === 'boolean' ? (success ? '成功' : '未成功') : '';
    const points = Number.isFinite(value) ? String(Number(value.toFixed(4))) : '';
    return [points, result].filter(Boolean).join(' · ') || '未评测';
  }
  const native = s.native_invalid ? '无效' : score(s.native_score, s.native_success);
  const parts = ['原生评分 ' + native];
  if (hasExtension()) {
    let extended = score(s.exploration_score, s.exploration_success);
    if (s.exploration_applicable === false) extended = '不适用';
    if (s.reason === 'explore_invalid') extended = '无效';
    parts.push('扩展评分 ' + extended);
  }
  return parts.join('　｜　');
}

function showTab(name, reveal = true) {
  if (reveal && byId('dock').hidden) toggleDock();
  for (const tab of document.querySelectorAll('[role=tab]')) {
    const active = tab.id === 'tab-' + name;
    tab.setAttribute('aria-selected', String(active));
    byId(tab.getAttribute('aria-controls')).hidden = !active;
  }
}

for (const tab of document.querySelectorAll('[role=tab]')) {
  tab.onclick = () => showTab(tab.id.slice(4));
}
byId('goal').onclick = () => showTab('task');
byId('motion').onclick = byId('arm-readout').onclick = () => showTab('status');

function notify(message, uncertain = false) {
  unknown ||= uncertain;
  put('message', message);
  byId('notice').hidden = !message;
  byId('ack').hidden = !unknown;
  byId('dismiss').hidden = unknown;
  if (report.open) put('report-error', message);
  controls();
}

byId('dismiss').onclick = () => notify('');
byId('ack').onclick = () => {
  unknown = false;
  notify('');
};

function endpoint(path) {
  return '/api/' + encodeURIComponent(state.experiment_id) + '/' + path;
}

async function json(url, body, timeout = 6000) {
  const options = {cache: 'no-store', signal: AbortSignal.timeout(timeout)};
  if (body !== undefined) {
    options.method = 'POST';
    options.headers = {'Content-Type': 'application/json'};
    options.body = JSON.stringify(body);
  }
  const response = await fetch(url, options);
  if (response.status === 401 || response.status === 403) throw new Error('auth');
  const data = await response.json();
  if (!response.ok) return {ok: false, uncertain: response.status >= 500, error: data.error || '工作站拒绝了请求'};
  return data;
}

function controls() {
  const ready = online && Boolean(state.experiment_id);
  const active = ready && codePhases.has(state.state);
  const busy = state.busy || state.moving || pending.has('code');
  const closing = pending.has('end') || pending.has('give_up') || budgetExpired();
  const locked = pending.has('start') || closing || pending.has('go_on') || pending.has('halt');
  const synced = state.cells_rev != null && cellsRev === state.cells_rev;
  const canRun = active && synced && !locked && !busy && !state.held && !unknown;
  byId('run').disabled = !canRun || !code.value.trim();
  byId('start').disabled = !canRun || state.state !== 'WAITING_AGENT';
  byId('end').disabled = !active || closing || pending.has('start');
  byId('finish-now').disabled = byId('give-up').disabled = byId('end').disabled;
  byId('recover').disabled = !active || !state.held || busy || locked;
  byId('halt').disabled = !active || !busy || pending.has('halt') || closing;
  byId('submit-report').disabled = !ready || state.state !== 'REPORTING' || pending.has('report');
  byId('ack').disabled = !ready || busy || !synced;
  let hint = '等待实验就绪';
  if (!online) hint = '等待工作站连接';
  else if (state.state === 'PAUSED') hint = '请在桌面继续实验';
  else if (budgetExpired()) hint = '等待终局判定';
  else if (state.held) hint = '请核对状态并恢复';
  else if (busy) hint = '正在执行，请等待结果';
  else if (active) hint = state.state === 'WAITING_AGENT' ? '仅观察与试算' : '⌘ / Ctrl + Enter 运行';
  else if (state.state === 'REPORTING') hint = '实验结束，请填写总结';
  if (unknown && active) hint = '请先核对执行结果';
  put('hint', hint);
}

// Every POST captures its experiment and phase at dispatch. Never retry an
// ambiguous write. Only the read-only state and observation loops reconnect.
async function command(action, body = {}) {
  if (!online || !state.experiment_id || pending.has(action)) return;
  const mine = generation;
  const path = endpoint(action);
  pending.add(action);
  controls();
  try {
    const answer = await json(path, body, action === 'code' ? 660000 : 12000);
    if (mine !== generation || (action === 'code' && frozenPhases.has(state.state))) return;
    if (action === 'code' && (answer.uncertain || answer.finished === false)) {
      notify('代码执行结果未知。请检查本轮记录和画面，确认末端状态后再继续。', true);
    } else if (!answer.ok && answer.cell == null) {
      notify(pretty(answer.error) || '请求未完成，请核对当前状态与结果。');
    } else if (action === 'report') {
      report.close();
      put('status', '已提交总结，等待保存。');
    } else if (action === 'go_on') {
      notify('已解除暂停。请重新观察并从未完成的动作继续。');
    }
  } catch (error) {
    if (mine !== generation || (action === 'code' && frozenPhases.has(state.state))) return;
    if (action === 'code') {
      notify('代码提交后连接中断，执行结果未知。请核对本轮执行结果、相机和机械臂状态，避免重复动作。', true);
    } else {
      notify('请求结果未知，请等待状态同步后核对。');
    }
  } finally {
    if (mine === generation) {
      pending.delete(action);
      // Keep controls locked until a fresh state after this write. Older
      // in-flight state responses must not overwrite the new phase.
      revision++;
      schedulePoll(0);
    }
  }
}

function sendCode() {
  if (byId('run').disabled) return;
  showTab('code');
  previouslySent = code.value;
  const random = crypto.getRandomValues(new Uint32Array(4)).join('-');
  const requestId = Date.now() + '-' + (++requestNumber) + '-' + random;
  command('code', {code: previouslySent, request_id: requestId, phase: state.state});
}

byId('start').onclick = () => command('start');
byId('run').onclick = sendCode;
byId('halt').onclick = () => command('halt');
byId('recover').onclick = () => command('go_on');
byId('end').onclick = () => {
  put('end-task', (state.title || state.task) + ' · ' + (models[state.robot] || ''));
  byId('finish').showModal();
};
byId('cancel-end').onclick = () => byId('finish').close();
for (const [id, action] of [['finish-now', 'end'], ['give-up', 'give_up']]) {
  byId(id).onclick = () => {
    byId('finish').close();
    command(action);
  };
}

function resetRound() {
  generation++;
  pending = new Set();
  cellsRev = -1;
  lastCell = null;
  lastDoc = lastLibrary = lastCamList = lastTelemetry = previouslySent = '';
  unknown = false;
  code.value = byId('search').value = '';
  byId('report-form').reset();
  for (const dialog of document.querySelectorAll('dialog[open]')) dialog.close();
  for (const id of ['cells', 'skills', 'task-doc', 'apis', 'cameras', 'feedback', 'arms']) byId(id).replaceChildren();
  byId('notice').hidden = byId('feedback').hidden = byId('cell-alert').hidden = true;
  put('report-error', '');
  put('cell-status', '暂无提交', '');
  showTab('code', false);
  edit();
  resetViews();
}

function phaseText() {
  if (state.state === 'WAITING_AGENT') {
    const waited = Number.isFinite(state.agent_wait_s) ? '已等待 ' + seconds(state.agent_wait_s) + ' · ' : '';
    return waited + '评测尚未开始。先查看任务指令、相机与技能，准备好后点击「开始实验」。';
  }
  if (budgetExpired()) return '本轮预算已用尽，等待仿真完成终局判定。';
  if (state.state === 'RUNNING') {
    if (state.held) return '动作已中断，请核对反馈后点击「故障恢复」。';
    return timingRule() + (state.budget_phase === 'extended' ? '原生结果已保存，可继续尝试。' : '');
  }
  if (state.state === 'PAUSED') return '实验已暂停，等待 Ubuntu 桌面继续。';
  if (state.state === 'REPORTING') return '本轮已结束，请在倒计时内提交总结。' + reportCountdown();
  if (state.state === 'COMPLETED') return '实验批次已完成。';
  if (['STOPPED', 'INTERRUPTED'].includes(state.state)) return '请在 Ubuntu 桌面核对保存进度并恢复队列。';
  return pretty(state.loading || reasonNames[state.reason] || state.reason) || phases[state.state] || '等待工作站';
}

function reportCountdown() {
  return state.report_remaining_s == null ? '' : '剩余 ' + seconds(Math.ceil(state.report_remaining_s));
}

function successAtCutoff() {
  return frozenPhases.has(state.state) && state.outcome === 'SUCCESS' &&
    (lastCell?.running || lastCell?.error || state.feedback?.ok === false || state.busy);
}

function renderOverview() {
  const s = state;
  const phase = phases[s.state] || s.state;
  const mode = modes[s.mode]?.[0] || '—';
  const success = ['SUCCESS', 'COMPLETED', 'RUNNING'].includes(s.state);
  const failure = ['FAILED', 'TIMEOUT', 'ERROR', 'STOPPED', 'INTERRUPTED'].includes(s.state);
  const color = success ? 'good' : failure ? 'bad' : s.state === 'PAUSED' ? 'warn' : '';
  put('phase', phase, 'tag ' + color);
  const done = s.state === 'COMPLETED';
  put('title', done ? '全部实验已完成' : s.title || s.task || phase);
  byId('title').title = byId('title').textContent;
  put('round', s.total ? '实验 ' + Math.min((s.index || 0) + 1, s.total) + ' / ' + s.total : '等待批次');
  const excluded = (s.skipped || 0) + (s.errors || 0);
  const counts = '成功 ' + (s.successes ?? '—') + ' · 失败 ' + (s.failures ?? '—');
  put('counts', s.total ? counts + (excluded ? ' · 异常或跳过 ' + excluded : '') : '');
  byId('progress').value = s.progress ?? ((s.completed || 0) / (s.total || 1));
  put('model', models[s.robot] || '机械臂待定');
  put('mode', mode);
  put('version', s.skills_enabled === false ? '技能已关闭' : '技能库 ' + (s.version == null ? '—' : 'v' + s.version));
  put('instruction', s.instruction || '等待本轮任务指令');
  byId('goal').title = s.instruction || '查看完整任务指令';
  renderTiming();
  const scores = scoreText();
  for (const id of ['scores', 'report-scores']) {
    byId(id).hidden = !scores;
    put(id, scores);
  }
  put('status', phaseText());
  byId('status').title = byId('status').textContent;
  const next = s.next_title ? '下一轮 · ' + s.next_title : s.total && !done ? '本批次最后一轮' : '';
  put('next', done ? '已完成 ' + (s.completed ?? s.total) + ' 轮' : next);
  byId('open-report').hidden = s.state !== 'REPORTING';
  if (s.state === 'REPORTING') {
    const outcome = outcomeNames[String(s.outcome).toLowerCase()] || s.outcome;
    const cutoff = successAtCutoff() ? '任务达成后仿真冻结，最后一段代码可能提前结束。' : '';
    put('verdict', [s.title || s.task, outcome, reasonNames[s.reason] || pretty(s.reason), cutoff].filter(Boolean).join(' · '));
    put('deadline', reportCountdown());
  }
}

function renderArms() {
  const held = state.held;
  const moving = state.moving;
  const arms = state.arms || {};
  const motion = held ? '已锁定' : moving ? '运动中' : state.busy ? '执行中' : Object.keys(arms).length ? '静止' : '等待数据';
  const tone = held ? 'bad' : moving || state.busy ? 'warn' : Object.keys(arms).length ? 'good' : '';
  put('motion', motion, 'compact ' + tone);
  const key = JSON.stringify(arms);
  if (key === lastTelemetry) return;
  lastTelemetry = key;
  const root = byId('arms');
  const readout = byId('arm-readout');
  readout.hidden = !Object.keys(arms).length;
  readout.replaceChildren();
  root.replaceChildren();
  for (const [name, arm] of Object.entries(arms)) {
    const row = element('div', null, 'arm');
    const coords = (arm.at || []).map(n => Number(n).toFixed(3)).join(', ');
    const angles = (arm.angles || []).join(' / ');
    const opening = Number.isFinite(arm.gripper) ? Math.round(arm.gripper * 100) + '%' : '—';
    const width = arm.width_cm == null ? opening : (arm.width_cm * 10).toFixed(1) + ' mm';
    const hold = arm.holding == null ? '持物未知' : arm.holding ? '持物' : '未检测到持物';
    const label = name === 'arm' ? 'TCP' : (armNames[name] || name) + ' TCP';
    readout.append(element('span', label + ' (' + (coords || '—') + ') m'), element('span', '夹爪 ' + width));
    const text = element('div');
    text.append(element('p', 'TCP (' + (coords || '—') + ') m'));
    text.append(element('small', '俯仰 / 偏航 / 滚转  ' + (angles || '—') + '°'));
    row.append(element('b', armNames[name] || name), text, element('span', '夹爪 ' + width + ' · ' + hold));
    root.append(row);
  }
  if (!root.children.length) root.append(element('p', '等待机械臂状态'));
}

const memoryStates = {confirmed: '已确认', predicted: '预测', needs_review: '待复核'};
const hiddenMemories = new Set();
const previewDialog = byId('preview');
const markersOn = () => !document.body.classList.contains('markers-off');
const lens = typeof createPrecisionViewer === 'function' ? createPrecisionViewer({
  locate,
  pin: async view => {
    const query = new URLSearchParams({frame: view.frame, camera: view.camera});
    return (await json(endpoint('pin?' + query))).ok;
  },
  title: camera => cameras[camera] || camera,
  cameraStatus: () => byId('stale').hidden ? '' : byId('stale').textContent,
  visible: marker => !hiddenMemories.has(marker.name),
  markersOn,
  toggleMarkers: () => setMarkers(!markersOn()),
  translate: zh => zh
}) : null;

function resetViews() {
  cameraChange++;
  lookup++;
  clearTimeout(frameTimer);
  frameRequest?.abort();
  lens?.close();
  currentCamera = mainCamera = collapsedCamera = viewMode = lastMemory = '';
  measured = zoomedView = bundle = null;
  frozenFrame = false;
  lastFrame = 0;
  byId('views').replaceChildren();
  byId('large-marks').replaceChildren();
  delete byId('large-marks').markerSignature;
  delete byId('views').dataset.count;
  byId('memory-list').replaceChildren();
  hiddenMemories.clear();
  put('memory-count', '空间记忆 0', 'compact');
  put('point', '');
  put('preview-point', '');
  byId('measurement').hidden = true;
  put('camera-info', '等待相机');
  put('pixel', '等待画面', '');
  setMarkers(true);
  sizeWorkspace();
  renderScreen();
}

function selectCamera(name) {
  if (!name || name === currentCamera) return;
  currentCamera = name;
  if (online && state.experiment_id && codePhases.has(state.state)) {
    json(endpoint('camera'), {camera: name}).catch(() => {});
  }
  if (viewMode === 'legacy') {
    bundle = null;
    frozenFrame = false;
    restartFrames();
  }
  renderScreen();
  renderDocs();
}

function renderScreen() {
  const canShow = imagePhases.has(state.state);
  const frozen = frozenPhases.has(state.state);
  const stale = Date.now() - lastFrame > 4500 || !online;
  const synced = viewMode === 'sync';
  const legacy = viewMode === 'legacy';
  put('vision-title', synced ? '同步观测' : '相机观测');
  byId('cameras').hidden = byId('enlarge').hidden = !legacy;
  byId('sync-time').hidden = byId('toggle-markers').hidden = byId('memory-count').hidden = !synced;
  byId('restore-views').hidden = !synced;
  byId('restore-views').disabled = !mainCamera;
  byId('tab-memory').hidden = !synced;
  byId('enlarge').disabled = !bundle;
  byId('empty').hidden = Boolean(bundle);
  byId('views').hidden = !bundle;
  byId('stale').hidden = !bundle || (canShow && !stale);
  put('stale', frozenFrame ? '终局冻结画面' : canShow ? '画面已过期，正在重连' : '本轮最后观测');
  lens?.updateStatus();
  byId('loader').hidden = !['LOADING', 'READY', 'SAVING', 'TRANSITIONING'].includes(state.state) && !canShow;
  put('placeholder', canShow ? '等待相机画面' : phases[state.state] || '正在连接工作站');
  let detail = pretty(state.loading || reasonNames[state.reason] || state.reason);
  if (state.state === 'LOADING' && Number.isFinite(state.load_s)) detail += '\n已加载 ' + seconds(state.load_s);
  if (state.state === 'COMPLETED') detail = '成功 ' + (state.successes ?? '—') + '  ·  失败 ' + (state.failures ?? '—');
  if (canShow && currentCamera) detail = online ? '正在连接相机' : '等待网络恢复';
  if (frozen && currentCamera) detail = '正在获取终局冻结画面';
  put('detail', detail);
  for (const option of document.querySelectorAll('button[data-camera]')) {
    option.disabled = !online || !(canShow || frozen);
    option.setAttribute('aria-pressed', String(option.dataset.camera === currentCamera));
  }
  const active = bundle?.views.find(view => view.camera === currentCamera);
  if (active) put('camera-info', currentCamera + ' · ' + active.width + ' × ' + active.height);
}

function renderCameras() {
  const list = state.cameras || [];
  const key = JSON.stringify(list);
  if (key !== lastCamList && list.length) {
    lastCamList = key;
    currentCamera = list.includes(currentCamera) ? currentCamera : list[0];
    byId('cameras').replaceChildren(...list.map(cam => {
      const control = button(cameras[cam] || cam, () => selectCamera(cam));
      control.dataset.camera = cam;
      control.title = cam;
      return control;
    }));
    restartFrames();
  }
  renderScreen();
}

function restartFrames() {
  clearTimeout(frameTimer);
  frameRequest?.abort();
  frameQueued = false;
  receiveFrame(++cameraChange);
}

function requestFreshFrame() {
  if (!currentCamera || !imagePhases.has(state.state)) return;
  if (frameRequest) frameQueued = true;
  else restartFrames();
}

async function decodeView(view) {
  const image = new Image();
  image.src = view.src;
  await image.decode();
  return {...view, width: view.width || image.naturalWidth, height: view.height || image.naturalHeight};
}

async function fetchViews(signal) {
  const options = {cache: 'no-store', signal};
  const expected = state.cameras?.length ? state.cameras : bundle?.views.map(view => view.camera) || [];
  if (viewMode !== 'legacy') {
    const response = await fetch(endpoint('views'), options);
    if (response.status !== 404) {
      if (!response.ok) throw new Error('views');
      const data = await response.json();
      // Decode the entire observation before replacing any image. Never mix
      // cameras from separate physics ticks, even when one decode is slow.
      const views = await Promise.all(expected.map(camera => {
        const view = data.views.find(item => item.camera === camera);
        if (!data.id || !view?.jpeg) throw new Error('incomplete observation');
        return decodeView({...view, frame: data.id, simTime: data.sim_time, src: 'data:image/jpeg;base64,' + view.jpeg});
      }));
      if (!views.length) throw new Error('missing cameras');
      return {...data, views, mode: 'sync'};
    }
  }
  // Workers launched before synchronized observations serve one JPEG at a time.
  const camera = currentCamera;
  const response = await fetch(endpoint('frame/' + encodeURIComponent(camera) + '.jpg'), options);
  if (!response.ok) throw new Error('frame');
  const file = await response.blob();
  const src = await new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
  return {mode: 'legacy', views: [await decodeView({camera, src})]};
}

async function receiveFrame(change) {
  if (!currentCamera || change !== cameraChange) return;
  const frozen = frozenPhases.has(state.state);
  const available = imagePhases.has(state.state) || frozen;
  if (online && available && !document.hidden && (!zoomedView || frozen)) {
    const request = new AbortController();
    frameRequest = request;
    const timeout = setTimeout(() => request.abort(), 6500);
    try {
      const next = await fetchViews(request.signal);
      if (change !== cameraChange || !online || !(imagePhases.has(state.state) || frozenPhases.has(state.state))) return;
      const switched = viewMode !== next.mode;
      bundle = next;
      viewMode = next.mode;
      frozenFrame = frozen;
      lastFrame = Date.now();
      renderViews();
      if (switched) renderDocs();
    } catch {
      // Keep the last complete set visible while the read-only loop reconnects.
    } finally {
      clearTimeout(timeout);
      if (frameRequest === request) frameRequest = null;
    }
    if (change === cameraChange) renderScreen();
  }
  if (change === cameraChange && !frozenFrame) {
    const live = state.moving || (state.state === 'RUNNING' && ['realtime', 'explore'].includes(state.mode));
    const wait = document.hidden || !online ? 1800 : frameQueued ? 0 : live ? 190 : state.busy ? 400 : 1250;
    frameQueued = false;
    frameTimer = setTimeout(() => receiveFrame(change), wait);
  }
}

function setMarkers(visible) {
  document.body.classList.toggle('markers-off', !visible);
  for (const control of document.querySelectorAll('[data-markers]')) {
    control.textContent = visible ? '隐藏标记' : '显示标记';
    control.setAttribute('aria-pressed', String(visible));
  }
  if (visible) scheduleLabels();
  lens?.redraw();
}

for (const control of document.querySelectorAll('[data-markers]')) {
  control.onclick = () => setMarkers(document.body.classList.contains('markers-off'));
}
byId('memory-count').onclick = () => showTab('memory');

function markerStatus(value) {
  return Object.hasOwn(memoryStates, value) ? value : 'needs_review';
}

// Keep projections exact. Place only the captions, reserving all measured
// points (including those of other objects) and each camera's controls first.
function placeLabels(layer) {
  const bounds = layer.getBoundingClientRect();
  if (!bounds.width || !layer.children.length) return;
  const controls = layer.closest('.view-tile')?.querySelectorAll('button') || [];
  const occupied = Array.from(controls, button => button.getBoundingClientRect());
  const labels = Array.from(layer.children, pin => {
    const dot = pin.getBoundingClientRect();
    occupied.push(dot);
    const text = pin.firstElementChild;
    const {width, height} = text.getBoundingClientRect();
    return {text, width, height, x: dot.left + dot.width / 2, y: dot.top + dot.height / 2,
      keypoint: pin.classList.contains('keypoint')};
  });
  labels.sort((a, b) => Number(a.keypoint) - Number(b.keypoint));
  for (const {text, width, height, x, y, keypoint} of labels) {
    const side = keypoint ? 1 : -1;
    const offsets = [[side, 0], [-side, 0], [0, -1], [0, 1],
      [side, -1], [side, 1], [-side, -1], [-side, 1]];
    text.style.visibility = 'hidden';
    for (const [dx, dy] of offsets) {
      const left = x + dx * (10 + width / 2) - width / 2;
      const top = y + dy * (9 + height / 2) - height / 2;
      const right = left + width, bottom = top + height;
      if (left < bounds.left || right > bounds.right || top < bounds.top || bottom > bounds.bottom) continue;
      if (occupied.some(box => left < box.right + 3 && right > box.left - 3 &&
          top < box.bottom + 3 && bottom > box.top - 3)) continue;
      occupied.push({left, right, top, bottom});
      text.style.left = 'calc(50% + ' + (left - x) + 'px)';
      text.style.top = 'calc(50% + ' + (top - y) + 'px)';
      text.style.visibility = 'visible';
      break;
    }
  }
}

let labelFrame;
function scheduleLabels() {
  if (labelFrame) return;
  labelFrame = requestAnimationFrame(() => {
    labelFrame = null;
    for (const layer of document.querySelectorAll('.markers')) placeLabels(layer);
  });
}
const labelObserver = new ResizeObserver(scheduleLabels);
labelObserver.observe(byId('views'));
labelObserver.observe(byId('preview-photo'));

function drawMarkers(layer, view) {
  const visible = (view.markers || []).filter(marker => !hiddenMemories.has(marker.name));
  const signature = JSON.stringify([view.width, view.height, visible]);
  if (signature === layer.markerSignature) return;
  layer.markerSignature = signature;
  const nodes = [];
  for (const marker of visible) {
    const [x, y] = marker.xy || [];
    if (!(x >= -.5 && y >= -.5 && x <= view.width - .5 && y <= view.height - .5)) continue;
    const pin = element('span', null, 'marker ' + markerStatus(marker.status));
    pin.classList.toggle('keypoint', Boolean(marker.keypoint));
    pin.style.left = ((x + .5) / view.width * 100) + '%';
    pin.style.top = ((y + .5) / view.height * 100) + '%';
    pin.append(element('span', [marker.name, marker.keypoint].filter(Boolean).join(' · ')));
    nodes.push(pin);
  }
  layer.replaceChildren(...nodes);
  if (nodes.length) scheduleLabels();
}

const workspace = byId('workspace');
const divider = byId('resize-dock');
const dock = byId('dock');
const views = byId('views');
let dockFraction = null;
let expanded = false;
let dragStart = null;
let collapsedCamera = '';

function viewOrder() {
  const tiles = Array.from(views.children);
  const focus = mainCamera || (tiles.length === 2 ? collapsedCamera : '');
  const first = tiles.find(tile => tile.view.camera === focus);
  return first ? [first, ...tiles.filter(tile => tile !== first)] : tiles;
}

// A pair of stacked wrist images adds their reciprocal aspect ratios. Solve
// for one common height so no view is cropped or stretched, even at 16:9.
function sizeWorkspace() {
  const width = workspace.clientWidth;
  const available = workspace.clientHeight - divider.offsetHeight;
  if (!width || available <= 0) return;
  const tiles = viewOrder();
  const [main = 4 / 3, side, lower] = tiles.map(tile => tile.view.width / tile.view.height);
  const gap = parseFloat(getComputedStyle(views).columnGap);
  const portrait = width < 600 && Boolean(side);
  const paired = side && !lower;
  const sideRatio = lower ? 1 / (1 / side + 1 / lower) : side;
  let ideal = width / main;
  if (portrait) {
    const sideHeight = lower ? (width - gap) / (side + lower) : width / side;
    ideal += gap + sideHeight;
  } else if (lower) {
    ideal = (width - gap + gap * sideRatio) / (main + sideRatio);
  } else if (paired) {
    ideal = (width - gap) / (main + side);
    if (mainCamera || dock.hidden) ideal = (dock.hidden ? .75 : .65) * (width - gap) / main;
  }
  const minDock = Math.min(matchMedia('(max-width: 880px)').matches ? 206 : 110, available * .48);
  const maxDock = available - Math.min(170, available * .34);
  const normal = available - Math.min(ideal, window.innerHeight * .77);
  const desired = expanded ? available * .64 : dockFraction == null ? normal : available * dockFraction;
  const dockHeight = dock.hidden ? 0 : Math.round(Math.max(minDock, Math.min(maxDock, desired)));
  workspace.style.setProperty('--dock-height', dockHeight + 'px');
  divider.setAttribute('aria-valuenow', Math.round(100 * dockHeight / available));
  divider.setAttribute('aria-valuemax', Math.round(100 * maxDock / available));
  if (!tiles.length) return;
  const height = Math.min(ideal, available - dockHeight);
  views.classList.toggle('portrait', portrait);
  if (portrait) {
    const ratio = lower ? side + lower : side * (mainCamera ? 1.6 : 1);
    const full = Math.min(width, (height - gap + (lower ? gap / ratio : 0)) / (1 / main + 1 / ratio));
    const top = full / main;
    const bottom = (full - (lower ? gap : 0)) / ratio;
    views.style.gridTemplateColumns = lower ? bottom * side + 'px ' + bottom * lower + 'px' : full + 'px';
    views.style.gridTemplateRows = top + 'px ' + bottom + 'px';
    tiles[1].style.width = bottom * side + 'px';
  } else {
    const full = height * main;
    const sideLimit = mainCamera && full * 2 < width - gap ? .92 * full : height * side;
    const rest = lower ? (height - gap) * sideRatio : Math.min(width - full - gap, sideLimit);
    views.style.gridTemplateColumns = full + 'px' + (side ? ' ' + rest + 'px' : '');
    views.style.gridTemplateRows = lower ? rest / side + 'px ' + rest / lower + 'px' : height + 'px';
    if (side) tiles[1].style.width = '';
  }
  scheduleLabels();
}

function arrangeViews() {
  const tiles = viewOrder();
  for (const [index, tile] of tiles.entries()) {
    tile.style.order = index;
    tile.style.width = '';
    const primary = !index && (tiles.length === 3 || Boolean(mainCamera) || (tiles.length === 2 && dock.hidden));
    tile.classList.toggle('main-view', primary);
    const action = tile.querySelector('.view-main');
    if (!action) continue;
    action.disabled = primary;
    action.setAttribute('aria-pressed', String(primary));
    action.textContent = primary ? '主视角' : '设为主视角';
  }
  byId('restore-views').disabled = !mainCamera;
  sizeWorkspace();
}

function changeMain(camera) {
  mainCamera = camera;
  if (!camera) collapsedCamera = '';
  selectCamera(camera || bundle?.views[0].camera);
  arrangeViews();
}
byId('restore-views').onclick = () => changeMain('');

function applyDock() {
  if (dock.hidden && !collapsedCamera) collapsedCamera = currentCamera;
  if (!dock.hidden) collapsedCamera = '';
  put('toggle-dock', dock.hidden ? '显示工作台' : '收起工作台');
  put('expand-dock', expanded && !dock.hidden ? '还原工作台' : '展开工作台');
  byId('toggle-dock').setAttribute('aria-expanded', String(!dock.hidden));
  byId('expand-dock').setAttribute('aria-pressed', String(expanded && !dock.hidden));
  arrangeViews();
}

function toggleDock() {
  dock.hidden = !dock.hidden;
  applyDock();
}
byId('toggle-dock').onclick = toggleDock;
byId('expand-dock').onclick = () => {
  expanded = dock.hidden || !expanded;
  dock.hidden = false;
  applyDock();
};
divider.ondblclick = () => {
  dockFraction = null;
  expanded = dock.hidden = false;
  applyDock();
};
function resizeDock(height) {
  expanded = false;
  dock.hidden = height < 40;
  if (!dock.hidden) dockFraction = height / (workspace.clientHeight - divider.offsetHeight);
  applyDock();
}
divider.onpointerdown = event => {
  if (!event.isPrimary || event.button !== 0) return;
  dragStart = {y: event.clientY, height: dock.offsetHeight};
  divider.setPointerCapture(event.pointerId);
  workspace.classList.add('dragging');
};
divider.onpointermove = event => {
  if (dragStart && event.isPrimary) resizeDock(dragStart.height + dragStart.y - event.clientY);
};
divider.onlostpointercapture = () => {
  dragStart = null;
  workspace.classList.remove('dragging');
};
divider.onkeydown = event => {
  const height = dock.offsetHeight;
  const target = {ArrowUp: height + 60, ArrowDown: height - 60, Home: 0, End: workspace.clientHeight};
  if (!Object.hasOwn(target, event.key)) return;
  event.preventDefault();
  resizeDock(target[event.key]);
};
new ResizeObserver(sizeWorkspace).observe(workspace);

function makeTile(camera, index) {
  const tile = element('div', null, 'view-tile');
  tile.dataset.camera = camera;
  const exposure = element('div', null, 'exposure');
  const image = new Image();
  if (!index) image.id = 'live';
  image.alt = cameras[camera] || camera;
  image.draggable = false;
  image.dataset.camera = camera;
  const layer = element('div', null, 'markers');
  layer.setAttribute('aria-hidden', 'true');
  exposure.append(image, layer);
  tile.append(exposure);
  if (viewMode === 'sync') {
    const select = button(image.alt, () => selectCamera(camera));
    select.dataset.camera = camera;
    select.className = 'view-label';
    select.title = camera + ' · 设为 Python 示例相机';
    const zoom = button('放大', () => enlarge(tile.view));
    zoom.className = 'view-zoom';
    zoom.setAttribute('aria-label', '放大' + image.alt);
    const main = button('设为主视角', () => changeMain(camera));
    main.className = 'view-main';
    main.title = image.alt + ' · 主视角';
    const options = element('div', null, 'view-options');
    options.append(main, zoom);
    tile.append(select, options);
  }
  bindImage(image, () => tile.view, false);
  return tile;
}

function renderViews() {
  const root = byId('views');
  const layout = bundle.mode + ':' + bundle.views.map(view => [view.camera, view.width, view.height].join('/')).join(',');
  const changed = root.dataset.layout !== layout || !root.children.length;
  if (changed) {
    if (!bundle.views.some(view => view.camera === mainCamera)) mainCamera = '';
    root.dataset.layout = layout;
    root.dataset.count = bundle.views.length;
    root.replaceChildren(...bundle.views.map((view, index) => makeTile(view.camera, index)));
    pixelHint();
  }
  bundle.views.forEach((view, index) => {
    const tile = root.children[index];
    tile.view = view;
    const image = tile.querySelector('img');
    image.style.aspectRatio = view.width + ' / ' + view.height;
    if (image.getAttribute('src') !== view.src) image.src = view.src;
    image.title = [view.camera, view.width + ' × ' + view.height, view.image_id].filter(Boolean).join(' · ');
    drawMarkers(tile.querySelector('.markers'), view);
    lens?.refresh(view);
  });
  if (changed) {
    arrangeViews();
    renderDocs();
  }
  if (viewMode === 'sync') {
    put('sync-time', Number.isFinite(bundle.sim_time) ? bundle.sim_time.toFixed(3) + ' s' : '');
    byId('sync-time').title = '同步帧 ' + bundle.id;
    renderMemory(bundle.memory || []);
  }
}

function triple(xyz, digits = 4) {
  return '(' + xyz.map(n => Number(n).toFixed(digits)).join(', ') + ')';
}

function renderMemory(memory) {
  const key = JSON.stringify(memory);
  if (key === lastMemory) return;
  lastMemory = key;
  const review = memory.filter(item => item.status === 'needs_review').length;
  const title = '空间记忆 ' + memory.length + (review ? ' · 待复核 ' + review : '');
  put('memory-count', title, 'compact' + (review ? ' warn' : ''));
  const root = byId('memory-list');
  const offset = root.scrollTop;
  const opened = new Set(Array.from(root.querySelectorAll('details[open]'), row => row.dataset.name));
  root.replaceChildren();
  for (const name of hiddenMemories) {
    if (!memory.some(item => item.name === name)) hiddenMemories.delete(name);
  }
  if (!memory.length) {
    root.append(element('h3', '本轮暂无空间记忆'),
      element('p', '点击相机画面测量三维位置，再用「记忆示例」将保存语句插入编辑器。', 'muted'));
  }
  for (const item of memory) {
    const entry = element('article', null, 'memory-row');
    const head = element('header');
    const status = markerStatus(item.status);
    const check = element('input');
    check.type = 'checkbox';
    check.checked = !hiddenMemories.has(item.name);
    check.title = '显示或隐藏「' + item.name + '」的所有重投影标记';
    check.setAttribute('aria-label', check.title);
    check.onchange = () => {
      if (check.checked) hiddenMemories.delete(item.name);
      else hiddenMemories.add(item.name);
      for (const tile of byId('views').children) drawMarkers(tile.querySelector('.markers'), tile.view);
      lens?.redraw();
    };
    head.append(check, element('h3', item.name), element('span', memoryStates[status], 'memory-state ' + status));
    const info = element('dl');
    function add(k, v) {
      if (v != null && v !== '') info.append(element('dt', k), element('dd', v));
    }
    if (item.xyz) add('XYZ · m', triple(item.xyz));
    if (item.rpy_deg) add('RPY · °', triple(item.rpy_deg, 2));
    for (const [name, xyz] of Object.entries(item.keypoints || {})) add(name + ' · m', triple(xyz));
    add('方向', Array.isArray(item.direction) ? triple(item.direction) : pretty(item.direction));
    if (item.arm) add('关联机械臂', armNames[item.arm] || item.arm);
    if (Number.isFinite(item.sim_time)) add('仿真时间', item.sim_time.toFixed(3) + ' s');
    if (item.timestamp != null) {
      const stamp = typeof item.timestamp === 'number' ? new Date(item.timestamp * 1000).toLocaleString() : item.timestamp;
      add('记录时间', stamp);
    }
    const details = element('details');
    details.dataset.name = item.name;
    details.open = opened.has(item.name);
    details.append(element('summary', item.xyz ? triple(item.xyz) + ' m' : '记忆详情'), info);
    entry.append(head, details);
    if (item.reason) entry.append(element('p', pretty(item.reason), 'warn'));
    const source = element('div', null, 'memory-source');
    const recorded = [cameras[item.camera] || item.camera, item.pixel && '(' + item.pixel.join(', ') + ')'];
    source.append(element('span', recorded.filter(Boolean).join(' · ')),
      button('插入读取', () => insert('print(robot.memory.get(' + JSON.stringify(item.name) + '))')));
    if (item.image_id) {
      const path = endpoint('memory/' + encodeURIComponent(item.image_id) + '.jpg');
      source.append(button('查看原图', () => preview(path, item.name + ' · 记忆原图')));
    }
    entry.append(source);
    root.append(entry);
  }
  root.scrollTop = offset;
}

function pixelHint(large = false) {
  const hint = viewMode === 'sync' ? '点击画面查询三维坐标' : frozenFrame ? '只读回看' : '点击画面插入像素坐标';
  put(large ? 'preview-pixel' : 'pixel', hint, '');
}

function coordinates(event, view) {
  if (!view) return null;
  const rect = event.currentTarget.getBoundingClientRect();
  const x = Math.floor((event.clientX - rect.left) * view.width / rect.width);
  const y = Math.floor((event.clientY - rect.top) * view.height / rect.height);
  return x >= 0 && y >= 0 && x < view.width && y < view.height ? [x, y] : null;
}

function bindImage(image, getView, large) {
  let pressed = null;
  const canSelect = () => online && (imagePhases.has(state.state) || frozenPhases.has(state.state)) &&
    (large || byId('stale').hidden || frozenFrame);
  image.onpointermove = event => {
    const view = getView();
    const point = coordinates(event, view);
    if (point) {
      const text = view.camera + ' (' + point.join(', ') + ')';
      put(large ? 'preview-pixel' : 'pixel', text, 'measured');
      if (!large) image.closest('.view-tile').dataset.pixel = text;
    }
  };
  image.onpointerleave = () => {
    if (!large) delete image.closest('.view-tile').dataset.pixel;
    pixelHint(large);
  };
  // A refresh can replace tile.view between pointerdown and click.
  image.onpointerdown = event => {
    if (!event.isPrimary || event.button !== 0) return;
    const view = getView();
    const point = coordinates(event, view);
    pressed = point && canSelect() ? {view, point, generation} : null;
  };
  image.onpointercancel = () => { pressed = null; };
  image.onclick = () => {
    const selection = pressed;
    pressed = null;
    if (!selection || selection.generation !== generation || !canSelect()) return;
    const {view, point} = selection;
    if (!view.frame) {
      if (!large && imagePhases.has(state.state)) insert('(' + point.join(', ') + ')', true);
      return;
    }
    selectCamera(view.camera);
    locate(view, point);
  };
}

function showMeasurement(text, result) {
  measured = result;
  put('point', text);
  byId('point').title = text;
  put('preview-point', text);
  byId('measurement').hidden = false;
  byId('insert-pixel').disabled = !result;
  byId('insert-xyz').disabled = !result?.xyz;
  byId('insert-memory').disabled = !result?.xyz || !result.imageId;
}

byId('dismiss-point').onclick = () => {
  lookup++;
  measured = null;
  byId('measurement').hidden = true;
};

async function locate(view, point) {
  const request = ++lookup;
  const [x, y] = point;
  const prefix = (cameras[view.camera] || view.camera) + ' (' + x + ', ' + y + ')';
  const query = new URLSearchParams({frame: view.frame, camera: view.camera, x, y});
  showMeasurement(prefix + ' · 查询中…', null);
  let answer;
  try {
    answer = await json(endpoint('locate?' + query));
  } catch {
    answer = {error: '定位连接中断，请重新观察'};
  }
  if (request !== lookup) return;
  const xyz = answer.ok && Array.isArray(answer.xyz) ? answer.xyz : null;
  const value = xyz ? 'XYZ ' + triple(xyz, 5) + ' m' : answer.error || '无有效深度，请换点重试';
  const time = Number.isFinite(view.simTime) ? ' · ' + view.simTime.toFixed(3) + ' s' : '';
  const text = prefix + ' · ' + value + time;
  showMeasurement(text, {point, xyz, camera: view.camera, imageId: answer.image_id || view.image_id});
  return text;
}

byId('insert-pixel').onclick = () => insert('(' + measured.point.join(', ') + ')', true);
byId('insert-xyz').onclick = () => insert('(' + measured.xyz.join(', ') + ')', true);
byId('insert-memory').onclick = () => {
  const camera = JSON.stringify(measured.camera);
  const imageId = JSON.stringify(measured.imageId);
  insert("print(robot.memory.save('抓取点', camera=" + camera + ', pixel=(' + measured.point.join(', ') +
    '), image_id=' + imageId + '))');
};

function preview(url, title, view = null) {
  if (lens) {
    lens.open(view || {src: url, caption: title});
    return;
  }
  zoomedView = view;
  const image = byId('large');
  previewDialog.toggleAttribute('data-view', Boolean(view));
  byId('preview-info').hidden = !view;
  byId('preview-markers').hidden = !view?.frame;
  byId('photo-error').hidden = true;
  if (view) {
    previewDialog.style.setProperty('--ratio', view.width / view.height);
    put('preview-point', view.camera + ' · ' + view.width + ' × ' + view.height);
    pixelHint(true);
  }
  drawMarkers(byId('large-marks'), view || {});
  image.src = url;
  put('preview-title', title);
  previewDialog.showModal();
}

function enlarge(view) {
  if (view) preview(view.src, (cameras[view.camera] || view.camera) + ' · 截图', view);
}

bindImage(byId('large'), () => zoomedView, true);
byId('large').onerror = () => { byId('photo-error').hidden = false; };
byId('enlarge').onclick = () => enlarge(bundle?.views[0]);
byId('close-preview').onclick = () => previewDialog.close();
previewDialog.onclose = () => {
  if (previewDialog.open) return;
  byId('large').removeAttribute('src');
  const wasZoomed = zoomedView;
  zoomedView = null;
  if (wasZoomed && currentCamera && !frozenFrame) restartFrames();
};

function edit() {
  const count = code.value.split('\n').length;
  put('lines', Array.from({length: count}, (_, i) => i + 1).join('\n'));
  byId('lines').scrollTop = code.scrollTop;
  controls();
}

function insert(text, inline = false) {
  if (dock.hidden) toggleDock();
  if (inline) {
    code.setRangeText(text, code.selectionStart, code.selectionEnd, 'end');
  } else {
    const at = code.value.length;
    const prefix = at && !code.value.endsWith('\n') ? '\n' : '';
    code.setRangeText(prefix + text, at, at, 'end');
    code.scrollTop = code.scrollHeight;
  }
  code.focus();
  edit();
}

code.oninput = edit;
code.onscroll = () => { byId('lines').scrollTop = code.scrollTop; };
code.onkeydown = event => {
  if (event.isComposing || event.repeat) return;
  if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    sendCode();
  }
};
byId('clear').onclick = () => {
  code.value = '';
  code.focus();
  edit();
};

function centerPixel() {
  const view = bundle?.views.find(view => view.camera === currentCamera);
  return '(' + Math.floor((view?.width || 640) / 2) + ', ' + Math.floor((view?.height || 480) / 2) + ')';
}

function snippets() {
  const dual = state.robot === 'piper_x';
  const arm = dual ? (currentCamera === 'right_wrist' ? "'right', " : "'left', ") : '';
  const camera = JSON.stringify(currentCamera || (dual ? 'head' : 'external'));
  const calls = {
    state: ['print(robot.state())', '读取末端位置、角度、关节和夹爪。'],
    frame: ['f = robot.frame(' + camera + ')\nprint(f["rgb"].shape, f["depth"].shape, f["sim_time"])',
      '同步 RGB-D，深度单位为米。内外参字段为 k、t_world_camera。'],
    to_world: ['p = robot.to_world(' + camera + ', ' + centerPixel() + ')\nprint(p)', '将示例像素替换为目标像素。检查 p.xyz 和 p.warning。'],
    goto: ['print(robot.goto(' + arm + 'by=(0, 0, 0.05), dry_run=True))',
      '试算相对位移。xyz 指定绝对位置，by 指定位移。确认路径后去掉 dry_run=True 才会移动。'],
    look: ['robot.look(' + camera + ', grid=True)', '带像素网格的截图，可用 crop、zoom 和 marks。'],
    image: ['rgb = robot.image(' + camera + ')\nprint(rgb.shape)', '获取 RGB 图像数组。'],
    camera: ['print(robot.camera(' + camera + '))', '查看相机标定。'],
    to_pixel: ['print(robot.to_pixel(p.xyz, ' + camera + '))', '将已有测量点 p.xyz 投影到当前相机。'],
    gripper: ['print(robot.gripper(' + arm + '"open"))', '开度为 open、close 或 0 到 1。运行前检查是否持物。'],
    wait: ['print(robot.wait(5))', '显式等待 5 个评测步（0.2 秒仿真时间）。n 为 1 到 200 的整数，每步 0.04 秒。'],
    home: ['print(robot.home())', '返回初始姿态。先确认上方和回程路径畅通。'],
    task: ['print(robot.task)', '读取本轮公开目标、机器人坐标系和相机信息。']
  };
  if (dual) calls.both = ['print(robot.both(left=dict(by=(0,0,0.03)), right=dict(by=(0,0,0.03))))', '双臂协调移动。'];
  if (viewMode === 'sync') {
    const observe = 'cam = ' + camera + '\nf = robot.frame(cam)\n';
    const source = 'camera=cam, pixel=' + centerPixel() + ', image_id=f["image_id"]';
    calls.frame[0] += '\nprint(f["image_id"])';
    calls['memory.list'] = ['print(robot.memory.list())', '列出本轮记忆。已确认点来自测量，预测点随夹爪更新，待复核点需要重新观测。'];
    calls['memory.save'] = [observe + 'print(robot.memory.save("抓取点", ' + source + '))',
      '替换示例像素，引用同一帧的 image_id。也可传入世界坐标 xyz，选填 rpy_deg、keypoints 和 direction。'];
    calls['memory.update'] = [observe + 'print(robot.memory.update("抓取点", ' + source + '))',
      "用 robot.memory.update(name, status='needs_review', reason='疑似滑移') 标记待复核。重新测量并用新像素或 xyz 更新后，才能恢复为已确认。"];
    calls['memory.get'] = ['print(robot.memory.get("抓取点"))', '读取位置、状态、方向和来源图像信息。'];
    calls['memory.relative'] = ['print(robot.memory.relative("抓取点", "目标点"))',
      '返回 a、b、从 a 指向 b 的 vector 及 distance_m。可用 keypoint_a、keypoint_b 指定关键点。'];
    const binding = dual ? (currentCamera === 'right_wrist' ? ', arm="right"' : ', arm="left"') : '';
    calls['memory.attach'] = ['print(robot.memory.attach("抓取点"' + binding + '))',
      '确认抓稳后绑定记忆。PiPER-X 要明确指定 arm="left" 或 arm="right"。'];
    calls['memory.detach'] = ['print(robot.memory.detach("抓取点"))', '放开物体后解除跟随，再观察并更新位置。'];
    calls['memory.delete'] = ['print(robot.memory.delete("抓取点"))', '删除本轮指定记忆。'];
  }
  if (state.skills_enabled) calls.skills = ['print(robot.skills.list())', '查询固定版本，按需使用 search、describe、check 和 run。'];
  return calls;
}

function addExample(name) {
  const call = snippets()[name];
  if (!call) return;
  insert(call[0]);
  if (name === 'to_world') {
    const pixel = centerPixel();
    const start = code.value.lastIndexOf(pixel);
    code.setSelectionRange(start, start + pixel.length);
  }
}

for (const item of document.querySelectorAll('[data-snippet]')) item.onclick = () => addExample(item.dataset.snippet);
byId('more').onchange = event => {
  addExample(event.target.value);
  event.target.value = '';
};

function renderDocs() {
  const s = state;
  const key = JSON.stringify([s.title, s.task, s.instruction, s.description, s.success_condition, s.images,
    s.robot, s.mode, s.version, s.skills_enabled, s.cameras, s.seed, s.eval_seed, s.attempt, s.agent_timeout_s,
    s.budget_s, s.budget_clock, s.native_step_limit, s.native_budget_s, s.step_budget, currentCamera, viewMode, centerPixel()]);
  if (key === lastDoc) return;
  lastDoc = key;
  const doc = byId('task-doc');
  doc.replaceChildren(element('h2', s.title || s.task || '等待任务指令'));
  if (s.instruction) doc.append(element('h3', '任务目标'), element('p', s.instruction));
  if (s.description && s.description !== s.instruction) doc.append(element('h3', '原生公开说明'), element('p', s.description));
  if (s.success_condition) doc.append(element('h3', '公开成功条件'), element('p', s.success_condition));
  if (s.images?.length) doc.append(element('h3', '目标参考图'));
  for (const [i, source] of (s.images || []).entries()) {
    const url = new URL(source, location.href);
    if (url.origin !== location.origin && !/^data:image\/(png|jpeg|webp);base64,/.test(source)) continue;
    const title = '目标参考图 ' + (i + 1);
    const control = button(title, () => preview(url.href, title));
    control.className = 'reference';
    const img = new Image();
    img.alt = title;
    img.src = url.href;
    control.replaceChildren(img);
    doc.append(control);
  }
  const meta = element('dl');
  function add(key, value) {
    if (value != null && value !== '') meta.append(element('dt', key), element('dd', value));
  }
  add('任务 ID', s.task);
  add('实验 ID', s.experiment_id);
  add('Episode ID', s.episode_id);
  add('机械臂', models[s.robot]);
  add('可用相机', (s.cameras || []).join(' · '));
  add('技能库', byId('version').textContent);
  add('实验模式', [modes[s.mode]?.[0], timingRule()].filter(Boolean).join(' · '));
  if (Number.isFinite(s.budget_s)) {
    const clock = s.budget_clock === 'wall' ? '墙钟时间' : '仿真时间';
    add('本轮预算', s.budget_s + ' 秒' + clock + '，点击「开始实验」后生效。');
  }
  if (s.native_step_limit > 0) {
    const nativeSeconds = s.native_budget_s ?? s.native_step_limit / 25;
    add('原生预算', s.native_step_limit + ' 个评测步（25 Hz），共 ' + nativeSeconds + ' 秒。每个评测步含 10 个物理步。');
  }
  if (hasExtension()) {
    add('评分阶段', '「原生剩余」按仿真秒数计算。达到原生时限后，若本轮仍有预算且场景允许，可继续操作。原生评分固定，扩展评分单独保存。');
  } else if (s.mode === 'realtime') {
    add('提交时限', '墙钟预算耗尽时停止接收动作。仿真完成原生步数后给出终局结果。');
  }
  add('布局种子', s.seed);
  add('评测种子', s.eval_seed);
  add('本轮尝试', s.attempt);
  if (s.agent_timeout_s > 0) add('无操作超时', s.agent_timeout_s + ' 秒');
  doc.append(meta, button('查看可用控制接口', () => showTab('help')), button('返回代码', () => showTab('code')));
  const apis = byId('apis');
  const dual = s.robot === 'piper_x';
  apis.replaceChildren(element('h2', models[s.robot] || 'SkyRUA'),
    element('p', dual ? "动作需指定 'left' 或 'right'，双臂可使用 robot.both。" : '单臂动作省略机械臂名称。'),
    element('p', '位置用米，角度用度，像素从左上角按 (列, 行) 计。' + (viewMode === 'sync'
      ? '点击相机或放大画面查询三维坐标。使用「记忆示例」插入原帧保存语句。点击相机名可切换示例使用的视角。'
      : '点击画面将坐标写到编辑器光标处。')),
    element('p', '运行快捷键为 ⌘ / Ctrl + Enter。插入示例后，请按当前观测修改参数并检查路径。'));
  const more = byId('more');
  more.replaceChildren(new Option('更多接口', ''));
  for (const [name, [sample, note]] of Object.entries(snippets())) {
    more.append(new Option(name, name));
    apis.append(element('h3', 'robot.' + name), element('p', note), element('pre', sample),
      button('插入 ' + name, () => addExample(name)));
  }
}

function showSkills() {
  const query = byId('search').value.trim().toLowerCase();
  const skills = state.skills_enabled ? state.skills || [] : [];
  const key = JSON.stringify([query, state.skills_enabled, skills]);
  if (key === lastLibrary) return;
  lastLibrary = key;
  const list = byId('skills');
  list.replaceChildren();
  const found = skills.filter(skill => [skill.id, skill.name, skill.description].join(' ').toLowerCase().includes(query));
  put('skill-count', found.length + ' / ' + skills.length);
  if (!found.length) {
    const message = state.skills_enabled === false ? '本批次已关闭技能调用，请使用基础动作。'
      : query ? '没有匹配的技能。' : '当前机械臂暂无可用技能。';
    list.append(element('p', message, 'muted'));
  }
  for (const skill of found) {
    const item = element('details');
    item.append(element('summary', skill.name || skill.id), element('p', skill.description));
    const fields = element('dl');
    for (const [key, title] of [['id', '技能 ID'], ['parameters', '参数'], ['preconditions', '使用条件'],
      ['limits', '能力边界'], ['effects', '预期效果'], ['recovery', '失败恢复'], ['stats', '验证记录']]) {
      if (skill[key] != null) fields.append(element('dt', title), element('dd', pretty(skill[key])));
    }
    item.append(fields);
    if (skill.example) {
      item.append(element('pre', skill.example));
      if (skill.example.includes('robot.skills.run(')) {
        const check = skill.example.replace('robot.skills.run(', 'robot.skills.check(');
        item.append(button('插入预检', () => insert(check + (check.startsWith('result = ') ? '\nprint(result)' : ''))));
      }
      item.append(button('插入示例代码', () => insert(skill.example)));
    }
    list.append(item);
  }
}
byId('search').oninput = showSkills;

function renderCellStatus() {
  if (!lastCell) return put('cell-status', '暂无提交', '');
  if (successAtCutoff()) return put('cell-status', '任务已成功', 'good');
  const failed = lastCell.error || state.feedback?.ok === false;
  let result = '代码已返回';
  if (lastCell.running) result = '正在执行';
  else if (lastCell.error) result = '代码错误';
  else if (state.feedback?.ok != null) result = failed ? '调用失败' : '调用成功';
  put('cell-status', '第 ' + lastCell.n + ' 段 · ' + result, failed ? 'bad' : '');
}

function renderFeedback() {
  const info = state.feedback;
  const lines = [];
  renderCellStatus();
  if (successAtCutoff()) {
    byId('feedback').hidden = false;
    put('feedback', '任务已成功，终局冻结可能截断动作。请核对最后画面和执行记录，直接提交总结。', 'good');
    return;
  }
  if (state.held) lines.push('运动已中断，请核对相机与末端状态。必要时点击「故障恢复」。');
  if (info && !state.busy) {
    const summary = [];
    if (info.ok === false) summary.push('调用失败');
    if (typeof info.reached === 'boolean') summary.push(info.reached ? '已到达目标' : '未到达目标');
    if (Number.isFinite(info.err_mm)) summary.push('跟踪误差 ' + info.err_mm.toFixed(2) + ' mm');
    if (info.refused) summary.push('规划拒绝');
    if (info.blocked || info.halt || info.interrupted) summary.push('运动中断');
    if (info.ok === false && info.retryable != null) summary.push(info.retryable ? '可重新检查后重试' : '请从当前状态重新规划');
    if (summary.length) lines.push(summary.join(' · '));
    if (Array.isArray(info.at)) lines.push('返回位置 (' + info.at.map(n => Number(n).toFixed(4)).join(', ') + ') m');
    if (info.completed?.length) lines.push('已完成阶段 ' + info.completed.join(' → '));
    if (info.stage && !info.ok) lines.push('停止阶段 ' + info.stage);
    if (info.reason || info.notes) lines.push(pretty(info.reason || info.notes));
    if (info.recovery?.length) lines.push(pretty(info.recovery));
  }
  byId('feedback').hidden = !lines.length;
  put('feedback', lines.join('\n'), state.held || info?.ok === false ? 'bad' : '');
}

function renderCells(cells) {
  lastCell = cells.at(-1);
  renderCellStatus();
  const error = pretty(lastCell?.error || '').trim();
  byId('cell-alert').hidden = !error;
  put('cell-alert', error.split('\n').at(-1));
  const root = byId('cells');
  const opened = new Set(Array.from(root.querySelectorAll('.cell[open]:not(:first-child)'), item => item.dataset.cell));
  root.replaceChildren();
  if (!lastCell) {
    root.append(element('p', '本轮代码输出、截图和错误将在这里显示。', 'muted'));
    return;
  }
  for (const cell of [...cells].reverse()) {
    const row = element('details', null, 'cell');
    row.dataset.cell = String(cell.n);
    row.open = cell === lastCell || opened.has(row.dataset.cell);
    const timing = cell.running ? '执行中' : (cell.seconds ?? '—') + ' s · ' + (cell.steps ?? '—') + ' 步';
    row.append(element('summary', '#' + cell.n + '  ' + timing, cell.error ? 'bad' : ''));
    if (cell.error) row.append(element('pre', pretty(cell.error), 'bad'));
    if (cell.output) row.append(element('pre', cell.output));
    if (cell.restarted) row.append(element('p', 'Python 上下文已重启，请重新定义变量。', 'warn'));
    for (const pic of cell.pictures || []) {
      const title = pic.caption || '查看截图 ' + pic.n;
      const path = endpoint('picture/' + encodeURIComponent(pic.n) + '.jpg');
      row.append(button(title, () => preview(path, title)));
    }
    const source = element('pre', cell.code, 'source');
    const recall = button('填回编辑器', () => {
      code.value = cell.code;
      code.focus();
      edit();
    });
    const submitted = element('details');
    submitted.append(element('summary', '查看本段代码'), source);
    row.append(submitted, recall);
    root.append(row);
  }
  byId('history').scrollTop = 0;
  if (!lastCell.running && previouslySent === lastCell.code) {
    if (!lastCell.error && !unknown && code.value === previouslySent) {
      code.value = '';
      edit();
    }
    previouslySent = '';
  }
}

async function refreshCells() {
  const wanted = state.cells_rev;
  if (!state.experiment_id || wanted == null || cellsRev === wanted) return;
  const mine = generation;
  const data = await json(endpoint('cells'));
  if (mine !== generation || !Array.isArray(data.cells) || data.rev < cellsRev) return;
  cellsRev = data.rev;
  renderCells(data.cells);
  controls();
}

function showReport() {
  if (state.state !== 'REPORTING' || report.open) return;
  byId('finish').close();
  byId('preview').close();
  lens?.close();
  report.showModal();
}

byId('open-report').onclick = showReport;
byId('review').onclick = () => report.close();
byId('report-form').onsubmit = event => {
  event.preventDefault();
  if (byId('submit-report').disabled) return;
  const data = Object.fromEntries(new FormData(event.target));
  for (const key of Object.keys(data)) {
    data[key] = data[key].trim();
    if (!data[key]) {
      put('report-error', '请填写每项总结和 Agent 自评。');
      event.target.elements.namedItem(key).focus();
      return;
    }
  }
  data.self_success = data.self_success === 'true';
  put('report-error', '');
  command('report', data);
};

function render(next) {
  const changed = next.batch_id !== state.batch_id || next.experiment_id !== state.experiment_id ||
    (state.episode_id && next.episode_id && next.episode_id !== state.episode_id);
  const newReport = next.state === 'REPORTING' && (changed || state.state !== 'REPORTING');
  const freeze = !changed && frozenPhases.has(next.state) && !frozenPhases.has(state.state);
  const started = !changed && ((!state.moving && next.moving) ||
    (state.state !== 'RUNNING' && next.state === 'RUNNING' && ['realtime', 'explore'].includes(next.mode)));
  const settled = !changed && !next.moving && !next.busy &&
    (state.moving || state.busy || next.cells_rev !== state.cells_rev);
  state = next;
  if (changed) resetRound();
  if (freeze) {
    unknown = false;
    byId('notice').hidden = true;
    put('pixel', '只读回看', '');
    // Replace the last live exposure with a post-freeze frame, even if a
    // previous live request is still in flight. Reviewing is read-only.
    if (currentCamera) restartFrames();
  }
  if (!codePhases.has(state.state)) byId('finish').close();
  if (state.state !== 'REPORTING') report.close();
  renderOverview();
  renderCameras();
  if (started || settled) requestFreshFrame();
  renderArms();
  renderDocs();
  showSkills();
  renderFeedback();
  controls();
  if (newReport) showReport();
}

function schedulePoll(delay) {
  clearTimeout(pollTimer);
  pollTimer = setTimeout(poll, delay);
}

async function poll() {
  const token = ++revision;
  try {
    const data = await json('/api/state');
    if (token !== revision) return;
    if (!data.state) throw new Error('state');
    online = true;
    put('network', '已连接', 'good');
    render(data);
    await refreshCells();
  } catch (error) {
    if (token !== revision) return;
    online = false;
    const denied = error.message === 'auth';
    put('network', denied ? '需要认证' : '重新连接中', 'bad');
    put('status', denied ? '请使用桌面显示的完整访问链接重新认证。' : '工作站连接中断，正在自动重连。请等待状态更新。');
    if (report.open) put('report-error', byId('status').textContent);
    controls();
    renderScreen();
  } finally {
    if (token === revision) schedulePoll(!online || document.hidden ? 1500 : state.busy ? 350 : 650);
  }
}

function heartbeat() {
  if (!document.hidden && online && state.experiment_id && state.state !== 'COMPLETED') {
    json(endpoint('heartbeat'), {}).catch(() => {});
  }
}

document.addEventListener('visibilitychange', () => {
  if (!document.hidden) {
    schedulePoll(0);
    requestFreshFrame();
  }
});
window.addEventListener('online', () => schedulePoll(0));
window.addEventListener('offline', () => {
  online = false;
  put('network', '重新连接中', 'bad');
  controls();
  renderScreen();
});
setInterval(heartbeat, 15000);
poll();
