/* =========================================================
   seña. — Detección de manos y arquitectura de reconocimiento LSP
   ---------------------------------------------------------
   - MediaPipe Hand Landmarker (Tasks Vision) en modo VIDEO.
   - GPU con alternativa automática a CPU.
   - Extracción de características por cuadro (132 valores).
   - Búfer de secuencias para un modelo temporal (TensorFlow.js).
   - Teclado dactilológico LSP: clasificador k-NN sobre muestras de
     referencia grabadas en el navegador, con rechazo por distancia.
   - Si no hay muestras o modelo, se indica claramente y NO se traduce nada.
   ========================================================= */

const APP_VERSION = '1.1.0';
const MP_VERSION = '0.10.14';
const MP_BASE = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}`;
const MP_WASM = `${MP_BASE}/wasm`;
const HAND_MODEL_REMOTE =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const TFJS_URL = 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';

// MediaPipe asume imagen espejada (selfie) al decidir la lateralidad.
// getUserMedia entrega el cuadro sin espejar (el espejo es solo CSS),
// por eso se invierte la etiqueta para obtener la mano real del señante.
const SWAP_HANDEDNESS = true;

const SIDES = ['Right', 'Left'];          // orden de los bloques de características
const FEATURES_PER_HAND = 66;             // presencia(1) + muñeca x,y(2) + 21×3 normalizados(63)
const FEATURES_PER_FRAME = FEATURES_PER_HAND * 2; // 132
const TRAIL_LENGTH = 24;
const MOTION_WINDOW_MS = 300;
const UI_INTERVAL_MS = 100;

const FINGERS = [
  { name: 'Pulgar',  mcp: 2,  pip: 3,  tip: 4 },
  { name: 'Índice',  mcp: 5,  pip: 6,  tip: 8 },
  { name: 'Medio',   mcp: 9,  pip: 10, tip: 12 },
  { name: 'Anular',  mcp: 13, pip: 14, tip: 16 },
  { name: 'Meñique', mcp: 17, pip: 18, tip: 20 },
];

const HAND_STYLE = {
  Right: { line: 'rgba(45, 226, 208, 0.9)', point: '#ffffff', fill: '#2de2d0' },
  Left:  { line: 'rgba(59, 130, 246, 0.9)', point: '#ffffff', fill: '#3b82f6' },
};

/* ---------- Referencias DOM ---------- */
const $ = (id) => document.getElementById(id);
const els = {
  stage: $('stage'), video: $('video'), canvas: $('overlay'),
  stageEmpty: $('stageEmpty'), stageLoading: $('stageLoading'), stageLoadingText: $('stageLoadingText'),
  errorBox: $('errorBox'),
  cameraBtn: $('cameraBtn'), cameraBtnText: $('cameraBtnText'), switchBtn: $('switchBtn'),
  drawToggle: $('drawToggle'), cameraHint: $('cameraHint'),
  trackPill: $('trackPill'), trackPillText: $('trackPillText'),
  statHands: $('statHands'), statPoints: $('statPoints'), statFps: $('statFps'),
  statLatency: $('statLatency'), statConf: $('statConf'), statState: $('statState'),
  delegateHint: $('delegateHint'),
  recStatus: $('recStatus'), recStatusTitle: $('recStatusTitle'), recStatusText: $('recStatusText'),
  spellPill: $('spellPill'), spellPillText: $('spellPillText'),
  spellStatus: $('spellStatus'), spellStatusTitle: $('spellStatusTitle'), spellStatusText: $('spellStatusText'),
  candLetter: $('candLetter'), candConf: $('candConf'), candConfBar: $('candConfBar'),
  holdText: $('holdText'), holdBar: $('holdBar'),
  output: $('output'), spaceBtn: $('spaceBtn'), backBtn: $('backBtn'), clearTextBtn: $('clearTextBtn'),
  copyBtn: $('copyBtn'), speakBtn: $('speakBtn'),
  stageCue: $('stageCue'), stageCueLetter: $('stageCueLetter'), stageCueText: $('stageCueText'),
  stageLetter: $('stageLetter'), stageLetterText: $('stageLetterText'), stageRing: $('stageRing'),
  keyboard: $('keyboard'), kbSummary: $('kbSummary'), modeWrite: $('modeWrite'), modeTrain: $('modeTrain'),
  trainPanel: $('trainPanel'), trainKey: $('trainKey'), trainTitle: $('trainTitle'), trainStatus: $('trainStatus'),
  trainRecordBtn: $('trainRecordBtn'), trainAllBtn: $('trainAllBtn'), trainClearBtn: $('trainClearBtn'),
  handSelect: $('handSelect'), sensRange: $('sensRange'), sensOut: $('sensOut'),
  holdRange: $('holdRange'), holdOut: $('holdOut'),
  exportBtn: $('exportBtn'), importBtn: $('importBtn'), importFile: $('importFile'), resetBtn: $('resetBtn'),
  toast: $('toast'),
  helpBtn: $('helpBtn'), helpDialog: $('helpDialog'),
  capLabel: $('capLabel'), capRecordBtn: $('capRecordBtn'), capDownloadBtn: $('capDownloadBtn'),
  capStatus: $('capStatus'), capLen: $('capLen'), capFeat: $('capFeat'),
  appVersion: $('appVersion'),
  handCards: { Right: $('handCard-Right'), Left: $('handCard-Left') },
};
const ctx = els.canvas.getContext('2d');

/* ---------- Estado ---------- */
const state = {
  manifest: null,
  vision: null,          // módulo MediaPipe
  landmarker: null,
  delegate: null,
  detectorPromise: null,
  stream: null,
  facing: 'user',
  mirror: true,
  running: false,
  starting: false,
  loopHandle: 0,
  loopKind: null,
  lastVideoTime: -1,
  lastTs: 0,
  fps: 0,
  latency: 0,
  lastFrameAt: 0,
  lastUiAt: 0,
  frames: 0,
  history: { Right: [], Left: [] },  // muñeca {x,y,t} para trayectoria y movimiento
  latest: null,                      // último análisis
  gpuFailed: false,
  spellSide: null,                   // mano que deletrea
  mode: 'write',                     // 'write' | 'train'
};

/* =========================================================
   Utilidades
   ========================================================= */
const sub = (a, b) => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z });
const dot = (a, b) => a.x * b.x + a.y * b.y + a.z * b.z;
const cross = (a, b) => ({ x: a.y * b.z - a.z * b.y, y: a.z * b.x - a.x * b.z, z: a.x * b.y - a.y * b.x });
const len = (a) => Math.hypot(a.x, a.y, a.z);
const dist = (a, b) => len(sub(a, b));
const angleDeg = (a, b) => {
  const d = len(a) * len(b);
  return d === 0 ? 0 : (Math.acos(Math.min(1, Math.max(-1, dot(a, b) / d))) * 180) / Math.PI;
};
const fmt = (n, d = 2) => (Number.isFinite(n) ? n.toFixed(d) : '—');

function setPill(el, textEl, kind, text) {
  el.className = `pill pill-${kind}${el.classList.contains('small') ? ' small' : ''}`;
  textEl.textContent = text;
}

function showError(html) {
  els.errorBox.innerHTML = html;
  els.errorBox.hidden = false;
}
function clearError() {
  els.errorBox.hidden = true;
  els.errorBox.textContent = '';
}

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = src;
    s.async = true;
    s.crossOrigin = 'anonymous';
    s.onload = resolve;
    s.onerror = () => reject(new Error(`No se pudo cargar ${src}`));
    document.head.appendChild(s);
  });
}

/* =========================================================
   Configuración (models/manifest.json)
   ========================================================= */
const DEFAULT_MANIFEST = {
  featureSpec: 'sena-v1',
  handLandmarker: { useLocal: false, localPath: 'models/hand_landmarker.task' },
  lsp: { enabled: false },
};

async function loadManifest() {
  try {
    const res = await fetch(`models/manifest.json?v=${APP_VERSION}`, { cache: 'no-cache' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    return { ...DEFAULT_MANIFEST, ...data };
  } catch (err) {
    console.warn('[seña] No se pudo leer models/manifest.json; se usa la configuración por defecto.', err);
    return DEFAULT_MANIFEST;
  }
}

/* =========================================================
   Detector de manos (MediaPipe)
   ========================================================= */
async function createLandmarker(delegate) {
  const { HandLandmarker, FilesetResolver } = state.vision;
  const fileset = await FilesetResolver.forVisionTasks(MP_WASM);
  const hl = state.manifest.handLandmarker || {};
  const modelAssetPath = hl.useLocal ? hl.localPath : HAND_MODEL_REMOTE;
  return HandLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath, delegate },
    runningMode: 'VIDEO',
    numHands: 2,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
}

async function initDetector() {
  if (state.landmarker) return state.landmarker;
  if (state.detectorPromise) return state.detectorPromise;

  state.detectorPromise = (async () => {
    try {
      els.stageLoadingText.textContent = 'Descargando MediaPipe…';
      state.vision = await import(`${MP_BASE}/vision_bundle.mjs`);
    } catch (err) {
      console.error('[seña] Error importando MediaPipe:', err);
      throw new UserError(
        'No se pudo descargar MediaPipe.',
        'Revisa tu conexión a internet o si alguna extensión/cortafuegos bloquea <code>cdn.jsdelivr.net</code>.'
      );
    }

    els.stageLoadingText.textContent = 'Cargando modelo de manos…';
    let landmarker = null;
    if (!state.gpuFailed) {
      try {
        landmarker = await createLandmarker('GPU');
        state.delegate = 'GPU';
      } catch (err) {
        console.warn('[seña] GPU no disponible, se usará CPU.', err);
        state.gpuFailed = true;
      }
    }
    if (!landmarker) {
      try {
        landmarker = await createLandmarker('CPU');
        state.delegate = 'CPU';
      } catch (err) {
        console.error('[seña] Error creando el detector:', err);
        throw new UserError(
          'No se pudo cargar el modelo de detección de manos.',
          'Comprueba tu conexión (se descargan archivos WASM y el modelo <code>hand_landmarker.task</code>) y recarga la página.'
        );
      }
    }
    state.landmarker = landmarker;
    els.delegateHint.textContent = `Procesamiento: ${state.delegate === 'GPU' ? 'GPU (WebGL)' : 'CPU (WASM)'} · MediaPipe ${MP_VERSION}`;
    return landmarker;
  })();

  try {
    return await state.detectorPromise;
  } finally {
    state.detectorPromise = null;
  }
}

async function fallbackToCpu() {
  if (state.delegate === 'CPU') return false;
  console.warn('[seña] Fallo en GPU durante la inferencia; cambiando a CPU.');
  state.gpuFailed = true;
  try { state.landmarker?.close(); } catch { /* ignorar */ }
  state.landmarker = null;
  try {
    state.landmarker = await createLandmarker('CPU');
    state.delegate = 'CPU';
    els.delegateHint.textContent = `Procesamiento: CPU (WASM) · MediaPipe ${MP_VERSION}`;
    return true;
  } catch (err) {
    console.error('[seña] Tampoco se pudo usar CPU:', err);
    return false;
  }
}

class UserError extends Error {
  constructor(title, detail) {
    super(title);
    this.title = title;
    this.detail = detail;
  }
}

/* =========================================================
   Cámara (WebRTC)
   ========================================================= */
function cameraErrorMessage(err) {
  const name = err?.name || '';
  if (name === 'NotAllowedError' || name === 'SecurityError')
    return ['Permiso de cámara denegado.', 'Habilita la cámara desde el icono del candado en la barra de direcciones y vuelve a intentarlo.'];
  if (name === 'NotFoundError' || name === 'OverconstrainedError')
    return ['No se encontró una cámara compatible.', 'Conecta una cámara o prueba con otro dispositivo.'];
  if (name === 'NotReadableError' || name === 'AbortError')
    return ['La cámara está siendo usada por otra aplicación.', 'Cierra otras apps o pestañas que usen la cámara y vuelve a intentarlo.'];
  return ['No se pudo iniciar la cámara.', err?.message || 'Error desconocido.'];
}

async function getStream(facing) {
  const base = { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30, max: 30 } };
  try {
    return await navigator.mediaDevices.getUserMedia({ audio: false, video: { ...base, facingMode: { ideal: facing } } });
  } catch (err) {
    if (err?.name === 'OverconstrainedError') {
      return navigator.mediaDevices.getUserMedia({ audio: false, video: true });
    }
    throw err;
  }
}

async function updateSwitchAvailability() {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const cams = devices.filter((d) => d.kind === 'videoinput');
    els.switchBtn.disabled = cams.length < 2 || !state.running;
    els.switchBtn.title = cams.length < 2 ? 'Solo hay una cámara disponible' : '';
  } catch {
    els.switchBtn.disabled = true;
  }
}

async function startCamera() {
  if (state.running || state.starting) return;
  clearError();

  if (!window.isSecureContext) {
    showError('<strong>La cámara requiere una conexión segura.</strong> Abre la página con <code>https://</code> o desde <code>http://localhost</code>.');
    return;
  }
  if (!navigator.mediaDevices?.getUserMedia) {
    showError('<strong>Tu navegador no permite acceder a la cámara.</strong> Usa una versión reciente de Chrome, Edge o Safari.');
    return;
  }

  state.starting = true;
  els.cameraBtn.disabled = true;
  els.stageEmpty.hidden = true;
  els.stageLoading.hidden = false;
  els.stageLoadingText.textContent = 'Solicitando permiso de cámara…';
  setPill(els.trackPill, els.trackPillText, 'load', 'Iniciando…');

  // El detector se carga en paralelo mientras se pide la cámara.
  const detectorReady = initDetector();
  detectorReady.catch(() => {}); // el error se gestiona más abajo

  try {
    state.stream = await getStream(state.facing);
    await attachStream(state.stream);
    els.stageLoadingText.textContent = 'Cargando detector de manos…';
    await detectorReady;

    state.running = true;
    state.lastVideoTime = -1;
    els.stageLoading.hidden = true;
    els.cameraBtn.classList.add('is-on');
    els.cameraBtnText.textContent = 'Detener cámara';
    els.capRecordBtn.disabled = false;
    els.capStatus.textContent = `Listo para grabar. Muestras en memoria: ${recorder.samples.length}`;
    updateTrainUI();
    setPill(els.trackPill, els.trackPillText, 'idle', 'Buscando manos');
    updateSwitchAvailability();
    scheduleLoop();
  } catch (err) {
    stopCamera(true);
    if (err instanceof UserError) {
      showError(`<strong>${err.title}</strong> ${err.detail}`);
    } else {
      const [t, d] = cameraErrorMessage(err);
      showError(`<strong>${t}</strong> ${d}`);
      console.warn('[seña] Error de cámara:', err);
    }
    setPill(els.trackPill, els.trackPillText, 'err', 'Error');
  } finally {
    state.starting = false;
    els.cameraBtn.disabled = false;
  }
}

async function attachStream(stream) {
  const v = els.video;
  v.srcObject = stream;
  await new Promise((resolve) => {
    if (v.readyState >= 1) return resolve();
    v.onloadedmetadata = () => resolve();
  });
  await v.play();

  const track = stream.getVideoTracks()[0];
  const settings = track?.getSettings?.() || {};
  const facing = settings.facingMode || state.facing;
  state.mirror = facing !== 'environment';
  els.stage.classList.toggle('mirror', state.mirror);
  els.stage.classList.add('live');
  v.dataset.deviceId = settings.deviceId || '';
  const label = track?.label ? ` · ${track.label}` : '';
  els.cameraHint.textContent = `Cámara: ${state.mirror ? 'frontal' : 'trasera'} · ${v.videoWidth}×${v.videoHeight}${label}`;
  resizeCanvas();
}

function stopTracks() {
  state.stream?.getTracks().forEach((t) => t.stop());
  state.stream = null;
}

function stopCamera(silent = false) {
  state.running = false;
  cancelLoop();
  stopTracks();
  els.video.srcObject = null;
  els.stage.classList.remove('live');
  ctx.clearRect(0, 0, els.canvas.width, els.canvas.height);
  els.stageLoading.hidden = true;
  els.stageEmpty.hidden = false;
  els.cameraBtn.classList.remove('is-on');
  els.cameraBtnText.textContent = 'Activar cámara';
  els.switchBtn.disabled = true;
  els.capRecordBtn.disabled = true;
  recorder.cancel();
  els.cameraHint.textContent = 'Cámara: —';
  state.history = { Right: [], Left: [] };
  state.fps = 0; state.latency = 0; state.lastFrameAt = 0;
  recognizer.reset();
  trainer.stop(false);
  writer.reset();
  speller.pushFrame(null);
  updateTrainUI();
  renderStats(null, true);
  renderHands(null);
  if (!silent) setPill(els.trackPill, els.trackPillText, 'off', 'Cámara apagada');
}

async function switchCamera() {
  if (!state.running) return;
  els.switchBtn.disabled = true;
  const next = state.facing === 'user' ? 'environment' : 'user';
  cancelLoop();
  stopTracks();
  try {
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: { exact: next }, width: { ideal: 640 }, height: { ideal: 480 } } });
    } catch (err) {
      // En computadoras no existe facingMode: se recorre la lista de cámaras.
      if (err?.name !== 'OverconstrainedError' && err?.name !== 'NotFoundError') throw err;
      const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
      const currentId = els.video.dataset.deviceId;
      const idx = cams.findIndex((c) => c.deviceId === currentId);
      const target = cams[(idx + 1) % cams.length];
      stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { deviceId: { exact: target.deviceId }, width: { ideal: 640 }, height: { ideal: 480 } } });
    }
    state.facing = next;
    state.stream = stream;
    state.history = { Right: [], Left: [] };
    recognizer.reset();
    await attachStream(stream);
    state.lastVideoTime = -1;
    scheduleLoop();
  } catch (err) {
    const [t, d] = cameraErrorMessage(err);
    showError(`<strong>${t}</strong> ${d}`);
    stopCamera();
  } finally {
    updateSwitchAvailability();
  }
}

/* =========================================================
   Bucle de procesamiento
   ========================================================= */
const hasVFC = 'requestVideoFrameCallback' in HTMLVideoElement.prototype;

function scheduleLoop() {
  if (!state.running) return;
  if (hasVFC) {
    state.loopKind = 'vfc';
    state.loopHandle = els.video.requestVideoFrameCallback(onFrame);
  } else {
    state.loopKind = 'raf';
    state.loopHandle = requestAnimationFrame(onFrame);
  }
}

function cancelLoop() {
  if (!state.loopHandle) return;
  if (state.loopKind === 'vfc') els.video.cancelVideoFrameCallback?.(state.loopHandle);
  else cancelAnimationFrame(state.loopHandle);
  state.loopHandle = 0;
}

let processing = false;
async function onFrame() {
  state.loopHandle = 0;
  if (!state.running) return;
  if (!processing) {
    processing = true;
    try {
      await processFrame();
    } finally {
      processing = false;
    }
  }
  scheduleLoop();
}

function resizeCanvas() {
  const w = els.video.videoWidth, h = els.video.videoHeight;
  if (w && h && (els.canvas.width !== w || els.canvas.height !== h)) {
    els.canvas.width = w;
    els.canvas.height = h;
  }
}

async function processFrame() {
  const v = els.video;
  if (!state.landmarker || v.readyState < 2 || v.paused) return;
  if (v.currentTime === state.lastVideoTime) return;
  state.lastVideoTime = v.currentTime;
  resizeCanvas();

  // MediaPipe exige marcas de tiempo estrictamente crecientes.
  let ts = performance.now();
  if (ts <= state.lastTs) ts = state.lastTs + 1;
  state.lastTs = ts;

  let result;
  const t0 = performance.now();
  try {
    result = state.landmarker.detectForVideo(v, ts);
  } catch (err) {
    console.warn('[seña] Error en la detección:', err);
    if (!(await fallbackToCpu())) {
      showError('<strong>El detector dejó de funcionar.</strong> Recarga la página para reintentarlo.');
      stopCamera();
    }
    return;
  }
  const t1 = performance.now();

  // Métricas suavizadas
  state.latency = state.latency ? state.latency * 0.85 + (t1 - t0) * 0.15 : t1 - t0;
  if (state.lastFrameAt) {
    const inst = 1000 / (t1 - state.lastFrameAt);
    state.fps = state.fps ? state.fps * 0.9 + inst * 0.1 : inst;
  }
  state.lastFrameAt = t1;

  const analysis = analyze(result, t1);
  state.latest = analysis;

  // Teclado dactilológico
  const spSide = pickSpellingHand(analysis);
  state.spellSide = spSide;
  speller.pushFrame(spSide ? analysis.hands[spSide] : null, spSide, t1);
  const desc = speller.descriptor();
  if (trainer.active) {
    trainer.onFrame(desc, t1);
  } else if (state.mode === 'write') {
    writer.update(desc ? speller.classify(desc) : null, t1);
  }

  draw(analysis);

  const features = frameFeatures(analysis);
  recognizer.push(features, analysis.count > 0);
  recorder.push(features);

  if (t1 - state.lastUiAt > UI_INTERVAL_MS) {
    state.lastUiAt = t1;
    renderStats(analysis);
    renderHands(analysis);
  }
}

/* =========================================================
   Análisis geométrico
   ========================================================= */
function analyze(result, now) {
  const hands = { Right: null, Left: null };
  const lms = result?.landmarks || [];
  const world = result?.worldLandmarks || [];
  const handed = result?.handedness || result?.handednesses || [];
  const aspect = els.video.videoWidth / (els.video.videoHeight || 1);
  let confSum = 0;

  lms.forEach((lm, i) => {
    const cat = handed[i]?.[0];
    let side = cat?.categoryName === 'Left' ? 'Left' : 'Right';
    if (SWAP_HANDEDNESS) side = side === 'Left' ? 'Right' : 'Left';
    if (hands[side]) side = side === 'Left' ? 'Right' : 'Left'; // dos manos con la misma etiqueta
    if (hands[side]) return;
    const score = cat?.score ?? 0;
    confSum += score;
    hands[side] = describeHand(lm, world[i], side, score, aspect);
  });

  // Historial de muñeca para trayectoria y movimiento
  for (const side of SIDES) {
    const h = state.history[side];
    if (hands[side]) {
      const w = hands[side].landmarks[0];
      h.push({ x: w.x, y: w.y, t: now });
      if (h.length > TRAIL_LENGTH) h.shift();
      hands[side].motion = describeMotion(h, aspect);
    } else if (h.length) {
      h.length = 0;
    }
  }

  const count = (hands.Right ? 1 : 0) + (hands.Left ? 1 : 0);
  return { hands, count, confidence: count ? confSum / count : 0 };
}

function describeHand(lm, worldLm, side, score, aspect) {
  // Coordenadas corregidas por relación de aspecto para medir ángulos sin deformación
  const p = lm.map((q) => ({ x: q.x * aspect, y: q.y, z: q.z * aspect }));
  const geo = worldLm && worldLm.length === 21 ? worldLm : p;

  const fingers = FINGERS.map((f, idx) => {
    const a = sub(geo[f.pip], geo[f.mcp]);
    const b = sub(geo[f.tip], geo[f.pip]);
    const bend = angleDeg(a, b);
    let extended;
    if (idx === 0) {
      // Pulgar: recto y alejado de la base del meñique
      extended = bend < 35 && dist(geo[4], geo[17]) > dist(geo[3], geo[17]);
    } else {
      extended = bend < 45 && dist(geo[f.tip], geo[0]) > dist(geo[f.pip], geo[0]);
    }
    return { name: f.name, extended, bend };
  });

  // Normal de la palma (en espacio de imagen, z hacia la cámara es negativo)
  const n = cross(sub(p[5], p[0]), sub(p[17], p[0]));
  const nl = len(n) || 1;
  const sign = side === 'Right' ? 1 : -1;
  const palm = { x: (n.x / nl) * sign, y: (n.y / nl) * sign, z: (n.z / nl) * sign };
  const orientation = palmLabel(palm);

  // Dirección de los dedos (muñeca → base del dedo medio)
  const dir = sub(p[9], p[0]);
  const pointing = directionLabel(dir.x, dir.y);

  const xs = lm.map((q) => q.x), ys = lm.map((q) => q.y);
  const bbox = { minX: Math.min(...xs), maxX: Math.max(...xs), minY: Math.min(...ys), maxY: Math.max(...ys) };

  return {
    side, score, landmarks: lm, fingers, palm, orientation, pointing, bbox,
    extendedCount: fingers.filter((f) => f.extended).length,
    motion: { label: '—', speed: 0 },
  };
}

function palmLabel(v) {
  const ax = Math.abs(v.x), ay = Math.abs(v.y), az = Math.abs(v.z);
  if (az >= ax && az >= ay) return v.z < 0 ? 'Hacia la cámara' : 'Dorso hacia la cámara';
  if (ay >= ax) return v.y < 0 ? 'Hacia arriba' : 'Hacia abajo';
  // x positivo en la imagen sin espejar = izquierda del señante
  return v.x > 0 ? 'Hacia su izquierda' : 'Hacia su derecha';
}

function directionLabel(dx, dy) {
  if (Math.abs(dy) >= Math.abs(dx)) return dy < 0 ? 'Arriba' : 'Abajo';
  return dx > 0 ? 'Hacia su izquierda' : 'Hacia su derecha';
}

function describeMotion(hist, aspect) {
  if (hist.length < 3) return { label: 'Quieta', speed: 0 };
  const last = hist[hist.length - 1];
  let first = hist[0];
  for (let i = hist.length - 1; i >= 0; i--) {
    if (last.t - hist[i].t > MOTION_WINDOW_MS) { first = hist[i]; break; }
    first = hist[i];
  }
  const dt = (last.t - first.t) / 1000;
  if (dt <= 0) return { label: 'Quieta', speed: 0 };
  const dx = (last.x - first.x) * aspect, dy = last.y - first.y;
  const speed = Math.hypot(dx, dy) / dt; // fracción del alto de imagen por segundo
  if (speed < 0.18) return { label: 'Quieta', speed };
  return { label: `Moviéndose ${directionLabel(dx, dy).toLowerCase()}`, speed };
}

/* =========================================================
   Características para el modelo LSP (especificación sena-v1)
   Por cada mano [Derecha, Izquierda]:
     [presente, muñeca_x, muñeca_y, (x,y,z)×21 relativos a la muñeca y
      escalados por la distancia muñeca–base del dedo medio]
   Total: 132 valores por cuadro.
   ========================================================= */
function frameFeatures(analysis) {
  const out = new Array(FEATURES_PER_FRAME).fill(0);
  SIDES.forEach((side, s) => {
    const h = analysis.hands[side];
    if (!h) return;
    const lm = h.landmarks;
    const w = lm[0];
    const scale = dist(lm[0], lm[9]) || 1e-6;
    const o = s * FEATURES_PER_HAND;
    out[o] = 1;
    out[o + 1] = w.x;
    out[o + 2] = w.y;
    for (let i = 0; i < 21; i++) {
      out[o + 3 + i * 3] = (lm[i].x - w.x) / scale;
      out[o + 4 + i * 3] = (lm[i].y - w.y) / scale;
      out[o + 5 + i * 3] = (lm[i].z - w.z) / scale;
    }
  });
  return out;
}

/* =========================================================
   Dibujo
   ========================================================= */
function draw(analysis) {
  const { width: W, height: H } = els.canvas;
  ctx.clearRect(0, 0, W, H);
  if (!els.drawToggle.checked) return;
  const scale = Math.max(1, Math.min(W, H) / 480);
  const connections = state.vision.HandLandmarker.HAND_CONNECTIONS;

  for (const side of SIDES) {
    const h = analysis.hands[side];
    if (!h) continue;
    const style = HAND_STYLE[side];

    // Trayectoria de la muñeca
    const hist = state.history[side];
    if (hist.length > 1) {
      ctx.lineCap = 'round';
      for (let i = 1; i < hist.length; i++) {
        const a = i / hist.length;
        ctx.strokeStyle = style.fill;
        ctx.globalAlpha = a * 0.6;
        ctx.lineWidth = 2 + 4 * a * scale;
        ctx.beginPath();
        ctx.moveTo(hist[i - 1].x * W, hist[i - 1].y * H);
        ctx.lineTo(hist[i].x * W, hist[i].y * H);
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }

    // Conexiones (la mano que deletrea se resalta)
    const lm = h.landmarks;
    const dim = analysis.count === 2 && state.spellSide && state.spellSide !== side;
    ctx.globalAlpha = dim ? 0.45 : 1;
    ctx.strokeStyle = style.line;
    ctx.lineWidth = (dim ? 2 : 3.5) * scale;
    ctx.lineCap = 'round';
    ctx.beginPath();
    for (const { start, end } of connections) {
      ctx.moveTo(lm[start].x * W, lm[start].y * H);
      ctx.lineTo(lm[end].x * W, lm[end].y * H);
    }
    ctx.stroke();

    // Puntos (la profundidad z modula el tamaño)
    for (let i = 0; i < lm.length; i++) {
      const r = Math.max(2.5, (4.5 - lm[i].z * 18)) * scale;
      const isTip = i === 4 || i === 8 || i === 12 || i === 16 || i === 20;
      ctx.beginPath();
      ctx.arc(lm[i].x * W, lm[i].y * H, isTip ? r * 1.25 : r, 0, Math.PI * 2);
      ctx.fillStyle = isTip ? style.fill : style.point;
      ctx.fill();
      ctx.lineWidth = 1.5 * scale;
      ctx.strokeStyle = 'rgba(3,6,13,0.8)';
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }
}

/* =========================================================
   Paneles
   ========================================================= */
function renderStats(a, reset = false) {
  if (reset || !a) {
    els.statHands.textContent = '0';
    els.statPoints.textContent = '0';
    els.statFps.textContent = '—';
    els.statLatency.textContent = '—';
    els.statConf.textContent = '—';
    els.statState.textContent = 'Inactivo';
    return;
  }
  els.statHands.textContent = String(a.count);
  els.statPoints.textContent = String(a.count * 21);
  els.statFps.textContent = state.fps ? Math.round(state.fps) : '—';
  els.statLatency.textContent = state.latency ? state.latency.toFixed(1) : '—';
  els.statConf.textContent = a.count ? `${Math.round(a.confidence * 100)}%` : '—';
  const label = a.count === 0 ? 'Sin manos' : a.count === 1 ? 'Siguiendo 1 mano' : 'Siguiendo 2 manos';
  els.statState.textContent = label;
  setPill(els.trackPill, els.trackPillText, a.count ? 'ok' : 'idle', a.count ? label : 'Buscando manos');
}

function renderHands(a) {
  for (const side of SIDES) {
    const card = els.handCards[side];
    const body = card.querySelector('[data-role="body"]');
    const pill = card.querySelector('[data-role="presence"]');
    const pillText = pill.querySelector('span:last-child');
    const h = a?.hands[side];
    if (!h) {
      setPill(pill, pillText, 'off', 'No detectada');
      if (!a || !body.querySelector('.hand-empty')) {
        body.innerHTML = `<p class="hand-empty">${state.running ? 'Muestra esta mano a la cámara.' : 'Activa la cámara para analizar.'}</p>`;
      }
      continue;
    }
    setPill(pill, pillText, 'ok', `${Math.round(h.score * 100)}%`);
    if (!body.querySelector('.fingers')) body.innerHTML = handTemplate();
    const fingerEls = body.querySelectorAll('.finger');
    h.fingers.forEach((f, i) => {
      fingerEls[i].classList.toggle('on', f.extended);
      fingerEls[i].title = `${f.name}: ${f.extended ? 'extendido' : 'flexionado'} (${Math.round(f.bend)}°)`;
    });
    const w = h.landmarks[0];
    const set = (k, v) => { body.querySelector(`[data-k="${k}"]`).textContent = v; };
    set('ext', `${h.extendedCount} de 5`);
    set('palm', h.orientation);
    set('dir', h.pointing);
    set('motion', h.motion.label);
    set('xyz', `${fmt(w.x)}, ${fmt(w.y)}, ${fmt(w.z, 3)}`);
    set('pos', positionLabel(w));
  }
}

function handTemplate() {
  const fingers = FINGERS.map((f) => `<div class="finger"><div class="bar-v"></div><span>${f.name}</span></div>`).join('');
  return `
    <div class="fingers">${fingers}</div>
    <dl class="kv">
      <dt>Dedos extendidos</dt><dd data-k="ext">—</dd>
      <dt>Palma</dt><dd data-k="palm">—</dd>
      <dt>Dirección de los dedos</dt><dd data-k="dir">—</dd>
      <dt>Movimiento</dt><dd data-k="motion">—</dd>
      <dt>Posición en el encuadre</dt><dd data-k="pos">—</dd>
      <dt>Muñeca (x, y, z)</dt><dd class="mono" data-k="xyz">—</dd>
    </dl>`;
}

function positionLabel(w) {
  const v = w.y < 0.33 ? 'superior' : w.y > 0.66 ? 'inferior' : 'centro';
  // Se expresa como se ve en pantalla
  const sx = state.mirror ? 1 - w.x : w.x;
  const hz = sx < 0.33 ? 'izquierda' : sx > 0.66 ? 'derecha' : 'centro';
  if (v === 'centro' && hz === 'centro') return 'Centro';
  if (v === 'centro') return `Centro ${hz}`;
  if (hz === 'centro') return `Zona ${v}`;
  return `Zona ${v} ${hz}`;
}

/* =========================================================
   Reconocedor LSP (modelo temporal opcional con TensorFlow.js)
   ========================================================= */
const recognizer = {
  status: 'pending',
  model: null,
  labels: [],
  cfg: null,
  buffer: [],
  sinceLast: 0,
  busy: false,
  lastLabel: null,
  lastAt: 0,
  transcript: [],

  async init(manifest) {
    const cfg = manifest.lsp || {};
    if (!cfg.enabled) {
      this.setStatus('pending');
      return;
    }
    this.cfg = {
      sequenceLength: 30, featuresPerFrame: FEATURES_PER_FRAME, threshold: 0.8, stride: 5, cooldownMs: 1200,
      ...cfg,
    };
    if (this.cfg.featuresPerFrame !== FEATURES_PER_FRAME) {
      this.setStatus('error', `El modelo espera ${this.cfg.featuresPerFrame} valores por cuadro, pero la app genera ${FEATURES_PER_FRAME} (especificación ${manifest.featureSpec}).`);
      return;
    }
    this.setStatus('loading');
    try {
      if (!window.tf) await loadScript(TFJS_URL);
      const [model, labels] = await Promise.all([
        cfg.modelType === 'graph'
          ? window.tf.loadGraphModel(`${cfg.modelPath}?v=${APP_VERSION}`)
          : window.tf.loadLayersModel(`${cfg.modelPath}?v=${APP_VERSION}`),
        fetch(`${cfg.labelsPath}?v=${APP_VERSION}`, { cache: 'no-cache' }).then((r) => {
          if (!r.ok) throw new Error(`labels HTTP ${r.status}`);
          return r.json();
        }),
      ]);
      this.model = model;
      this.labels = Array.isArray(labels) ? labels : labels.labels;
      if (!Array.isArray(this.labels) || this.labels.length === 0) throw new Error('labels.json vacío o inválido');
      this.setStatus('ready');
    } catch (err) {
      console.error('[seña] Error cargando el modelo LSP:', err);
      this.model = null;
      this.setStatus('error', 'No se pudo cargar el modelo LSP. Revisa las rutas en models/manifest.json. El detector de manos sigue funcionando.');
    }
  },

  setStatus(s, detail) {
    this.status = s;
    els.recStatus.dataset.state = s;
    const texts = {
      pending: ['Modelo de palabras pendiente',
        'No hay un modelo de palabras LSP integrado. El teclado dactilológico funciona de forma independiente.'],
      loading: ['Cargando modelo LSP…', 'Descargando TensorFlow.js y el modelo entrenado.'],
      ready: ['Modelo de palabras LSP activo',
        `${this.labels.length} señas en el vocabulario · ventana de ${this.cfg?.sequenceLength} cuadros · umbral ${Math.round((this.cfg?.threshold || 0) * 100)}%`],
      error: ['Modelo LSP no disponible', detail || 'Error desconocido.'],
    };
    const [title, text] = texts[s];
    els.recStatusTitle.textContent = title;
    els.recStatusText.textContent = s === 'error' ? detail : text;
  },

  reset() {
    this.buffer.length = 0;
    this.sinceLast = 0;
  },

  push(features, hasHands) {
    if (this.status !== 'ready') return;
    const L = this.cfg.sequenceLength;
    this.buffer.push(features);
    if (this.buffer.length > L) this.buffer.shift();
    this.sinceLast++;
    if (!hasHands || this.buffer.length < L || this.sinceLast < this.cfg.stride || this.busy) return;
    this.sinceLast = 0;
    this.predict();
  },

  async predict() {
    this.busy = true;
    const tf = window.tf;
    const L = this.cfg.sequenceLength;
    let input, output;
    try {
      input = tf.tensor3d([this.buffer.slice(-L)], [1, L, FEATURES_PER_FRAME]);
      output = this.model.predict(input);
      const probs = await output.data();
      let best = 0;
      for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
      this.show(this.labels[best] ?? `#${best}`, probs[best]);
    } catch (err) {
      console.error('[seña] Error en la predicción:', err);
      this.setStatus('error', 'El modelo LSP falló durante la predicción. Verifica que su entrada sea [1, secuencia, 132].');
    } finally {
      input?.dispose();
      output?.dispose?.();
      this.busy = false;
    }
  },

  show(label, conf) {
    if (conf < this.cfg.threshold) return; // por debajo del umbral no se afirma nada
    const now = performance.now();
    if (label === this.lastLabel && now - this.lastAt < this.cfg.cooldownMs) return;
    this.lastLabel = label;
    this.lastAt = now;
    writer.appendWord(label, conf);
  },
};

/* =========================================================
   Grabador de muestras (para construir el dataset)
   ========================================================= */
const recorder = {
  length: 30,
  samples: [],
  current: null,
  countdown: 0,

  configure(manifest) {
    this.length = manifest.lsp?.sequenceLength || 30;
    els.capLen.textContent = String(this.length);
    els.capFeat.textContent = String(FEATURES_PER_FRAME);
  },

  start() {
    const label = els.capLabel.value.trim().toUpperCase();
    if (!label) {
      els.capStatus.textContent = 'Escribe primero la etiqueta de la seña.';
      els.capLabel.focus();
      return;
    }
    if (this.current || this.countdown) return;
    let n = 3;
    els.capRecordBtn.classList.add('recording');
    els.capRecordBtn.disabled = true;
    els.capStatus.textContent = `Prepárate… ${n}`;
    this.countdown = setInterval(() => {
      n--;
      if (n > 0) { els.capStatus.textContent = `Prepárate… ${n}`; return; }
      clearInterval(this.countdown);
      this.countdown = 0;
      this.current = { label, frames: [], handsSeen: 0 };
      els.capStatus.textContent = `Grabando «${label}»…`;
    }, 700);
  },

  push(features) {
    if (!this.current) return;
    this.current.frames.push(features);
    if (features[0] || features[FEATURES_PER_HAND]) this.current.handsSeen++;
    if (this.current.frames.length >= this.length) this.finish();
  },

  finish() {
    const c = this.current;
    this.current = null;
    els.capRecordBtn.classList.remove('recording');
    els.capRecordBtn.disabled = !state.running;
    if (c.handsSeen < this.length * 0.6) {
      els.capStatus.textContent = `Muestra descartada: las manos no se vieron en suficientes cuadros. Muestras en memoria: ${this.samples.length}`;
      return;
    }
    this.samples.push({ label: c.label, camera: state.mirror ? 'frontal' : 'trasera', createdAt: new Date().toISOString(), frames: c.frames });
    const perLabel = this.samples.filter((s) => s.label === c.label).length;
    els.capStatus.textContent = `Muestra guardada («${c.label}»: ${perLabel}). Muestras en memoria: ${this.samples.length}`;
    els.capDownloadBtn.disabled = false;
  },

  cancel() {
    if (this.countdown) clearInterval(this.countdown);
    this.countdown = 0;
    this.current = null;
    els.capRecordBtn.classList.remove('recording');
  },

  download() {
    if (!this.samples.length) return;
    const data = {
      app: 'seña.', appVersion: APP_VERSION, featureSpec: 'sena-v1',
      featuresPerFrame: FEATURES_PER_FRAME, sequenceLength: this.length,
      layout: 'Por mano [Derecha, Izquierda]: presente, muñeca_x, muñeca_y, 21×(x,y,z) relativos a la muñeca y escalados',
      samples: this.samples,
    };
    const blob = new Blob([JSON.stringify(data)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `sena-dataset-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  },
};

/* =========================================================
   Teclado dactilológico LSP
   ---------------------------------------------------------
   Reconocimiento por muestras de referencia (k-NN con rechazo):
   - Cada tecla se entrena con ~10 muestras de la configuración de la mano.
   - Descriptor (83 valores): forma de la mano media (21×3, relativa a la
     muñeca, escalada y reflejada si es la mano izquierda) + trayectoria de
     las puntas del índice y meñique en los últimos 0,5 s (letras con movimiento).
   - Si la mano no se parece lo suficiente a ninguna tecla, no se escribe nada.
   ========================================================= */
const SPELL_SPEC = 'sena-dactil-v1';
const SHAPE_DIMS = 63;
const TRAJ_POINTS = 5;
const DESC_DIMS = SHAPE_DIMS + TRAJ_POINTS * 4; // 83
const MOTION_WEIGHT = 0.6;
const Z_WEIGHT = 0.5;
const SPELL_WINDOW_MS = 500;
const CAPTURE_MS = 2000;
const CAPTURE_EVERY_MS = 200;
const MIN_SAMPLES = 4;
const DEFAULT_THRESHOLD = 1.6;
const STORAGE_KEY = 'sena.dactil.v1';
const SETTINGS_KEY = 'sena.settings.v1';
const DEFAULT_LETTERS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'Ñ', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z'];
const SPECIAL_KEYS = {
  _BORRAR: { char: '⌫', name: 'Borrar', cls: 'k-back' },
  _ESPACIO: { char: 'Espacio', name: 'Espacio', cls: 'k-space' },
};
const HAND_EDGES = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];
const RING_LEN = 276.46;
const DEBUG = new URLSearchParams(location.search).has('debug');

const keyName = (id) => SPECIAL_KEYS[id]?.name || id;
const clamp01 = (v) => Math.max(0, Math.min(1, v));
function euclid(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) { const d = a[i] - b[i]; sum += d * d; }
  return Math.sqrt(sum);
}

const settings = { hand: 'auto', tolerance: 1, holdMs: 800 };
function loadSettings() {
  try { Object.assign(settings, JSON.parse(localStorage.getItem(SETTINGS_KEY) || '{}')); } catch { /* sin almacenamiento */ }
}
function saveSettings() {
  try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings)); } catch { /* sin almacenamiento */ }
}

let toastTimer = 0;
function toast(msg) {
  els.toast.textContent = msg;
  els.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { els.toast.hidden = true; }, 2600);
}

function pickSpellingHand(a) {
  if (settings.hand !== 'auto') return a.hands[settings.hand] ? settings.hand : null;
  const r = a.hands.Right, l = a.hands.Left;
  if (r && l) return r.landmarks[0].y <= l.landmarks[0].y ? 'Right' : 'Left'; // la más alta
  return r ? 'Right' : l ? 'Left' : null;
}

const speller = {
  letters: DEFAULT_LETTERS.slice(),
  templates: {},           // id -> Float32Array[]
  threshold: DEFAULT_THRESHOLD,
  frames: [],
  side: null,
  source: 'none',          // 'local' | 'published' | 'none'

  keys() { return [...this.letters, '_BORRAR', '_ESPACIO']; },
  count(id) { return this.templates[id]?.length || 0; },
  trainedLetters() { return this.letters.filter((l) => this.count(l) > 0).length; },
  trainedKeys() { return this.keys().filter((k) => this.count(k) > 0).length; },
  pending() { return this.keys().filter((k) => this.count(k) === 0); },

  pushFrame(hand, side, now) {
    if (!hand) { this.frames.length = 0; this.side = null; return; }
    if (side !== this.side) { this.frames.length = 0; this.side = side; }
    const aspect = els.video.videoWidth / (els.video.videoHeight || 1) || 1;
    const mir = side === 'Left' ? -1 : 1;
    const lm = hand.landmarks;
    const P = (q) => ({ x: q.x * aspect, y: q.y, z: q.z * aspect });
    const w = P(lm[0]);
    const s = dist(w, P(lm[9])) || 1e-6;
    const shape = new Float32Array(SHAPE_DIMS);
    for (let i = 0; i < 21; i++) {
      const q = P(lm[i]);
      shape[i * 3] = (mir * (q.x - w.x)) / s;
      shape[i * 3 + 1] = (q.y - w.y) / s;
      shape[i * 3 + 2] = (Z_WEIGHT * (q.z - w.z)) / s;
    }
    const it = P(lm[8]), pt = P(lm[20]);
    this.frames.push({ t: now, shape, ix: mir * it.x, iy: it.y, px: mir * pt.x, py: pt.y, s });
    while (this.frames.length && now - this.frames[0].t > SPELL_WINDOW_MS) this.frames.shift();
  },

  descriptor() {
    const f = this.frames;
    if (f.length < 4) return null;
    const d = new Float32Array(DESC_DIMS);
    const n = Math.min(3, f.length);
    for (let k = f.length - n; k < f.length; k++) {
      for (let i = 0; i < SHAPE_DIMS; i++) d[i] += f[k].shape[i] / n;
    }
    const f0 = f[0];
    for (let j = 0; j < TRAJ_POINTS; j++) {
      const fr = f[Math.round((j * (f.length - 1)) / (TRAJ_POINTS - 1))];
      const o = SHAPE_DIMS + j * 4;
      d[o] = (MOTION_WEIGHT * (fr.ix - f0.ix)) / f0.s;
      d[o + 1] = (MOTION_WEIGHT * (fr.iy - f0.iy)) / f0.s;
      d[o + 2] = (MOTION_WEIGHT * (fr.px - f0.px)) / f0.s;
      d[o + 3] = (MOTION_WEIGHT * (fr.py - f0.py)) / f0.s;
    }
    return d;
  },

  classify(d) {
    const scores = [];
    for (const id of this.keys()) {
      const list = this.templates[id];
      if (!list?.length) continue;
      const ds = list.map((t) => euclid(d, t)).sort((a, b) => a - b);
      const k = Math.min(3, ds.length);
      let m = 0;
      for (let i = 0; i < k; i++) m += ds[i];
      scores.push({ id, d: m / k });
    }
    if (!scores.length) return null;
    scores.sort((a, b) => a.d - b.d);
    const thr = this.threshold * settings.tolerance;
    const best = scores[0], second = scores[1];
    const margin = second ? clamp01((second.d - best.d) / (second.d || 1)) : 0.5;
    const accepted = best.d <= thr && (!second || margin >= 0.04);
    const confidence = accepted ? 0.55 * clamp01(1 - best.d / thr) + 0.45 * Math.min(1, margin * 2) : 0;
    if (DEBUG) window.__senaLast = { best, second, thr };
    return { id: accepted ? best.id : null, nearest: best.id, distance: best.d, confidence };
  },

  // Umbral automático: ~55 % de la distancia típica entre teclas distintas.
  recalibrate() {
    const ids = this.keys().filter((k) => this.count(k) > 0);
    if (ids.length < 2) { this.threshold = DEFAULT_THRESHOLD; return; }
    const inter = [];
    for (const a of ids) {
      for (const t of this.templates[a].slice(0, 4)) {
        let min = Infinity;
        for (const b of ids) {
          if (b === a) continue;
          for (const u of this.templates[b]) min = Math.min(min, euclid(t, u));
        }
        inter.push(min);
      }
    }
    inter.sort((x, y) => x - y);
    const median = inter[Math.floor(inter.length / 2)];
    this.threshold = Math.max(0.8, Math.min(4, median * 0.55));
  },

  add(id, samples) {
    this.templates[id] = [...(this.templates[id] || []), ...samples].slice(-24);
    this.recalibrate();
    this.source = 'local';
    this.save();
  },
  remove(id) {
    delete this.templates[id];
    this.recalibrate();
    this.save();
  },
  clearAll() {
    this.templates = {};
    this.recalibrate();
    this.source = 'none';
    try { localStorage.removeItem(STORAGE_KEY); } catch { /* sin almacenamiento */ }
  },

  serialize() {
    const templates = {};
    for (const [k, list] of Object.entries(this.templates)) {
      templates[k] = list.map((a) => Array.from(a, (x) => Math.round(x * 1000) / 1000));
    }
    return {
      app: 'seña.', appVersion: APP_VERSION, featureSpec: SPELL_SPEC, dims: DESC_DIMS,
      exportedAt: new Date().toISOString(), letters: this.letters, templates,
    };
  },
  save() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(this.serialize()));
    } catch {
      toast('No se pudo guardar en este navegador. Exporta el entrenamiento para no perderlo.');
    }
  },
  load(data) {
    if (!data || data.featureSpec !== SPELL_SPEC || data.dims !== DESC_DIMS || typeof data.templates !== 'object') {
      throw new Error('formato');
    }
    const keys = new Set(this.keys());
    const templates = {};
    let n = 0;
    for (const [k, list] of Object.entries(data.templates)) {
      if (!keys.has(k) || !Array.isArray(list)) continue;
      const valid = list.filter((a) => Array.isArray(a) && a.length === DESC_DIMS).map((a) => Float32Array.from(a));
      if (valid.length) { templates[k] = valid; n++; }
    }
    this.templates = templates;
    this.recalibrate();
    return n;
  },
};

/* ---------- Entrenamiento guiado ---------- */
const trainer = {
  active: false,
  queue: [],
  current: null,
  phase: null,
  phaseUntil: 0,
  nextAt: 0,
  samples: [],
  retries: 0,
  saved: 0,

  start(ids) {
    if (!state.running) { toast('Activa la cámara primero.'); return; }
    if (!ids.length) return;
    this.queue = ids.slice();
    this.active = true;
    this.saved = 0;
    writer.reset();
    const r = els.stage.getBoundingClientRect();
    if (r.top < 60 || r.bottom > window.innerHeight) {
      els.stage.scrollIntoView({ behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'center' });
    }
    this.next();
  },

  next() {
    const id = this.queue.shift();
    if (!id) { this.stop(true); return; }
    this.current = id;
    this.samples = [];
    this.phase = 'countdown';
    this.phaseUntil = performance.now() + 2100;
    selectKey(id);
    showCue(id, 'Prepárate… 3', false);
    updateTrainUI();
    updateSpellStatus();
  },

  onFrame(desc, now) {
    if (!this.active) return;
    if (this.phase === 'countdown') {
      const left = Math.max(1, Math.ceil((this.phaseUntil - now) / 700));
      showCue(this.current, `Prepárate… ${left}`, false);
      if (now >= this.phaseUntil) {
        this.phase = 'capture';
        this.phaseUntil = now + CAPTURE_MS;
        this.nextAt = now;
        setKeyState(this.current, 'recording', true);
      }
      return;
    }
    if (this.phase === 'capture') {
      if (desc && now >= this.nextAt) {
        this.samples.push(desc);
        this.nextAt = now + CAPTURE_EVERY_MS;
      }
      const remaining = Math.max(0, (this.phaseUntil - now) / 1000);
      showCue(this.current, `Grabando · mantén la seña ${remaining.toFixed(1)} s`, true);
      if (now >= this.phaseUntil) this.finishKey(now);
      return;
    }
    if (this.phase === 'pause' && now >= this.phaseUntil) this.next();
  },

  finishKey(now) {
    const id = this.current;
    setKeyState(id, 'recording', false);
    if (this.samples.length < MIN_SAMPLES) {
      if (this.retries < 1) {
        this.retries++;
        this.queue.unshift(id);
        showCue(id, 'No se vio bien la mano. Repetimos…', false);
      } else {
        this.retries = 0;
        showCue(id, 'Se omitió esta tecla', false);
      }
    } else {
      this.retries = 0;
      speller.add(id, this.samples);
      this.saved++;
      refreshKeys();
      flashKey(id);
      showCue(id, `✓ ${this.samples.length} muestras guardadas`, false);
    }
    this.phase = 'pause';
    this.phaseUntil = now + 900;
  },

  stop(done) {
    const wasActive = this.active;
    if (this.current) setKeyState(this.current, 'recording', false);
    this.active = false;
    this.queue = [];
    this.phase = null;
    this.current = null;
    this.retries = 0;
    els.stageCue.hidden = true;
    if (wasActive && done) toast(`Entrenamiento terminado: ${this.saved} tecla(s) guardada(s).`);
    updateTrainUI();
    updateSpellStatus();
  },
};

function showCue(id, text, capturing) {
  els.stageCue.hidden = false;
  els.stageCue.classList.toggle('capturing', capturing);
  els.stageCueLetter.textContent = SPECIAL_KEYS[id] ? SPECIAL_KEYS[id].name : id;
  els.stageCueText.textContent = text;
}

/* ---------- Escritura ---------- */
const writer = {
  cand: null,
  since: 0,
  locked: null,
  diffSince: 0,
  last: { id: undefined, conf: -1, prog: -1 },

  update(r, now) {
    const id = r?.id || null;
    if (id !== this.cand) { this.cand = id; this.since = now; }
    if (this.locked) {
      if (id === this.locked) {
        this.diffSince = 0;
      } else {
        if (!this.diffSince) this.diffSince = now;
        if (now - this.diffSince > 250) { this.locked = null; this.diffSince = 0; this.since = now; }
      }
    }
    let progress = 0;
    if (id && !this.locked) progress = Math.min(1, (now - this.since) / settings.holdMs);
    else if (id && this.locked === id) progress = 1;
    if (id && !this.locked && progress >= 1) {
      this.commit(id);
      this.locked = id;
    }
    renderCandidate(id, r?.confidence || 0, progress);
  },

  commit(id) {
    const out = els.output;
    if (id === '_ESPACIO') out.value += ' ';
    else if (id === '_BORRAR') out.value = Array.from(out.value).slice(0, -1).join('');
    else out.value += id;
    out.scrollTop = out.scrollHeight;
    flashKey(id);
    els.candLetter.classList.remove('typed');
    void els.candLetter.offsetWidth;
    els.candLetter.classList.add('typed');
  },

  appendWord(word, conf) {
    const out = els.output;
    out.value += (out.value && !out.value.endsWith(' ') ? ' ' : '') + word + ' ';
    out.scrollTop = out.scrollHeight;
    els.candLetter.textContent = word;
    els.candLetter.className = 'cand-letter is-word typed';
    els.candConf.textContent = `${Math.round(conf * 100)}%`;
    els.candConfBar.style.width = `${Math.round(conf * 100)}%`;
  },

  reset() {
    this.cand = null;
    this.locked = null;
    this.diffSince = 0;
    renderCandidate(null, 0, 0);
  },
};

let candidateKey = null;
function renderCandidate(id, conf, progress) {
  const last = writer.last;
  const c = Math.round(conf * 100), p = Math.round(progress * 100);
  if (last.id === id && last.conf === c && last.prog === p) return;
  writer.last = { id, conf: c, prog: p };

  if (id) {
    const label = SPECIAL_KEYS[id] ? SPECIAL_KEYS[id].char : id;
    els.candLetter.textContent = label;
    els.candLetter.classList.remove('is-empty', 'is-word');
    els.candLetter.classList.toggle('is-word', label.length > 2);
    els.candConf.textContent = `${c}%`;
    els.holdText.textContent = progress >= 1 ? 'Escrita ✓' : `${p}%`;
    els.stageLetter.hidden = false;
    els.stageLetterText.textContent = SPECIAL_KEYS[id] ? (id === '_ESPACIO' ? '␣' : '⌫') : id;
    els.stageRing.style.strokeDashoffset = String(RING_LEN * (1 - progress));
    els.stageLetter.classList.toggle('done', progress >= 1);
  } else {
    if (!els.candLetter.classList.contains('is-word')) {
      els.candLetter.textContent = '—';
      els.candLetter.classList.add('is-empty');
    }
    els.candConf.textContent = '—';
    els.holdText.textContent = '—';
    els.stageLetter.hidden = true;
  }
  els.candConfBar.style.width = `${c}%`;
  els.holdBar.style.width = `${p}%`;

  if (candidateKey && candidateKey !== id) {
    const prev = keyEls[candidateKey];
    if (prev) { prev.classList.remove('candidate'); prev.style.setProperty('--p', 0); }
  }
  candidateKey = id;
  if (id && keyEls[id]) {
    keyEls[id].classList.add('candidate');
    keyEls[id].style.setProperty('--p', progress);
  }
}

/* ---------- Teclado ---------- */
let keyEls = {};
let selectedKey = null;

function buildKeyboard() {
  els.keyboard.innerHTML = '';
  keyEls = {};
  for (const id of speller.keys()) {
    const sp = SPECIAL_KEYS[id];
    const b = document.createElement('button');
    b.type = 'button';
    b.className = `key${sp ? ` wide ${sp.cls}` : ''}`;
    b.dataset.id = id;
    b.setAttribute('aria-label', sp ? sp.name : `Letra ${id}`);
    b.innerHTML = `<span class="key-count"></span><canvas width="68" height="68" aria-hidden="true"></canvas><span class="key-char">${sp ? sp.char : id}</span>`;
    b.addEventListener('click', () => onKeyClick(id));
    els.keyboard.appendChild(b);
    keyEls[id] = b;
  }
  refreshKeys();
}

function refreshKeys() {
  for (const id of speller.keys()) {
    const el = keyEls[id];
    if (!el) continue;
    const n = speller.count(id);
    el.classList.toggle('untrained', n === 0);
    el.querySelector('.key-count').textContent = n ? String(n) : '';
    el.title = n ? `${keyName(id)}: ${n} muestras` : `${keyName(id)}: sin entrenar`;
    drawPreview(el.querySelector('canvas'), speller.templates[id]?.[0]);
  }
  const letters = speller.trainedLetters();
  els.kbSummary.textContent = `${speller.trainedKeys()} de ${speller.keys().length} teclas entrenadas · ${letters} de ${speller.letters.length} letras`;
  els.exportBtn.disabled = speller.trainedKeys() === 0;
  els.resetBtn.disabled = speller.trainedKeys() === 0;
  updateSpellStatus();
  updateTrainUI();
}

// Miniatura de la forma de mano grabada (vista espejo, como en la cámara frontal)
function drawPreview(canvas, tmpl) {
  const c = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  c.clearRect(0, 0, W, H);
  if (!tmpl) {
    c.strokeStyle = 'rgba(147,166,189,0.5)';
    c.setLineDash([4, 4]);
    c.lineWidth = 2;
    c.beginPath();
    c.arc(W / 2, H / 2, W * 0.32, 0, Math.PI * 2);
    c.stroke();
    c.setLineDash([]);
    return;
  }
  const pts = [];
  for (let i = 0; i < 21; i++) pts.push({ x: -tmpl[i * 3], y: tmpl[i * 3 + 1] });
  const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);
  const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  const sc = (W * 0.8) / Math.max(maxX - minX, maxY - minY, 1e-6);
  const ox = W / 2 - ((minX + maxX) / 2) * sc, oy = H / 2 - ((minY + maxY) / 2) * sc;
  c.strokeStyle = '#2de2d0';
  c.lineWidth = 2.5;
  c.lineCap = 'round';
  c.beginPath();
  for (const [a, b] of HAND_EDGES) {
    c.moveTo(pts[a].x * sc + ox, pts[a].y * sc + oy);
    c.lineTo(pts[b].x * sc + ox, pts[b].y * sc + oy);
  }
  c.stroke();
  c.fillStyle = '#ffffff';
  for (const i of [4, 8, 12, 16, 20]) {
    c.beginPath();
    c.arc(pts[i].x * sc + ox, pts[i].y * sc + oy, 3, 0, Math.PI * 2);
    c.fill();
  }
}

function setKeyState(id, cls, on) { keyEls[id]?.classList.toggle(cls, on); }
function flashKey(id) {
  const el = keyEls[id];
  if (!el) return;
  el.classList.remove('typed');
  void el.offsetWidth;
  el.classList.add('typed');
}

function selectKey(id) {
  if (selectedKey) setKeyState(selectedKey, 'selected', false);
  selectedKey = id;
  if (id) setKeyState(id, 'selected', true);
  updateTrainUI();
}

function onKeyClick(id) {
  if (state.mode === 'train') {
    if (trainer.active) return;
    selectKey(id);
  } else {
    writer.commit(id);
  }
}

function setMode(mode) {
  if (mode === state.mode) return;
  state.mode = mode;
  const train = mode === 'train';
  els.modeWrite.classList.toggle('is-active', !train);
  els.modeTrain.classList.toggle('is-active', train);
  els.modeWrite.setAttribute('aria-selected', String(!train));
  els.modeTrain.setAttribute('aria-selected', String(train));
  els.trainPanel.hidden = !train;
  els.keyboard.classList.toggle('training', train);
  if (!train) {
    trainer.stop(false);
    selectKey(null);
  }
  writer.reset();
  updateTrainUI();
  updateSpellStatus();
}

function updateTrainUI() {
  const pending = speller.pending().length;
  const sel = selectedKey;
  const n = sel ? speller.count(sel) : 0;
  els.trainKey.textContent = sel ? (SPECIAL_KEYS[sel]?.char === 'Espacio' ? '␣' : SPECIAL_KEYS[sel]?.char || sel) : '—';
  if (trainer.active) {
    els.trainTitle.textContent = `Entrenando «${keyName(trainer.current)}»`;
    els.trainStatus.textContent = `Haz la seña frente a la cámara y mantenla. Faltan ${trainer.queue.length} tecla(s) en la cola.`;
    els.trainAllBtn.textContent = 'Detener';
    els.trainAllBtn.disabled = false;
    els.trainRecordBtn.disabled = true;
    els.trainClearBtn.disabled = true;
    return;
  }
  els.trainAllBtn.textContent = pending ? `Entrenar pendientes (${pending})` : 'Todo entrenado';
  els.trainAllBtn.disabled = !state.running || pending === 0;
  els.trainRecordBtn.textContent = n ? 'Añadir muestras' : 'Grabar muestras';
  els.trainRecordBtn.disabled = !state.running || !sel;
  els.trainClearBtn.disabled = !sel || n === 0;
  if (!sel) {
    els.trainTitle.textContent = 'Elige una tecla';
    els.trainStatus.textContent = state.running
      ? 'Toca una letra para grabarla, o usa «Entrenar pendientes» para recorrerlas en orden.'
      : 'Activa la cámara para grabar muestras.';
  } else {
    els.trainTitle.textContent = `${keyName(sel)} · ${n ? `${n} muestras` : 'sin entrenar'}`;
    els.trainStatus.textContent = 'Graba la seña durante 2 s. En letras con movimiento, repítelo varias veces mientras graba. Graba en 2 o 3 tandas para más precisión.';
  }
}

function updateSpellStatus() {
  const total = speller.letters.length;
  const letters = speller.trainedLetters();
  const keys = speller.trainedKeys();
  let st, title, text;
  if (trainer.active) {
    st = 'training';
    title = `Entrenando «${keyName(trainer.current)}»…`;
    text = 'Durante el entrenamiento no se escribe texto.';
  } else if (keys === 0) {
    st = 'pending';
    title = 'Entrena el alfabeto para empezar';
    text = 'seña. reconoce las letras comparándolas con muestras de referencia del alfabeto LSP. Pulsa «Entrenar» en el teclado y graba cada letra.';
  } else {
    st = 'ready';
    title = `Teclado activo · ${letters} de ${total} letras`;
    const src = speller.source === 'published' ? ' Usando el conjunto publicado con la web.' : '';
    text = `Solo se reconocen las teclas entrenadas. Mantén la letra ${(settings.holdMs / 1000).toFixed(1).replace('.', ',')} s para escribirla.${src}`;
    if (state.mode === 'train') text = 'Modo entrenamiento: vuelve a «Escribir» para deletrear.';
  }
  els.spellStatus.dataset.state = st;
  els.spellStatusTitle.textContent = title;
  els.spellStatusText.textContent = text;
  setPill(els.spellPill, els.spellPillText, keys ? 'ok' : 'off', keys ? `${keys}/${speller.keys().length} teclas` : 'Sin entrenar');
}

/* ---------- Archivos de entrenamiento ---------- */
function exportTemplates() {
  const blob = new Blob([JSON.stringify(speller.serialize())], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'alfabeto_lsp.json';
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function importTemplates(file) {
  try {
    const data = JSON.parse(await file.text());
    const n = speller.load(data);
    speller.source = 'local';
    speller.save();
    refreshKeys();
    toast(`Entrenamiento importado: ${n} tecla(s).`);
  } catch {
    toast('El archivo no es un entrenamiento válido de seña. (alfabeto_lsp.json).');
  }
}

async function loadInitialTemplates(manifest) {
  const cfg = manifest.alphabet || {};
  if (Array.isArray(cfg.letters) && cfg.letters.length) speller.letters = cfg.letters.map(String);
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      speller.load(JSON.parse(raw));
      speller.source = 'local';
      return;
    }
  } catch (err) {
    console.warn('[seña] Entrenamiento local inválido; se ignora.', err);
  }
  if (cfg.usePublished && cfg.templatesPath) {
    try {
      const res = await fetch(`${cfg.templatesPath}?v=${APP_VERSION}`, { cache: 'no-cache' });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      speller.load(await res.json());
      speller.source = 'published';
    } catch (err) {
      console.warn('[seña] No se pudo cargar el alfabeto publicado.', err);
    }
  }
}

/* =========================================================
   Eventos e inicio
   ========================================================= */
els.cameraBtn.addEventListener('click', () => (state.running ? stopCamera() : startCamera()));
els.switchBtn.addEventListener('click', switchCamera);
els.drawToggle.addEventListener('change', () => { if (!els.drawToggle.checked) ctx.clearRect(0, 0, els.canvas.width, els.canvas.height); });
els.helpBtn.addEventListener('click', () => {
  if (typeof els.helpDialog.showModal === 'function') els.helpDialog.showModal();
  else els.helpDialog.setAttribute('open', '');
});
els.helpDialog.addEventListener('click', (e) => { if (e.target === els.helpDialog) els.helpDialog.close(); });
els.capRecordBtn.addEventListener('click', () => recorder.start());
els.capDownloadBtn.addEventListener('click', () => recorder.download());
els.capLabel.addEventListener('keydown', (e) => { if (e.key === 'Enter' && !els.capRecordBtn.disabled) recorder.start(); });

// Pausa al ocultar la pestaña (ahorra batería y evita saltos de marca de tiempo)
document.addEventListener('visibilitychange', () => {
  if (!state.running) return;
  if (document.hidden) {
    cancelLoop();
  } else {
    state.lastVideoTime = -1;
    els.video.play().catch(() => {});
    scheduleLoop();
  }
});
window.addEventListener('pagehide', () => stopTracks());

// Si la cámara se desconecta físicamente
navigator.mediaDevices?.addEventListener?.('devicechange', () => { if (state.running) updateSwitchAvailability(); });

// Teclado y escritura
els.modeWrite.addEventListener('click', () => setMode('write'));
els.modeTrain.addEventListener('click', () => setMode('train'));
els.trainRecordBtn.addEventListener('click', () => { if (selectedKey) trainer.start([selectedKey]); });
els.trainAllBtn.addEventListener('click', () => (trainer.active ? trainer.stop(false) : trainer.start(speller.pending())));
els.trainClearBtn.addEventListener('click', () => {
  if (!selectedKey) return;
  speller.remove(selectedKey);
  refreshKeys();
  toast(`Se borraron las muestras de «${keyName(selectedKey)}».`);
});
els.spaceBtn.addEventListener('click', () => writer.commit('_ESPACIO'));
els.backBtn.addEventListener('click', () => writer.commit('_BORRAR'));
els.clearTextBtn.addEventListener('click', () => { els.output.value = ''; writer.reset(); });
els.copyBtn.addEventListener('click', async () => {
  const text = els.output.value.trim();
  if (!text) { toast('No hay texto para copiar.'); return; }
  try { await navigator.clipboard.writeText(text); toast('Texto copiado.'); }
  catch { els.output.select(); toast('Selecciona el texto y cópialo manualmente.'); }
});
els.speakBtn.addEventListener('click', () => {
  const text = els.output.value.trim();
  if (!text) { toast('No hay texto para leer.'); return; }
  if (!('speechSynthesis' in window)) { toast('Tu navegador no permite leer en voz alta.'); return; }
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text.toLowerCase());
  const voices = speechSynthesis.getVoices();
  const v = voices.find((x) => x.lang === 'es-PE') || voices.find((x) => x.lang?.startsWith('es'));
  if (v) u.voice = v;
  u.lang = v?.lang || 'es-PE';
  speechSynthesis.speak(u);
});
els.handSelect.addEventListener('change', () => { settings.hand = els.handSelect.value; saveSettings(); });
els.sensRange.addEventListener('input', () => {
  settings.tolerance = Number(els.sensRange.value);
  els.sensOut.textContent = settings.tolerance.toFixed(1);
  saveSettings();
});
els.holdRange.addEventListener('input', () => {
  settings.holdMs = Number(els.holdRange.value);
  els.holdOut.textContent = `${(settings.holdMs / 1000).toFixed(1).replace('.', ',')} s`;
  saveSettings();
  updateSpellStatus();
});
els.exportBtn.addEventListener('click', exportTemplates);
els.importBtn.addEventListener('click', () => els.importFile.click());
els.importFile.addEventListener('change', () => {
  const f = els.importFile.files?.[0];
  if (f) importTemplates(f);
  els.importFile.value = '';
});
let resetArmed = 0;
els.resetBtn.addEventListener('click', () => {
  if (!resetArmed) {
    els.resetBtn.classList.add('confirm');
    els.resetBtn.textContent = '¿Seguro? Pulsa otra vez';
    resetArmed = setTimeout(() => {
      resetArmed = 0;
      els.resetBtn.classList.remove('confirm');
      els.resetBtn.textContent = 'Borrar todo';
    }, 3000);
    return;
  }
  clearTimeout(resetArmed);
  resetArmed = 0;
  els.resetBtn.classList.remove('confirm');
  els.resetBtn.textContent = 'Borrar todo';
  trainer.stop(false);
  speller.clearAll();
  refreshKeys();
  toast('Se borró todo el entrenamiento.');
});

(async function boot() {
  els.appVersion.textContent = APP_VERSION;
  renderHands(null);
  loadSettings();
  els.handSelect.value = settings.hand;
  els.sensRange.value = String(settings.tolerance);
  els.sensOut.textContent = Number(settings.tolerance).toFixed(1);
  els.holdRange.value = String(settings.holdMs);
  els.holdOut.textContent = `${(settings.holdMs / 1000).toFixed(1).replace('.', ',')} s`;
  state.manifest = await loadManifest();
  await loadInitialTemplates(state.manifest);
  buildKeyboard();
  recorder.configure(state.manifest);
  recognizer.init(state.manifest);
  // Precarga del detector para que la cámara arranque más rápido (no bloquea la interfaz).
  initDetector().catch(() => { /* el error se mostrará al activar la cámara */ });
})();
