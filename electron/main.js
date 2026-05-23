const { app, BrowserWindow, dialog, ipcMain } = require("electron");
const { spawn } = require("node:child_process");
const path = require("node:path");
const http = require("node:http");

const PROJECT_ROOT = path.resolve(__dirname, "..");
const SERVER_URL = "http://127.0.0.1:8765";
const HEALTH_URL = `${SERVER_URL}/api/health`;
const OVERLAY_CONTROL_PORT = 8766;
const REQUIRED_HEALTH_API_VERSION = "live-state-v2";
const PYTHON_BIN = path.join(PROJECT_ROOT, ".venv", "bin", "python");
const MAIN_PY = path.join(PROJECT_ROOT, "main.py");

let backendProcess = null;
let mainWindow = null;
let overlayControlServer = null;

function createWindow() {
  const { workAreaSize } = require("electron").screen.getPrimaryDisplay();
  const width = 390;
  const height = 620;
  const win = new BrowserWindow({
    width,
    height,
    minWidth: 360,
    minHeight: 520,
    maxWidth: 460,
    title: "GUI Agent",
    backgroundColor: "#f3efe6",
    autoHideMenuBar: true,
    alwaysOnTop: true,
    resizable: true,
    fullscreenable: false,
    maximizable: false,
    trafficLightPosition: { x: 16, y: 16 },
    titleBarStyle: "hiddenInset",
    vibrancy: "sidebar",
    visualEffectState: "active",
    roundedCorners: true,
    hasShadow: true,
    skipTaskbar: true,
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      preload: path.join(__dirname, "preload.js")
    }
  });
  mainWindow = win;
  win.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });
  win.setPosition(Math.max(0, workAreaSize.width - width - 28), 28);
  win.loadURL(SERVER_URL);
  win.on("closed", () => {
    mainWindow = null;
  });
}

function hideOverlayWindow() {
  if (!mainWindow || mainWindow.isDestroyed()) {
    return false;
  }
  mainWindow.hide();
  return true;
}

function showOverlayWindow() {
  if (!mainWindow || mainWindow.isDestroyed()) {
    return false;
  }
  mainWindow.showInactive();
  mainWindow.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });
  if (typeof mainWindow.moveTop === "function") {
    mainWindow.moveTop();
  }
  return true;
}

function presentOverlayWindow() {
  if (!mainWindow || mainWindow.isDestroyed()) {
    return false;
  }
  if (!mainWindow.isVisible()) {
    mainWindow.showInactive();
  }
  mainWindow.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });
  mainWindow.setAlwaysOnTop(true, "screen-saver");
  return true;
}

function setOverlayRunningMode(running) {
  if (!mainWindow || mainWindow.isDestroyed()) {
    return false;
  }
  const interactive = !running;
  if (typeof mainWindow.setFocusable === "function") {
    mainWindow.setFocusable(interactive);
  }
  if (typeof mainWindow.setIgnoreMouseEvents === "function") {
    mainWindow.setIgnoreMouseEvents(running, { forward: true });
  }
  if (!running) {
    mainWindow.setAlwaysOnTop(true, "screen-saver");
    mainWindow.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });
  }
  return true;
}

function startOverlayControlServer() {
  overlayControlServer = http.createServer((req, res) => {
    const ok = req.method === "POST" && req.url === "/overlay/hide"
      ? hideOverlayWindow()
      : req.method === "POST" && req.url === "/overlay/show"
        ? showOverlayWindow()
        : false;

    if (!ok && !(req.method === "POST" && (req.url === "/overlay/hide" || req.url === "/overlay/show"))) {
      res.statusCode = 404;
    } else {
      res.statusCode = 200;
    }
    res.setHeader("Content-Type", "application/json; charset=utf-8");
    res.end(JSON.stringify({ ok }));
  });
  overlayControlServer.listen(OVERLAY_CONTROL_PORT, "127.0.0.1");
}

function requestHealth() {
  return new Promise((resolve) => {
    const req = http.get(HEALTH_URL, (res) => {
      let body = "";
      res.setEncoding("utf8");
      res.on("data", (chunk) => {
        body += chunk;
      });
      res.on("end", () => {
        if (res.statusCode !== 200) {
          resolve({ reachable: false, compatible: false });
          return;
        }
        try {
          const payload = JSON.parse(body);
          resolve({
            reachable: true,
            compatible: payload.api_version === REQUIRED_HEALTH_API_VERSION,
          });
        } catch {
          resolve({ reachable: true, compatible: false });
        }
      });
    });
    req.on("error", () => resolve({ reachable: false, compatible: false }));
    req.setTimeout(400, () => {
      req.destroy();
      resolve({ reachable: false, compatible: false });
    });
  });
}

async function waitForServer(maxAttempts = 80) {
  for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
    const health = await requestHealth();
    if (health.reachable && health.compatible) {
      return true;
    }
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
  return false;
}

async function startBackend() {
  const existingHealth = await requestHealth();
  if (existingHealth.reachable && existingHealth.compatible) {
    return;
  }
  if (existingHealth.reachable && !existingHealth.compatible) {
    throw new Error(
      "An older GUI Agent backend is already running on port 8765. Quit the existing `python main.py` or old desktop app, then relaunch Electron."
    );
  }

  backendProcess = spawn(PYTHON_BIN, [MAIN_PY], {
    cwd: PROJECT_ROOT,
    stdio: "inherit",
    env: process.env
  });

  backendProcess.on("exit", (code) => {
    if (!app.isQuitting) {
      dialog.showErrorBox(
        "GUI Agent backend stopped",
        `The Python backend exited unexpectedly with code ${code ?? "unknown"}.`
      );
      app.quit();
    }
  });

  const ready = await waitForServer();
  if (!ready) {
    throw new Error("Timed out waiting for the local backend to start.");
  }
}

function stopBackend() {
  if (!backendProcess || backendProcess.killed) {
    return;
  }
  backendProcess.kill("SIGTERM");
}

function stopOverlayControlServer() {
  if (!overlayControlServer) {
    return;
  }
  overlayControlServer.close();
  overlayControlServer = null;
}

app.on("before-quit", () => {
  app.isQuitting = true;
  stopBackend();
  stopOverlayControlServer();
});

app.whenReady().then(async () => {
  try {
    startOverlayControlServer();
    ipcMain.on("overlay:present", () => {
      presentOverlayWindow();
    });
    ipcMain.on("overlay:set-running", (_event, running) => {
      setOverlayRunningMode(Boolean(running));
    });
    await startBackend();
    createWindow();
  } catch (error) {
    dialog.showErrorBox("Failed to launch GUI Agent", String(error));
    app.quit();
  }
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") {
    app.quit();
  }
});

app.on("activate", async () => {
  if (BrowserWindow.getAllWindows().length === 0) {
    createWindow();
  }
});
