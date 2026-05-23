const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("guiAgentDesktop", {
  platform: process.platform,
  presentOverlay: () => ipcRenderer.send("overlay:present"),
  setRunning: (running) => ipcRenderer.send("overlay:set-running", Boolean(running)),
});
