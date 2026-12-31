const {contextBridge, ipcRenderer} = require('electron');

contextBridge.exposeInMainWorld('tiroDemo', {
  encode: query => ipcRenderer.invoke('tiro:query', 'encode', query),
  async chat(query, onSources) {
    const receive = (_event, ids) => onSources(ids);
    ipcRenderer.on('tiro:sources', receive);
    try {
      return await ipcRenderer.invoke('tiro:query', 'chat', query);
    } finally {
      ipcRenderer.removeListener('tiro:sources', receive);
    }
  },
});
