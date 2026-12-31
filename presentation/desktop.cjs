// Optional native launcher. The renderer loads the same self-contained HTML file.
const {app, BrowserWindow, ipcMain, shell} = require('electron');
const {spawn} = require('node:child_process');
const {createInterface} = require('node:readline');
const path = require('node:path');

const root = path.resolve(__dirname, '..');
const pending = new Map();
let worker;
let serial = 0;

function startWorker() {
  worker = spawn('../app/backend/.venv/bin/python', ['-Bu', 'presentation.py', 'native'], {
    cwd: root, stdio: ['pipe', 'pipe', 'inherit'],
  });
  function stop() {
    for (const job of pending.values()) job.reject(new Error('The local model stopped.'));
    pending.clear();
    worker = null;
  }
  worker.once('error', stop);
  worker.once('exit', stop);
  worker.stdin.on('error', () => worker?.kill());
  createInterface({input: worker.stdout}).on('line', line => {
    let message;
    try { message = JSON.parse(line); } catch { return; }
    const job = pending.get(message.id);
    if (!job) return;
    if (message.sources) {
      if (!job.sender.isDestroyed()) job.sender.send('tiro:sources', message.sources);
      return;
    }
    pending.delete(message.id);
    if (message.error) job.reject(new Error(message.error));
    else job.resolve(message.result);
  });
}

app.whenReady().then(() => {
  const win = new BrowserWindow({
    width: 1280, height: 800, backgroundColor: '#f7f5f0',
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      sandbox: true, contextIsolation: true, nodeIntegration: false,
    },
  });
  win.webContents.on('will-navigate', event => event.preventDefault());
  win.webContents.setWindowOpenHandler(({url}) => {
    if (url === 'https://huggingface.co/datasets/lycianapp/turkish-court-decisions') shell.openExternal(url);
    return {action: 'deny'};
  });
  ipcMain.handle('tiro:query', (event, action, query) => {
    if (event.sender !== win.webContents || event.senderFrame !== win.webContents.mainFrame ||
        !['chat', 'encode'].includes(action) || typeof query !== 'string' || !query.trim() || query.length > 350) {
      throw new Error('Invalid question');
    }
    if (!worker) startWorker();
    return new Promise((resolve, reject) => {
      const id = ++serial;
      pending.set(id, {resolve, reject, sender: event.sender});
      worker.stdin.write(JSON.stringify({id, action, query}) + '\n');
    });
  });
  win.loadFile(path.join(root, 'output/Tiro-Embed.html'));
});
app.on('window-all-closed', () => app.quit());
app.on('before-quit', () => worker?.kill());
