// Produce a local development window with the real Tiro settings component.
const fs = require('node:fs');
const path = require('node:path');
const {buildSync} = require('./local/tiro/desktop/node_modules/esbuild');
const base = path.resolve(__dirname, 'local/tiro/desktop/src/renderer/src');
const model = path.resolve(__dirname, 'local/tiro-embed-pilot-v1-Q8_0.gguf');
const icon=fs.readFileSync(path.join(base,'assets/tiro_icon.svg')).toString('base64');
const pilot={path:model,filename:path.basename(model),size_bytes:fs.statSync(model).size};
const src=`
import React, {useEffect,useState} from 'react';
import {createRoot} from 'react-dom/client';
import {SettingsView} from './components/SettingsView';
import {fetchModeInfo, getBackendUrl} from './api';
import {SHOW_DEV_EMBEDDINGS} from './lib/modelSelection';
import './styles.css';

function DevSettings(){
  const [url,setUrl]=useState('');
  const [status,setStatus]=useState("Tiro sunucusuna bağlanılıyor…");
  const [theme,setTheme]=useState("light");
  const [open,setOpen]=useState(true);
  useEffect(()=>{
    async function connect(){
      const backend=await getBackendUrl();
      if(!SHOW_DEV_EMBEDDINGS || (await fetchModeInfo(backend)).prod_mode!==false){
        setStatus("Bu pencere yalnızca Tiro geliştirme modunda kullanılabilir.");
        return;
      }
      setUrl(backend);
    }
    connect().catch(()=>setStatus("Yerel Tiro sunucusuna ulaşılamadı. Tiro çalışırken bağlantıyı yeniden dene."));
  },[]);
  return <div className={"container theme-"+theme}>
    <div className="panel">
      <img src={document.querySelector("link[rel=icon]").href} alt="Tiro" width="48" height="48"/>
      <h2>Tiro · Geliştirici ayarları</h2>
      {url ? <button className="settings-secondary-btn" onClick={()=>setOpen(true)}>Ayarları aç</button> :
         <><p role="status">{status}</p><button className="settings-secondary-btn" onClick={()=>location.reload()}>Yeniden dene</button></>}
      <a href="http://localhost:5173/">Tiro'ya dön</a>
    </div>
    {url && open && <SettingsView initialTab="embedding" backendUrl={url} theme={theme} onThemeChange={setTheme} onClose={()=>setOpen(false)}/>}
  </div>;
}
createRoot(document.querySelector('#root')).render(<DevSettings/>);
`;
const {outputFiles}=buildSync({
 stdin:{contents:src,loader:'tsx',resolveDir:base},bundle:true,write:false,
 outfile:'settings.js',platform:'browser',format:'iife',target:'es2022',
 minify:true,legalComments:'inline',loader:{'.ttf':'dataurl','.svg':'dataurl'},
 define:{'import.meta.env.DEV':'true','import.meta.env.VITE_BACKEND_URL':'undefined',
  'process.env.NODE_ENV':'"development"','__TIRO_DEV_EMBEDDING__':JSON.stringify(pilot)}
});
const data=ext=>outputFiles.find(x=>x.path.endsWith(ext)).text;
const html=`<!doctype html><html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; font-src data:; connect-src http://127.0.0.1:19521 http://127.0.0.1:8000; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Tiro Dev | Embedding Modelleri</title><link rel="icon" href="data:image/svg+xml;base64,${icon}">
<style>${data('.css')}
.container{display:grid;place-items:center;background:var(--bg-primary);color:var(--text-primary);height:100dvh}
.panel{display:grid;justify-items:center;gap:24px;text-align:center;font-size:15px;padding:24px}.panel a{color:var(--accent-primary)}
</style></head><body><div id="root"></div>
<script>${data('.js').replace(/<\/script/gi,'<\\/script')}</script></body></html>`;
fs.writeFileSync('output/Tiro-Dev.html',html.replaceAll(String.fromCharCode(8212),','));
