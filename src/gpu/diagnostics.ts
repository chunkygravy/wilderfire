const prefix = 'wilderfire.debug.';
const started = performance.now();
const events: string[] = [], samples: string[] = [];
let snapshot: () => unknown = () => ({});
let storageError = '';
let active = false;
function read(key: string) { try { return localStorage.getItem(prefix+key) || ''; } catch { return ''; } }
function write(key: string, value: string) { try { localStorage.setItem(prefix+key,value); } catch(e) { storageError=String(e); } }
function line(name: string, data: unknown) { return new Date().toISOString()+' +'+Math.round(performance.now()-started)+'ms '+name+' '+JSON.stringify(data); }
let lastComputeLog = 0;
export function debugEvent(name: string, data: unknown = {}) {
  const stage = data as {stage?: string; ms?: number};
  if (name === 'shader stage' && stage?.stage === 'compute queue' && (stage.ms ?? 0) < 1000) {
    const now = performance.now(); if (now-lastComputeLog < 1000) return; lastComputeLog=now;
  }
  events.push(line(name,data)); if(events.length>1000) events.shift();
}
export function report() { return ['WilderFire v0.2.6.0','Browser: '+navigator.userAgent,'Storage error: '+(storageError||'none'),'EVENTS',...events,'SNAPSHOTS',...samples].join('\n'); }
export function checkpoint() { try { samples.push(line('snapshot',snapshot())); if(samples.length>720) samples.shift(); write('current',report()); } catch(e) { debugEvent('snapshot error',String(e)); } }
export function debugCrash(data: unknown) { debugEvent('GPU DEVICE LOST',data); checkpoint(); write('crash',report()); }
export function startDiagnostics(get: () => unknown) { if(active)return; active=true; snapshot=get; const old=read('current'); if(old)write('previous',old); debugEvent('session start'); checkpoint(); window.setInterval(checkpoint,5000); window.addEventListener('pagehide',checkpoint); document.addEventListener('visibilitychange',()=>{debugEvent('visibility',document.visibilityState);if(document.hidden)checkpoint();}); }
export function downloadDiagnostics(which: 'current'|'previous'|'crash') { const value=which==='current'?report():read(which); if(!value)return false; const url=URL.createObjectURL(new Blob([value],{type:'text/plain'})); const a=document.createElement('a');a.href=url;a.download='WilderFire_Debug_'+which+'_'+new Date().toISOString().replace(/[:.]/g,'-')+'.txt';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);return true; }
