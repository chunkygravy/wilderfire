import { el, toast } from './common';
import { downloadDiagnostics } from '../gpu/diagnostics';
export function buildDiagnosticsPanel(root: HTMLElement) {
 const section=el('div','section');
 section.append(el('h3','','Diagnostics'),el('p','','Local diagnostic logging is active. Reports contain recent GPU events and five-second snapshots.'));
 for(const [key,label] of [['current','Current session'],['previous','Previous session'],['crash','Last crash report']] as const) {
  const button=el('button','',label);
  button.onclick=()=>{if(!downloadDiagnostics(key))toast('No saved report available.','error');};
  section.append(button);
 }
 root.append(section);
}
