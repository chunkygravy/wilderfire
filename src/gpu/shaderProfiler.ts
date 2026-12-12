import { debugEvent } from './diagnostics';
import type { Flame } from '../core/flame';
import { visibleLayers } from '../core/flame';

export class ShaderProfiler {
  shader = '';
  compilations = 0;
  submissions = 0;
  longestQueueMs = 0;
  active: { stage: string; started: number; detail: unknown } | null = null;
  adapter: unknown = null;
  flame: unknown = null;
  describe(f: Flame) {
    this.flame = visibleLayers(f).map(l => [...l.xforms, ...(l.final ? [l.final] : []), ...l.moreFinals].map(x => ({
      variations: [...(x.preVariations ?? []), ...x.variations, ...(x.postVariations ?? [])].map(v => ({name:v.name, weight:v.weight, params:v.params})),
      weightingField:x.wfield
    })));
  }
  compiled(source: string, generationMs: number, pipelineMs: number) {
    let hash = 2166136261;
    for(let i=0;i<source.length;i++) hash=Math.imul(hash ^ source.charCodeAt(i),16777619);
    this.shader=(hash>>>0).toString(16);
    this.compilations++;
    debugEvent('shader profile',{shader:this.shader,characters:source.length,generationMs,pipelineMs,compilations:this.compilations});
  }
  begin(stage: string, detail: unknown = {}) {
    this.active={stage,started:performance.now(),detail};
  }
  end() {
    const a=this.active;
    if(!a)return;
    const ms=performance.now()-a.started;
    if(a.stage==='compute queue') {this.submissions++;this.longestQueueMs=Math.max(this.longestQueueMs,ms);}
    if(a.stage!=='compute queue'||ms>60)debugEvent('shader stage',{shader:this.shader,stage:a.stage,ms,detail:a.detail});
    this.active=null;
  }
  snapshot() {
    return {shader:this.shader,compilations:this.compilations,submissions:this.submissions,longestQueueMs:this.longestQueueMs,active:this.active?{...this.active,elapsedMs:performance.now()-this.active.started}:null};
  }
  context() {return { ...this.snapshot(), adapter:this.adapter, flame:this.flame };}
}
