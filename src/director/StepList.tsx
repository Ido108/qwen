import type {ProjectView} from './directorTypes';
import {stepStrip,type PanelKey,type StripKey} from './directorState';

const PANEL:Record<StripKey,PanelKey>={analysis:'analysis',cast:'cast',plan:'plan',render:'plan',video:'video'};

/** The step strip on top of the right column (a select on narrow screens). */
export function StepList({view,panel,onPanel}:{view:ProjectView;panel:PanelKey;onPanel:(panel:PanelKey)=>void}){
  const items=stepStrip(view);
  const mark=(state:string)=>state==='done'?<span className="dr-check" aria-hidden="true">✓</span>:state==='running'?<span className="vs-spinner" aria-hidden="true"/>:null;
  return <>
    <nav className="dr-strip" role="tablist" aria-label="Steps">{items.map(item=><button key={item.key} type="button" role="tab"
      aria-selected={PANEL[item.key]===panel&&item.key!=='render'}
      onClick={()=>onPanel(PANEL[item.key])}>{mark(item.state)}{item.label}{item.state==='done'?<span className="sr-only"> (done)</span>:null}</button>)}</nav>
    <label className="dr-strip-select dr-field"><span>Show</span><select value={panel} onChange={e=>onPanel(e.target.value as PanelKey)}>
      {items.filter(item=>item.key!=='render').map(item=><option key={item.key} value={PANEL[item.key]}>{item.label}</option>)}</select></label>
  </>;
}
