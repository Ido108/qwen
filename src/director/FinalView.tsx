import type {ProjectView} from './directorTypes';
import {clock,mediaKey} from './directorState';

export function FinalView({view,onShowInFolder}:{view:ProjectView;onShowInFolder:()=>void}){
  const final=view.final;
  if(final.state==='building'||(view.state==='running'&&final.state!=='ready'))return <div className="dr-row"><span className="vs-spinner" aria-hidden="true"/><span>{view.activity?.text||'Joining the parts'}</span></div>;
  if(!final.url)return <p className="dr-muted">The video is not finished yet.</p>;
  return <div className="dr-refs">
    <video className="dr-player" controls preload="metadata" src={`${final.url}${final.url.includes('?')?'&':'?'}r=${mediaKey(view)}`}/>
    <div className="dr-row">
      <span className="dr-muted dr-grow">{final.frames?`${clock(final.frames/24)} · ${final.frames} frames`:null}{final.state==='outdated'?' · Some parts changed since this video was joined.':''}</span>
      <a className="button secondary" href={`/api/director/projects/${view.id}/final?download=true`} download>Download video</a>
      <button type="button" className="button secondary" onClick={onShowInFolder}>Show in folder</button>
    </div>
  </div>;
}
