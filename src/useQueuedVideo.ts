import {useEffect,useRef} from 'react';
import type {Api} from './ModelSettings';
import type {SavedJob} from './JobQueue';

/** Reattach after reload and follow the next job without replacing the active preview. */
export function useQueuedVideo(api:Api,kind:string,currentId:string|null,onFound:(job:SavedJob)=>void){
  const callback=useRef(onFound);callback.current=onFound;
  useEffect(()=>{
    if(currentId)return;
    let alive=true,timer:number;
    async function check(){
      try{const queue=await api('/api/queue');if(!alive)return;const matches=(item:SavedJob)=>item.kind===kind&&(kind!=='video'||item.request.workflow!=='orbit');const job=queue.active&&matches(queue.active)?queue.active:queue.pending?.find(matches)||queue.cloud_jobs?.find(matches);if(job){callback.current(job);return;}}catch{}
      if(alive)timer=window.setTimeout(check,2000);
    }
    check();return()=>{alive=false;clearTimeout(timer);};
  },[api,kind,currentId]);
}
