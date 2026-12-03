/** Image to video: what the uploaded picture is. A first frame starts the video from the picture itself; a character
 *  reference keeps the person or subject and makes a new scene from the prompt (the Reference images workflow). */
export type ImageUseChoice='frame'|'reference';
export function ImageUse({value,onChange,disabled=false}:{value:ImageUseChoice;onChange:(choice:ImageUseChoice)=>void;disabled?:boolean}){
  return <div className="video-mode" role="group" aria-label="How the image is used">
    <button type="button" className={value==='frame'?'active':''} aria-pressed={value==='frame'} disabled={disabled} onClick={()=>value!=='frame'&&onChange('frame')}>First frame</button>
    <button type="button" className={value==='reference'?'active':''} aria-pressed={value==='reference'} disabled={disabled} onClick={()=>value!=='reference'&&onChange('reference')}>Character reference</button>
  </div>;
}
