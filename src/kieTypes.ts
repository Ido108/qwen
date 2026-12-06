/** The Kie.ai video models (reference/kie-video-catalog.json, served by /api/kie/catalog) and the pure rules of the form. */
export type KiePage='text'|'image'|'references'|'video-to-video'|'lipsync'|'upscale'|'extend'|'audio';
export type KieValue=string|number|boolean|null|string[]|Record<string,unknown>[]|undefined;
export type KieField={key:string;label:string;type:'prompt'|'text'|'select'|'number'|'integer'|'bool'|'image'|'images'|'video'|'videos'|'audio'|'audios'|'json';
  required?:boolean;default?:KieValue;options?:(string|number)[];option_labels?:Record<string,string>;min?:number;max?:number;step?:number;
  max_items?:number;max_length?:number;help?:string;when?:{key:string;in:(string|number)[]};advanced?:boolean;ui_only?:boolean;item_fields?:KieField[]};
type Rates={by?:string;rates?:Record<string,number>;rate?:number};
export type KiePrice={per_second?:Rates;with_video?:Record<string,number>;addon?:{when:{key:string;in:(string|number)[]};by:string;rates:Record<string,number>};
  audio_rates?:{key:string;rates:Record<string,number>};adds_input_video_seconds?:boolean;image_extra?:{key:string;free:number;credits_each:number};
  seconds_from?:string|string[];extra?:string;verified?:boolean};
export type KieModel={id:string;model:string;title:string;vendor:string;pages:KiePage[];doc:string;note:string;fields:KieField[];price:KiePrice;output:'video'|'audio'};
export type KieValues=Record<string,KieValue>;

export const KIE_PAGES:[KiePage,string][]=[['text','Text to video'],['image','Image to video'],['references','Character reference'],['video-to-video','Video to video'],['lipsync','Lip sync'],['upscale','Upscale'],['extend','Extend'],['audio','Sound']];
export const USD_PER_CREDIT=0.005;

const value=(fields:KieField[],values:KieValues,key:string)=>values[key]!==undefined?values[key]:fields.find(f=>f.key===key)?.default;
export const isEmpty=(v:KieValue)=>v==null||v===''||(Array.isArray(v)&&!v.length);

/** A field with `when` shows only while the other field (or its default) has one of the listed values. */
export function shown(field:KieField,fields:KieField[],values:KieValues){
  if(!field.when)return true;
  const other=value(fields,values,field.when.key);
  return field.when.in.some(option=>String(option)===String(other));
}

/** The form's values for a model: what was used last for it, else the docs defaults; an empty prompt takes the page's prompt. */
export function initialValues(model:KieModel,saved:KieValues|undefined,prompt=''):KieValues{
  const values:KieValues={};
  for(const field of model.fields)if(field.default!==undefined)values[field.key]=field.default;
  Object.assign(values,saved||{});
  const promptField=model.fields.find(f=>f.type==='prompt');
  if(promptField&&prompt.trim()&&isEmpty(values[promptField.key]))values[promptField.key]=prompt;
  return values;
}

/** What is sent: the fields that are shown, without empty ones. */
export function visibleValues(model:KieModel,values:KieValues):KieValues{
  const result:KieValues={};
  for(const field of model.fields)if(shown(field,model.fields,values)&&!isEmpty(values[field.key]))result[field.key]=values[field.key];
  return result;
}

/** The first required field that is shown and empty, for the button hint. */
export function missingField(model:KieModel,values:KieValues):KieField|null{
  return model.fields.find(f=>f.required&&f.default===undefined&&shown(f,model.fields,values)&&isEmpty(values[f.key]))||null;
}

/** Seconds of the media the person chose: the videos (reference or source) and the audio. */
export type KieMediaSeconds={video:number;audio:number};

/** The price estimate for the current choices, or null when the price or the length is not known. */
export function estimate(model:KieModel,values:KieValues,media:KieMediaSeconds):{credits:number;usd:number}|null{
  const price=model.price,per=price?.per_second;
  if(!price?.verified||!per)return null;
  const fields=model.fields,tier=per.by!=null?String(value(fields,values,per.by)):'';
  let rate=per.rate??per.rates?.[tier];
  if(rate==null)return null;
  if(price.audio_rates&&value(fields,values,price.audio_rates.key)===true)rate=price.audio_rates.rates[tier]??rate;
  if(price.with_video&&media.video>0)rate=price.with_video[tier]??rate;
  if(price.addon){const addon=price.addon,on=price.addon.when.in.some(option=>String(option)===String(value(fields,values,addon.when.key)));
    if(on)rate+=addon.rates[String(value(fields,values,addon.by))]||0;}
  const sources=Array.isArray(price.seconds_from)?price.seconds_from:price.seconds_from?[price.seconds_from]:[];
  let seconds=0;
  for(const source of sources){
    const found=source==='input_video'?media.video:source==='input_audio'?media.audio
      :source==='frames'?Number(value(fields,values,'num_frames'))/Number(value(fields,values,'frames_per_second')):Number(value(fields,values,source));
    if(Number.isFinite(found)&&found>0){seconds=found;break;}
  }
  if(!seconds)return null;
  if(price.adds_input_video_seconds)seconds+=media.video;
  let credits=rate*seconds;
  if(price.image_extra){const images=values[price.image_extra.key];const count=Array.isArray(images)?images.length:0;credits+=Math.max(0,count-price.image_extra.free)*price.image_extra.credits_each;}
  credits=Math.round(credits*10)/10;
  return {credits,usd:Math.round(credits*USD_PER_CREDIT*100)/100};
}

export const formatEstimate=(cost:{credits:number;usd:number})=>`about ${cost.credits.toLocaleString('en-US')} credits, $${cost.usd.toFixed(2)}`;
export const formatCredits=(credits:number)=>`${Math.floor(credits).toLocaleString('en-US')} credits`;

/** Models of one page, grouped by vendor, in catalog order. */
export function byVendor(models:KieModel[],page?:KiePage):[string,KieModel[]][]{
  const groups=new Map<string,KieModel[]>();
  for(const model of models)if(!page||model.pages.includes(page))groups.set(model.vendor,[...(groups.get(model.vendor)||[]),model]);
  return [...groups];
}

/** The Kie.ai page: every model once, under the first task it does. */
export function byTask(models:KieModel[]):[string,KieModel[]][]{
  return KIE_PAGES.map(([page,label])=>[label,models.filter(m=>m.pages[0]===page)] as [string,KieModel[]]).filter(([,items])=>items.length);
}

export const optionLabel=(field:KieField,option:string|number)=>field.option_labels?.[String(option)]??String(option);
