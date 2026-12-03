import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import ts from 'typescript';
const source=readFileSync(new URL('../src/partProgress.ts',import.meta.url),'utf8');
const code=ts.transpileModule(source,{compilerOptions:{target:ts.ScriptTarget.ES2022,module:ts.ModuleKind.ESNext}}).outputText;
const {inParts,partView,partStateSeconds,partRanges,partRetryNote}=await import('data:text/javascript;base64,'+Buffer.from(code).toString('base64'));

const base={kind:'reference-video',status:'running',total_parts:3,request:{frames:362}};
const near=(a,b)=>assert.ok(Math.abs(a-b)<1e-9,`${a} is not ${b}`);
const sampled=part=>[{stage:'generating',started_at:10,part}];

test('a job reaches the part card when a part is prepared or made',()=>{
  assert.equal(inParts({...base,stage:'decoding_source'}),false);
  assert.equal(inParts({...base,stage:'preparing_parts',parts_phase:'prepare',preparing_part:1}),true);
  assert.equal(inParts({...base,stage:'generating',part:2}),true);
  assert.equal(inParts({...base,kind:'multi-reference',stage:'generating',part:2}),true);
  assert.equal(inParts({...base,total_parts:1,part:1}),false);
  assert.equal(inParts({...base,kind:'upscale',part:1}),false);
});

test('the three states of a part, and a part counts whole only when it is saved',()=>{
  let view=partView({...base,part:1,parts_phase:'generate',stage:'preparing_conditioning'});
  assert.deepEqual([view.part,view.state,view.label,view.inPart],[1,0,'Getting this part ready',0]);
  view=partView({...base,part:1,parts_phase:'generate',stage:'generating',step:4,total_steps:8});
  assert.deepEqual([view.state,view.label],[1,'Generating']);near(view.inPart,.425);
  view=partView({...base,part:1,parts_phase:'generate',stage:'decoding',step:8,total_steps:8,stage_history:sampled(1)});
  assert.deepEqual([view.state,view.label],[2,'Finishing this part']);near(view.inPart,.85);
  near(partView({...base,part:1,stage:'checking_part',step:8,total_steps:8,stage_history:sampled(1)}).inPart,.85);
  near(partView({...base,part:1,stage:'saving_part',step:8,total_steps:8,stage_history:sampled(1)}).inPart,.95);
  // The last part after sampling is not 100%: decode, checks and save still run.
  view=partView({...base,part:3,parts_saved:2,stage:'decoding_audio',step:8,total_steps:8,stage_history:sampled(3)});
  near(view.saved+view.inPart,2.85);
  view=partView({...base,part:3,parts_saved:3,stage:'saving',step:8,total_steps:8,stage_history:sampled(3)});
  assert.deepEqual([view.inPart,view.label,view.left],[0,'Saving the video',0]);
});

test('a part of two shots is not at the end of its sampling after the decode of the first shot',()=>{
  near(partView({...base,part:1,stage:'decoding',step:8,total_steps:16,stage_history:sampled(1)}).inPart,.425);
});

test('stages before the sampling of a later part never show the part as finishing',()=>{
  // The names the worker sends at the start of a part, with the decode of the part before in the job's history.
  const history=[...sampled(1),{stage:'decoding',started_at:20,part:1},{stage:'saving_part',started_at:21,part:1}];
  for(const stage of ['decoding_source','preparing_conditioning','encoding_guide','loading_vae_gpu','loading_model','loading_model_gpu','initializing_video','loading_encoder_gpu','a_stage_added_later']){
    const view=partView({...base,part:2,parts_saved:1,parts_phase:'generate',stage,stage_seconds:{decoding:3},stage_history:history});
    assert.deepEqual([stage,view.state,view.label,view.inPart],[stage,0,'Getting this part ready',0]);
  }
  // Text / Image to video and Character reference set the next part before its first stage.
  const stale=partView({...base,kind:'multi-reference',part:2,parts_saved:1,stage:'decoding_audio',step:8,total_steps:8,stage_history:history});
  assert.deepEqual([stale.state,stale.inPart],[0,0]);
});

test('while parts are prepared the card stays on the part that is made next',()=>{
  const wanted={parts_to_generate:[1,2,3]};
  let view=partView({...base,...wanted,parts_phase:'prepare',part:1,preparing_part:1,stage:'preparing_parts'});
  assert.deepEqual([view.part,view.label,view.inPart,view.left],[1,'Getting this part ready',0,3]);
  // After part 1 is saved, parts 2 and 3 are prepared: job.part runs 2, 3 and back to 2 with the decode stage of
  // part 1 still the latest known stage of the job.
  const after={...base,...wanted,parts_saved:1,parts_phase:'prepare',stage_seconds:{decoding:3},stage_history:[...sampled(1),{stage:'saving_part',started_at:30,part:1}]};
  view=partView({...after,part:2,preparing_part:2,stage:'preparing_parts'});
  assert.deepEqual([view.part,view.state,view.label,view.left],[2,0,'Getting this part ready',2]);
  view=partView({...after,part:3,preparing_part:3,stage:'encoding_source_video'});
  assert.deepEqual([view.part,view.state,view.label,view.inPart],[2,0,'Getting part 3 ready',0]);
  view=partView({...after,part:3,preparing_part:2,stage:'encoding_prompt'});
  assert.deepEqual([view.part,view.label],[2,'Getting this part ready']);
  // A part prepared again for another try is the same part.
  view=partView({...after,part:2,preparing_part:2,stage:'preparing_parts',part_retry:{part:2,attempt:2,face_kept:true,scene_kept:true,timing_kept:false,timing_lag:-13}});
  assert.equal(view.part,2);
  // Without the list of parts to make (a job of an earlier version) the next part is the one after the saved ones.
  assert.equal(partView({...base,parts_saved:1,parts_phase:'prepare',part:3,preparing_part:3,stage:'preparing_parts'}).part,2);
});

test('parts kept as they are do not count as work left',()=>{
  const job={...base,total_parts:6,parts_to_generate:[3,4,5]};
  let view=partView({...job,parts_phase:'prepare',part:3,preparing_part:3,stage:'preparing_parts'});
  assert.deepEqual([view.part,view.left],[3,3]);
  view=partView({...job,parts_phase:'generate',part:1,stage:'saving_part'});
  assert.deepEqual([view.part,view.label,view.left],[1,'Finishing this part',3]);
  view=partView({...job,parts_phase:'generate',part:3,parts_saved:2,stage:'generating',step:4,total_steps:8});
  near(view.left,3-.425);
  view=partView({...job,parts_phase:'generate',part:6,parts_saved:5,stage:'saving_part'});
  assert.equal(view.left,0);
  // Text / Image to video sends no list: every part is made.
  near(partView({...base,kind:'video',part:2,parts_saved:1,stage:'generating',step:4,total_steps:8}).left,2-.425);
});

test('the whole-video value of a real order of updates never needs to go back when the highest value is kept',()=>{
  const wanted={parts_to_generate:[1,2,3]},done={stage_history:sampled(1)};
  const run=[
    {...wanted,parts_phase:'prepare',part:1,preparing_part:1,stage:'preparing_parts'},
    {...wanted,parts_phase:'generate',part:1,stage:'generating',step:8,total_steps:8},
    {...wanted,...done,parts_phase:'generate',part:1,stage:'checking_part',step:8,total_steps:8},
    // Part 1 is made again: its stages start over.
    {...wanted,...done,parts_phase:'generate',part:1,stage:'initializing_video',step:8,total_steps:8},
    {...wanted,...done,parts_phase:'generate',part:1,stage:'generating',step:2,total_steps:8},
    {...wanted,...done,parts_phase:'generate',part:1,stage:'saving_part',step:8,total_steps:8},
    {...wanted,...done,parts_saved:1,parts_phase:'prepare',part:3,preparing_part:3,stage:'preparing_parts'},
    {...wanted,...done,parts_saved:1,parts_phase:'generate',part:2,stage:'decoding_source'},
  ].map(values=>partView({...base,...values}));
  const values=run.map(view=>view.saved+view.inPart);
  near(values[2],.85);near(values[3],0);near(values[4],.2125);
  let highest=0;
  const shown=values.map(value=>highest=Math.max(highest,value));
  assert.deepEqual(shown.map(value=>Math.floor(100*value/3)),[0,28,28,28,28,31,33,33]);
  assert.deepEqual(run.map(view=>view.part),[1,1,1,1,1,1,2,2]);
});

test('the time of the label runs over the short stages inside it',()=>{
  const job={...base,part:2,parts_saved:1,parts_phase:'generate',stage:'loading_model_gpu',stage_started_at:130,stage_history:[
    {stage:'generating',started_at:50,part:1},{stage:'saving_part',started_at:90,part:1},
    {stage:'preparing_parts',started_at:95,part:2},{stage:'encoding_prompt',started_at:104,part:3},
    {stage:'decoding_source',started_at:110,part:2},{stage:'preparing_conditioning',started_at:111,part:2},
    {stage:'loading_model',started_at:120,part:2},{stage:'generating',started_at:129.9,part:2}]};
  // From the first stage of the part, not from the latest move to the GPU, and without the parts prepared before it.
  assert.equal(partStateSeconds(job,partView(job),140),30);
  const decoding={...job,stage:'loading_decoder_gpu',stage_started_at:171,step:8,total_steps:8,stage_history:[...job.stage_history,
    {stage:'loading_model_gpu',started_at:130,part:2},{stage:'generating',started_at:140,part:2},
    {stage:'releasing_model',started_at:170,part:2},{stage:'decoding',started_at:170.5,part:2}]};
  assert.equal(partView(decoding).state,2);
  assert.equal(partStateSeconds(decoding,partView(decoding),175),5);
  // A preparation of several parts is one stretch of time.
  const preparing={...job,parts_phase:'prepare',part:3,preparing_part:3,stage:'encoding_source_video',stage_started_at:100,stage_history:job.stage_history.slice(0,3)};
  assert.equal(partStateSeconds(preparing,partView(preparing),104),9);
  assert.equal(partStateSeconds({...job,stage_started_at:undefined},partView(job),140),0);
});

test('the times of a part are the ones the worker reports, where it reports them',()=>{
  const edges=[0,124,243,362];
  const planned=[[0,124/24],[124/24,243/24],[243/24,362/24]];
  assert.deepEqual(partRanges({...base,part:1},edges,362),planned);
  // A saved part and the part made now have their real times (a border moved to a cut of the source).
  const job={...base,request:{frames:362,source_start_seconds:10},parts_saved:1,part:2,parts_phase:'generate',
    parts:[{index:1,start_seconds:0,end_seconds:4.25}],part_start_seconds:14.25,part_end_seconds:19.458};
  const ranges=partRanges(job,edges,362);
  assert.deepEqual(ranges[0],[0,4.25]);near(ranges[1][0],4.25);near(ranges[1][1],9.458);assert.deepEqual(ranges[2],planned[2]);
  // While other parts are prepared, part_start_seconds still belongs to the part made before.
  assert.deepEqual(partRanges({...job,parts_phase:'prepare',part:3,preparing_part:3},edges,362)[2],planned[2]);
  // A part prepared again keeps its own times.
  near(partRanges({...job,parts_phase:'prepare',preparing_part:2,part_retry:{part:2,attempt:2,face_kept:false}},edges,362)[1][0],4.25);
  assert.deepEqual(partRanges({...job,part_ranges:[[0,4.25],[4.25,9.458],[9.458,15.083]]},edges,362)[2],[9.458,15.083]);
  // A planned border that is missing ends at the end of the video.
  assert.deepEqual(partRanges({...base,total_parts:2,part:1},[0,181],362),[[0,181/24],[181/24,362/24]]);
});

test('the note about a part that is made again says why, only while it is made again',()=>{
  const job={...base,part:2,parts_saved:1,parts_phase:'generate',stage:'generating'};
  const note=retry=>partRetryNote({...job,part_retry:retry},partView(job));
  assert.equal(note({part:2,attempt:2,face_kept:false,scene_kept:true,timing_kept:true,timing_lag:0}),'Part 2 is being made again: the face did not come out right.');
  assert.equal(note({part:2,attempt:2,face_kept:true,scene_kept:false,timing_kept:false,timing_lag:-13}),'Part 2 is being made again: the background changed.');
  assert.equal(note({part:2,attempt:3,face_kept:true,scene_kept:true,timing_kept:false,timing_lag:-13}),'Part 2 is being made again, try 3: it ran 13 frames behind the source video.');
  assert.equal(note({part:2,attempt:2,face_kept:true,scene_kept:true,timing_kept:false,timing_lag:9}),'Part 2 is being made again: it ran 9 frames ahead of the source video.');
  // A job of an earlier version reports only the face check.
  assert.equal(note({part:2,face_kept:true,scene_change:.4,timing_lag:0}),'Part 2 is being made again.');
  assert.equal(note(undefined),'');
  assert.equal(note({part:1,attempt:2,face_kept:false}),'');
  const saved={...job,parts_saved:2,part_retry:{part:2,attempt:2,face_kept:false}};
  assert.equal(partRetryNote(saved,partView(saved)),'');
  const saving={...job,stage:'saving_part',part_retry:{part:2,attempt:2,face_kept:false}};
  assert.equal(partRetryNote(saving,partView(saving)),'');
  // The preparation for the next try is still the same part.
  const again={...job,parts_phase:'prepare',preparing_part:2,stage:'preparing_parts',parts_to_generate:[1,2,3],part_retry:{part:2,attempt:2,face_kept:true,scene_kept:true,timing_kept:false,timing_lag:-13}};
  assert.equal(partRetryNote(again,partView(again)),'Part 2 is being made again: it ran 13 frames behind the source video.');
});
