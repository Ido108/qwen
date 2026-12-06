/** Copies of the Director HTTP shapes (backend/director/schemas.py, design section 6). Keys match the Python models
 * as dumped with by_alias=True; tests/director.test.mjs checks a ProjectView fixture against these types. */

export type ProjectState='draft'|'running'|'waiting'|'blocked'|'paused'|'done'|'failed'|'cancelled';
export type Gate='review_cast'|'design_pick'|'approve_render';
export type BlockedReason='connect_llm'|'elevenlabs_key'|'audio_tools'|'disk_space'|'app_rendering_cloud';
export type StepStatus='pending'|'running'|'done'|'failed'|'skipped';
export type StepName='ingest'|'stems'|'transcribe'|'diarize'|'beats'|'voice_traits'|'duet'|'script_write'|'voice_cast'|'tts'
  |'refs_analysis'|'classify'|'structure'|'cast'|'design'|'grid'|'coverage'|'timing'|'story'|'write'|'validate'|'fix'
  |'compose'|'render'|'qa'|'redo'|'assemble'|'captions'|'deliver';
export type Format='music_clip'|'podcast_interview'|'dialogue_scene'|'cartoon_scene'|'story_ad';
export type FormatChoice='auto'|Format;
export type ReferenceMode='auto'|'leads_lineup'|'part_cast_lineup'|'separate';
export type ContentLevel='clean'|'implied'|'bold';
export type LipsyncOption='auto'|'none'|'speakers';
export type VoiceMode='tts'|'model';
export type StopAfter='analysis'|'plan'|'never';
export type ExactWordsKind='lyrics'|'script'|'none';
export type Voice='lead'|'choir'|'both'|'none';
export type Gender='male'|'female'|'unknown';
export type CharacterKind='user_character'|'real_person'|'cartoon'|'invented'|'narrator';
export type SectionLabel='intro'|'verse'|'pre_chorus'|'chorus'|'bridge'|'solo'|'instrumental'|'outro'|'segment'|'act';
export type PartKind='instrumental'|'sung'|'speech'|'silent';
export type Engine='ref2va'|'t2v';
/** mix | music | vocals | silence | speaker:S<n> */
export type AudioSource=string;
export type TakeStatus='submitting'|'queued'|'running'|'succeeded'|'failed'|'cancelled';
export type QaClass='off_model'|'off_style'|'child_like'|'text_or_stamps'|'graphic'|'broken'|'line_not_shown'|'wrong_mouth'
  |'missing_planned_shot'|'no_clean_end';
export type PartState='waiting'|'queued'|'rendering'|'checking'|'passed'|'redo'|'needs_you'|'failed'|'cancelled'|'filler';
export type FinalState='none'|'building'|'ready'|'outdated';
export type ElevenLabsSource='own'|'moise';

export type AudioInput={upload_id:string;name:string;start:number;end:number|null};
export type ExactWords={kind:ExactWordsKind;value:string};
export type ReferenceInput={image_id:string;name:string;label:string;person_id:string|null;role_hint:string};
export type Options={
  width:number;height:number;fps:24;ref_model:string;t2v_model:string;quality:'standard'|'turbo'|null;steps:number|null;
  reference_mode:ReferenceMode;content_level:ContentLevel;lipsync:LipsyncOption;voice_mode:VoiceMode;stop_after:StopAfter;
  max_redo_per_part:number;redo_budget_ratio:number;max_waves:number;seed_base:number|null;language:string|null;captions:boolean;
};
export type Input={
  id:string;created_at:number;title:string;brief:string;audio:AudioInput|null;exact_words:ExactWords;
  references:ReferenceInput[];format:FormatChoice;options:Options;
};

export type Blocked={reason:BlockedReason;message:string};
export type Activity={step:string|null;text:string;started_at:number|null};
export type StepView={name:StepName;state:StepStatus;seconds:number|null;error:string|null};
export type Word={i:number;text:string;start:number;end:number;type:'word'|'audio_event';speaker:string|null;spoken:string|null};
export type Section={label:SectionLabel;start:number;end:number};
export type SpeakerView={id:string;name:string;voice:string|null;seconds:number;lines:number;character:string|null;check:boolean;sample_url:string|null};
export type LineView={id:string;start:number;end:number;speaker:string|null;voice:Voice|null;text:string};
export type AnalysisView={
  duration:number|null;language:string|null;format:Format|null;bpm:number|null;speakers:SpeakerView[];structure:Section[];
  lines:LineView[];words:Word[]|null;
};
export type MergeSuggestion={from:string;into:string;why:string;confidence:number};
export type SpeakerSuggestions={speaker_merges:MergeSuggestion[]};

export type TtsVoice={engine:'elevenlabs';voice_id:string;model:string};
export type CharacterVoice={speaker:string|null;tts:TtsVoice|null};
export type CharacterReference={image_ids:string[];person_id:string|null;stamp:number|null};
export type Character={
  id:string;name:string;kind:CharacterKind;on_screen:boolean;gender:Gender;age:string;look:string;wardrobe:string;
  identity_marks:string[];voice:CharacterVoice;reference:CharacterReference;confidence:number;why:string;
};
export type Cast={characters:Character[];speaker_map:Record<string,string>;confirmed_by_user:boolean};

export type ShotSpan={
  shot:number;from_frame:number;to_frame:number;visible_to_frame:number|null;from:number;to:number;visible_to:number|null;
  lines:string[];voices:Voice[];
};
export type Issue={rule:number;detail:string};
export type Validation={ok:boolean;issues:Issue[]};
export type QaProblem={class:QaClass;shot:number|null;detail:string};
export type QaVerdict={verdict:'ok'|'redo';severity:'hard'|'soft'|null;problems:QaProblem[];checked_by:string[];second_check:QaVerdict|null};
export type TakeView={take:number;status:TakeStatus;job_id:string|null;qa:QaVerdict|null;chosen:boolean;seed:number;poster_url:string|null;sheet_url:string|null};
export type PartView={
  index:number;start:number;end:number;keep:number;render:number;kind:PartKind;section:string|null;cast:string[];
  lipsync:string|null;audio_source:AudioSource;engine:Engine;shots:number;timing:ShotSpan[];writer_prompt:string;
  validation:Validation|null;state:PartState;queue_position:number|null;step:number|null;total_steps:number|null;
  needs_rewrite:boolean;outdated:boolean;takes:TakeView[];locked:boolean;
};
export type ChatView={id:string;role:'user'|'director';text:string;parts:number[]|null;applied:boolean};
export type Estimate={render_frames:number;gpu_seconds:number};
export type FinalView={state:FinalState;url:string|null;frames:number|null};
export type ProjectView={
  id:string;title:string;revision:number;analysis_revision:number;state:ProjectState;waiting_for:Gate|null;
  blocked:Blocked|null;stop_after:StopAfter;activity:Activity|null;input:Input;steps:StepView[];analysis:AnalysisView|null;
  suggestions:SpeakerSuggestions;cast:Cast|null;parts:PartView[];chat:ChatView[];estimate:Estimate|null;final:FinalView;
};

export type Progress={done:number;total:number};
export type ProjectSummary={
  id:string;title:string;state:ProjectState;waiting_for:Gate|null;blocked:Blocked|null;created_at:number;updated_at:number;
  format:FormatChoice;poster_url:string|null;duration:number|null;progress:Progress;
};
export type ProjectList={projects:ProjectSummary[]};
export type CreatedProject={id:string;state:ProjectState;revision:number};
export type StateResponse={state:ProjectState};
export type CancelResponse={state:'cancelled';cancelled_jobs:string[]};
export type PartResponse={part:PartView;validation:Validation|null};
export type RerenderResponse={take:number};
export type MessageResponse={message:{id:string;at:number}};
export type EventsResponse={events:Record<string,unknown>[];next:number};
export type DirectorSettings={elevenlabs_saved:boolean;elevenlabs_source:ElevenLabsSource;moise_available:boolean};
export type AudioToolsProgress={stage:string;done_bytes:number;total_bytes:number};
export type AudioTools={ready:boolean;python:string|null;install_bytes:number;installing:boolean;progress:AudioToolsProgress|null;error:string|null};
export type DirectorActivity={running:number;projects:{id:string;title:string;step:string|null}[]};

/** Request bodies (section 6). Only the keys that are sent count; an explicit null (for example lipsync) clears. */
export type CreateProjectBody={
  title?:string;brief?:string;audio?:AudioInput|null;exact_words?:ExactWords;references?:ReferenceInput[];
  format?:FormatChoice;options?:Partial<Options>;
};
export type PatchProjectBody={title?:string;brief?:string;exact_words?:ExactWords;options?:Partial<Options>;stop_after?:StopAfter};
export type RunBody={from?:StepName;only?:StepName;until?:StepName};
export type CancelBody={cancel_jobs:boolean};
export type ApproveBody={gate:Gate};
export type SpeakersBody={
  renames?:Record<string,string>;line_speaker?:{line:string;speaker:string}[];line_voice?:{line:string;voice:Voice}[];
  merges?:{from:string;into:string}[];
};
export type SectionsBody={sections:Section[]};
export type CharacterPatch={
  id:string;name?:string;kind?:CharacterKind;on_screen?:boolean;gender?:Gender;age?:string;look?:string;wardrobe?:string;
  identity_marks?:string[];image_ids?:string[];height_px?:number;voice?:CharacterVoice;
};
export type CastBody={characters:CharacterPatch[];speaker_map?:Record<string,string>};
export type PickBody={job_id:string};
export type PartBody={writer_prompt?:string;lipsync?:string|null;cast?:string[];audio_source?:AudioSource;engine?:Engine;locked?:boolean;pinned_take?:number|null};
export type BorderBody={end:number};
export type RerenderBody={reason?:string};
export type TakeBody={take:number};
export type RewriteBody={note?:string;keep_locked:boolean};
export type MessageBody={text:string;parts?:number[]|null};
export type DirectorSettingsBody={elevenlabs_key?:string;elevenlabs_source?:ElevenLabsSource};
