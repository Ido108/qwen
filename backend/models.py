from __future__ import annotations
import hashlib
import json
import os
import shutil
import stat
import threading
import time
from pathlib import Path
from .common import APP_DIR, DATA_DIR, MODELS_DIR, write_json
from . import model_library, int8_copies

os.environ['HF_HOME']=str(DATA_DIR/'hf-cache')
os.environ['HF_XET_CACHE']=str(DATA_DIR/'hf-cache'/'xet')
# The Xet transfer path bypasses tqdm_class, so Cancel was ignored until the
# whole file finished. Plain HTTP reports every chunk and stops on Cancel.
os.environ['HF_HUB_DISABLE_XET']='1'

CATALOG_PATH=APP_DIR/'reference'/'model-catalog.json'
EXTENSION_CATALOG_PATH=APP_DIR/'reference'/'reference-video-catalog.json'
TOOLS_PATH=APP_DIR/'reference'/'image-tools.json'
INSTALL_PATH=DATA_DIR/'installed-models.json'
lock=threading.RLock()
transfer={'status':'idle'}
cancel_event=threading.Event()
active_download=None

def catalog():
    items=json.loads(CATALOG_PATH.read_text(encoding='utf-8'))
    if EXTENSION_CATALOG_PATH.is_file():
        items.extend(json.loads(EXTENSION_CATALOG_PATH.read_text(encoding='utf-8')))
    from .civitai import user_catalog
    from .lora_preferences import read
    preferences = read()
    return accelerated([{**item, **preferences.get(item['id'], {})} for item in items+user_catalog()])

ACCELERATED_FAMILIES=('minimax-h3','minimax-h3-ref2va')
PROFILE_FIELDS=('steps','sampler','scheduler','guidance','video_shift','audio_shift','sigmas','source','label','note','added_on')

def takes_accelerator(item):
    """A checkpoint a step-distillation LoRA can go on: not one with Turbo merged in, not one whose card says no
    Turbo LoRA. A Ref2VA checkpoint takes one when it already has a Turbo profile (a GGUF Ref2VA does not)."""
    defaults=item.get('generation_defaults') or {}
    if item.get('kind') not in ('video','reference-video') or item.get('family') not in ACCELERATED_FAMILIES:
        return False
    if defaults.get('embedded_turbo') or defaults.get('no_turbo') or defaults.get('quality','standard')!='standard':
        return False
    return item['family']=='minimax-h3' or 'turbo' in (defaults.get('profiles') or {})

def size_class(item):
    """'full' for a checkpoint with every layer of MiniMax H3 (34 GB as INT8 or FP8), 'pruned' for the smaller
    release (21 GB). A speed LoRA made for one size does not load on the other, so its mode names the size."""
    size=(item.get('files') or [{}])[0].get('bytes') or item.get('bytes') or 0
    scale={'BF16':2,'FP16':2,'FP32':4}.get(str(item.get('format','')).upper(),1)
    return 'full' if size>=28*1024**3*scale else 'pruned'

def accelerated(items):
    """Every speed LoRA (an entry with `speed_mode`) becomes a generation mode of each checkpoint of its
    families: its own steps, sampler, scheduler, shifts or sigmas, with the LoRA at strength 1."""
    accelerators=[item for item in items if item.get('speed_mode')]
    if not accelerators:
        return items
    out=[]
    for item in items:
        if takes_accelerator(item):
            extra={}
            for lora in accelerators:
                spec=lora['speed_mode']
                if item['family'] in spec['families'] and item['id'] in spec.get('only',[item['id']]) and spec.get('size',size_class(item))==size_class(item):
                    extra[spec['quality']]={**{k:spec[k] for k in PROFILE_FIELDS if k in spec},'guidance':1.0,
                        'lora_id':lora['id'],'field_sources':{'steps':'model','sampler':'model','scheduler':'model'}}
            if extra:
                defaults=item['generation_defaults']
                item={**item,'generation_defaults':{**defaults,'profiles':{**(defaults.get('profiles') or {}),**extra}}}
        out.append(item)
    return out

def entry(model_id):
    for item in catalog():
        if item['id']==model_id:
            return item
    raise ValueError('Unknown model.')

def image_tools():
    from .prompt_registry import apply_tools
    return apply_tools(json.loads(TOOLS_PATH.read_text(encoding='utf-8')))

def image_tool(tool_id):
    for tool in image_tools():
        if tool['id']==tool_id:
            return tool
    raise ValueError('Unknown image tool.')

def installed_manifest():
    try:
        return json.loads(INSTALL_PATH.read_text(encoding='utf-8'))
    except (FileNotFoundError, ValueError):
        return {}

def store_path(item,file,root=None):
    """Where the catalog keeps the file (downloads, removal), under root (the data folder by default)."""
    root=root or MODELS_DIR
    path=(root/item['directory']/file['path']).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Invalid model path.')
    return path

def local_path(item,file):
    """The file to read: a complete copy in the shared model library (LIBRARY_DIR) first, else the data folder's file."""
    return model_library.find(item,file) or store_path(item,file)

def download_target(item,file,legacy=None):
    """Where a new file goes: the model library when its drive has room, else the data folder (legacy, by default its catalog path).
    A partial download already in the data folder continues there."""
    legacy=legacy or store_path(item,file)
    if any(legacy.with_name(legacy.name+suffix).exists() for suffix in ('','.part',*[f'.part{i}' for i in range(8)])):
        return legacy
    return model_library.download_path(item,file,legacy)

def is_installed(model_id):
    item=entry(model_id)
    saved=installed_manifest().get(model_id,{})
    return saved.get('verified') and saved.get('revision')==item['revision'] and all(
        local_path(item,file).is_file() and local_path(item,file).stat().st_size==file['bytes']
        for file in item['files'])

QWEN_ENCODERS=('encoder-int8','encoder-bf16')
KREA_ENCODERS=('krea2-encoder-bf16',)
KREA_STYLE_LORA='krea2-lora-style-reference'
KREA_IDENTITY_LORA='krea2-lora-identity-edit'
KREA_REFERENCE_MODES=('identity','style')
ZIMAGE_ENCODERS=('zimage-encoder-bf16',)
FLUX3_ENCODERS=('flux3-encoder-int8',)
MOSS_ENCODERS=('moss-encoder-int8','moss-encoder-w4a8','moss-encoder-bf16')

def is_moss(item):
    """MOSS Image (SFT, Base or Turbo): its own DiT, Qwen3.5 9B encoder and FLUX.2 VAE, run by moss_engine."""
    return item.get('family','').startswith('moss-image')

def is_flux3(item):
    return item.get('family','').startswith('flux3-klein')

def is_krea(item):
    """Krea 2 (Raw or Turbo): its own DiT, Qwen3-VL 4B encoder and Qwen-Image VAE, run by krea_engine."""
    return item.get('family','').startswith('krea-2')

def krea_style_model(item):
    """The model a Krea 2 style reference job runs on. The style LoRA (ostris/krea2_turbo_style_reference) is trained
    for Turbo; on Raw (52 steps, CFG 4.5) its pictures came out smeared at CFG 4.5 and 2.5 (2026-10-31), so a Raw
    model hands the job to the official Turbo: an installed one in the same format first, else any installed one."""
    if item.get('family')!='krea-2':
        return item['id']
    turbos=[candidate for candidate in catalog() if candidate.get('family')=='krea-2-turbo' and candidate.get('repo')!='civitai'
            and candidate.get('source') not in ('civitai','library','trained')]
    installed=[candidate for candidate in turbos if is_installed(candidate['id'])]
    for pool in (installed,turbos):
        for candidate in sorted(pool,key=lambda candidate:candidate.get('format')!=item.get('format')):
            return candidate['id']
    return item['id']

def is_zimage(item):
    """Z-Image (Base or Turbo): its own DiT, Qwen3 4B encoder and Flux VAE, run by zimage_engine."""
    return item.get('family','').startswith('z-image')

def own_architecture(item):
    """Models with their own encoder, VAE and LoRAs (not Qwen-Image-2.1)."""
    return is_krea(item) or is_zimage(item) or is_flux3(item) or is_moss(item)

def required(model_id,encoder='auto',tool_id=None,vae='auto',loras=(),images=0,krea_reference_mode='identity'):
    item=entry(model_id)
    if item['kind']!='image':
        raise ValueError('Select an image model.')
    if encoder not in ('auto',*QWEN_ENCODERS,*KREA_ENCODERS,*ZIMAGE_ENCODERS,*FLUX3_ENCODERS,*MOSS_ENCODERS):
        raise ValueError('Unknown text encoder.')
    vae=resolve_vae(item,vae)
    if is_moss(item):
        if tool_id:raise ValueError('This image tool needs Qwen-Image. Remove the tool to use MOSS Image.')
        if images>1:raise ValueError('MOSS Image redraws one input image (image to image). Remove the extra images.')
        speed=(item.get('generation_defaults') or {}).get('speed_lora')  # a Turbo entry built from a speed LoRA
        ids=[model_id,encoder if encoder in MOSS_ENCODERS else item.get('text_encoder',MOSS_ENCODERS[0]),vae,*([speed['id']] if speed else [])]
    elif is_flux3(item):
        if tool_id:raise ValueError('This image tool needs Qwen-Image. Remove the tool to use FLUX.3.')
        if images>10:raise ValueError('FLUX.3 supports up to 10 reference images.')
        ids=[model_id,item.get('text_encoder',FLUX3_ENCODERS[0]),vae,'flux3-prompt']
    elif is_krea(item):
        # Krea 2 tools are edit LoRAs on the Krea 2 edit nodes (krea_edit); Qwen-Image-2.1 tool LoRAs do not load on Krea 2.
        if tool_id and not image_tool(tool_id).get('krea_edit'):
            raise ValueError(f"{image_tool(tool_id)['title']} is a Qwen-Image-2.1 tool. Krea 2 models cannot use it: choose a Qwen-Image-2.1 model or remove the tool.")
        if images>3:
            raise ValueError('Krea 2 uses input images as style references: add at most 3 images.')
        # A Qwen encoder chosen for Qwen models does not fit Krea 2; it always uses Qwen3-VL 4B.
        ids=[model_id,encoder if encoder in KREA_ENCODERS else item.get('text_encoder',KREA_ENCODERS[0]),vae]
    elif is_zimage(item):
        if tool_id:
            raise ValueError(f"{image_tool(tool_id)['title']} is a Qwen-Image-2.1 tool. Z-Image models cannot use it: choose a Qwen-Image-2.1 model or remove the tool.")
        if images>1:
            raise ValueError('Z-Image redraws one input image (it has no edit model): add only 1 image.')
        ids=[model_id,item.get('text_encoder',ZIMAGE_ENCODERS[0]),vae]
    else:
        # The official ComfyUI workflows pair every Qwen-Image-2.1 model with the INT8 encoder. The BF16 encoder (16.3 GB)
        # next to a BF16 or FP8 model leaves no room on 32 GB: the two swapped in and out of VRAM on every new prompt.
        default_encoder='encoder-int8'
        ids=[model_id,encoder if encoder in QWEN_ENCODERS else default_encoder,vae]
    if tool_id:
        tool=image_tool(tool_id)
        if item.get('family','qwen-image-2.1') not in tool['families']:
            if tool.get('krea_edit'):
                raise ValueError(f"{tool['title']} needs a {' or '.join('Krea 2 Turbo' if f.endswith('turbo') else 'Krea 2 Raw' for f in tool['families'])} model.")
            raise ValueError(f"{tool['title']} needs a {' or '.join('Turbo' if f.endswith('turbo') else 'standard' for f in tool['families'])} Qwen-Image-2.1 model.")
        ids.append(tool['lora'])
        speed=tool_speed_lora(tool,item)
        if speed:ids.append(speed)
    for lora_id in loras:
        lora=entry(lora_id)
        if lora['kind']!='image-lora':
            raise ValueError('Choose a LoRA for the LoRA list.')
        # A LoRA without a family list is a Qwen-Image-2.1 tool LoRA; Krea 2 needs one made for Krea 2.
        if item.get('family','qwen-image-2.1') not in lora.get('families',[] if own_architecture(item) else [item.get('family')]):
            raise ValueError(f"{lora['title']} does not work with {item['title']}.")
        ids.append(lora_id)
    if is_krea(item) and images and not tool_id:
        if krea_reference_mode not in KREA_REFERENCE_MODES:
            raise ValueError('Choose identity or style for Krea 2 input images.')
        # identity: conradlocke/krea2-identity-edit keeps the person; style: the official style reference workflow.
        ids.append(KREA_IDENTITY_LORA if krea_reference_mode=='identity' else KREA_STYLE_LORA)
    return list(dict.fromkeys(ids))

def tool_speed_lora(tool,item):
    """The few-step LoRA a tool's author pairs with this model family (BFS Qwen swaps: Pruna 8-step on Standard), or None."""
    sampling=tool.get('sampling') or {}
    families=sampling.get('families')
    return sampling.get('speed_lora') if families is None or item.get('family','qwen-image-2.1') in families else None

def resolve_vae(item,vae='auto'):
    """'auto' is the model's own VAE when its page names one, else the standard Qwen-Image-2.1 VAE. The texture-fix
    VAE (the same latent space, smoother textures) is used when it is chosen or when the model's page names it.
    Krea 2 and Z-Image have their own latent spaces: a VAE made for another architecture changes to the model's automatic VAE."""
    family=item.get('family','qwen-image-2.1')
    if vae!='auto' and family not in entry(vae).get('families',[] if own_architecture(item) else [family]):
        vae='auto'
    if vae=='auto':
        vae=item.get('recommended_vae') or ('krea2-vae' if is_krea(item) else 'zimage-vae' if is_zimage(item) else 'moss-vae-small' if is_moss(item) else 'vae')
    if entry(vae)['kind']!='vae':
        raise ValueError('Unknown VAE.')
    return vae

def required_image(request):
    """All files for an image request dict: model, encoder, VAE, an optional tool LoRA and the local prompt rewriter."""
    ids=required(request['model_id'],request.get('text_encoder','auto'),request.get('tool_id'),request.get('vae_id','auto'),
                 [lora['id'] for lora in request.get('loras') or []],len(request.get('images') or []),
                 request.get('krea_reference_mode') or 'identity')
    if request.get('enhance') and request.get('execution')!='runpod':
        from .prompt_enhancer import local_model
        item=entry(request['model_id'])
        rewriter=local_model(request.get('images') or [],item.get('family','qwen-image-2.1'),is_zimage(item))
        if rewriter:ids.append(rewriter)
    return ids

LTX_FAMILIES=('ltx25','ltx25-msr')


def is_ltx_video(item):
    """LTX 2.5 transformers run text and image to video without the MSR LoRA."""
    return item.get('family') in LTX_FAMILIES and item['kind'] in ('video','multi-reference')


def video_modes(item):
    if is_ltx_video(item):
        return item.get('modes') or ['text','image']
    return item.get('modes') or []


def required_video(request):
    if getattr(request,'workflow','create') == 'orbit':
        from .orbit import validate
        validate(request)
    item=entry(request.model_id)
    ltx=is_ltx_video(item)
    if item['kind']!='video' and not ltx and not (item.get('family')=='minimax-h3-ref2va' and item.get('modes')):
        raise ValueError('Select a video model.')
    if request.mode not in video_modes(item):
        raise ValueError('Choose MiniMax H3 or LTX 2.5 for image-to-video. FastH3 V2 is distilled for text-to-video.')
    if request.mode=='image' and not request.first_frame:
        raise ValueError('Add a first frame for image-to-video.')
    if request.mode=='text' and (request.first_frame or request.last_frame):
        raise ValueError('Choose image-to-video to use input images.')
    if not 0.25 <= request.width/request.height <= 4:
        raise ValueError('Video models support output aspect ratios from 1:4 to 4:1.')
    from .long_create import longest_pass
    if request.frames>longest_pass(item):
        # Longer than one pass: each later part starts from a frame, so the model must make image to video.
        if getattr(request,'workflow','create')!='create' or 'image' not in video_modes(item):
            raise ValueError(f"{item['title']} makes up to {longest_pass(item)/24:.1f} seconds. Choose MiniMax H3 or LTX 2.5 for a longer video.")
    if ltx:
        from .ltx_settings import check_ltx_video, ltx_video_two_pass
        check_ltx_video(request)
        # The MSR LoRA belongs to Reference images only. Text and image to video
        # use the official two-pass LTX 2.5 workflow with the 2x latent upscaler.
        ids=[item['id'],*[name for name in item['dependencies'] if name!='ltx25-msr-v2']]
        if ltx_video_two_pass(request):
            ids.append('ltx25-spatial-upscaler')
        return list(dict.fromkeys(ids+video_loras(item,request)+video_rewriters(request)))
    if request.frames%17!=5:
        raise ValueError('Choose a supported video duration.')
    if request.width>1344 or request.height>1344 or request.width*request.height>1344*768:
        raise ValueError('The video size must not exceed 1344 × 768 pixels.')
    ids=[item['id'],*item['dependencies']]
    from .video_sampling import video_sampling
    profile=video_sampling(item,request.quality,request.steps)
    if profile.get('lora_id'):
        ids.append(profile['lora_id'])
    return ids+video_loras(item,request)+video_rewriters(request)


def video_rewriters(request):
    """Enhance prompt on a video job runs on this computer: the video enhancer chosen in Settings > Prompts (Gemma 4 by
    default), with its vision files when the job has pictures."""
    if not getattr(request,'enhance',False) or getattr(request,'execution','local')=='runpod':
        return []
    from .prompt_enhancer import video_models
    model,vision=video_models()
    pictures=any(getattr(request,name,None) for name in ('first_frame','last_frame','reference_images','source_video','images'))
    return list(dict.fromkeys([model]+([vision] if pictures else [])))


def video_loras(item,request):
    ids=[]
    for choice in getattr(request,'loras',None) or []:
        lora=entry(choice.id if hasattr(choice,'id') else choice['id'])
        if lora['kind']!='video-lora' or item.get('family') not in lora.get('families',[]):
            raise ValueError(f"{lora['title']} does not work with {item['title']}.")
        ids.append(lora['id'])
    return ids


def required_reference(request):
    item=entry(request.model_id)
    if request.workflow=='animate':
        # Motion transfer (Wan Animate 2): the character of the first picture does the motion of the source video.
        if item['kind']!='reference-video' or item['family'] not in ('wan-animate2','scail2'):
            raise ValueError('Choose a Wan Animate 2 or SCAIL-2 model for Motion transfer.')
        if not request.reference_images:
            raise ValueError('Add a picture of the character for Motion transfer.')
        if request.width*request.height>1344*768:
            raise ValueError('The video size must not exceed 1344 × 768 pixels.')
        if item['family']=='scail2' and (request.width%32 or request.height%32):
            raise ValueError('For SCAIL-2 the width and height must be multiples of 32.')
        from .reference_sampling import reference_sampling, profile_loras
        profile=reference_sampling(item,request.quality,request.steps)
        return [item['id'],*item['dependencies'],*(lora for lora,_ in profile_loras(profile))]
    if request.workflow=='edit':
        # Video editing (Bernini-R): the source video changed as the prompt says, with optional reference pictures.
        if item['kind']!='reference-video' or item['family']!='bernini-r':
            raise ValueError('Choose a Bernini-R model to edit a video.')
        if not request.prompt.strip():
            raise ValueError('Describe the edit.')
        if len(request.reference_images)>8:
            raise ValueError('Use at most 8 reference pictures.')
        pictures=len(request.reference_images)
        if request.edit_type in ('reference','insert') and not pictures:
            raise ValueError('Add at least one picture for this edit.')
        if request.edit_type=='propagate' and pictures!=1:
            raise ValueError('Add one picture: the first frame of the video after the edit.')
        if request.edit_type in ('general','style','action') and pictures:
            raise ValueError('This edit takes no pictures.')
        if request.width%16 or request.height%16:
            raise ValueError('For Bernini-R the width and height must be multiples of 16.')
        if request.width*request.height>1344*768:
            raise ValueError('The video size must not exceed 1344 × 768 pixels.')
        from .reference_sampling import reference_sampling, profile_loras
        profile=reference_sampling(item,request.quality,request.steps)
        return list(dict.fromkeys([item['id'],*item['dependencies'],*(lora for lora,_ in profile_loras(profile))]))
    if item['kind']!='reference-video' or item['family']!='minimax-h3-ref2va':
        raise ValueError('Choose a MiniMax H3 Ref2VA model for this workflow.')
    if request.workflow=='faceswap' and not request.reference_images:
        raise ValueError('Add at least one reference image for subject replacement.')
    if request.workflow=='crossview' and request.reference_images and not request.replace_subjects_first:
        raise ValueError('Enable Replace subjects first to use identity images in Camera view.')
    if request.workflow=='crossview' and request.replace_subjects_first and not request.reference_images:
        raise ValueError('Add reference images for Replace subjects first.')
    if request.width*request.height>1344*768:
        raise ValueError('The video size must not exceed 1344 × 768 pixels.')
    if not 0.25 <= request.width/request.height <= 4:
        raise ValueError('MiniMax H3 supports output aspect ratios from 1:4 to 4:1.')
    ids=[item['id'],*item['dependencies']]
    if request.workflow=='faceswap':
        ids.append('h3-ref-charswap' if getattr(request,'replace_mode','face')=='character' else 'h3-ref-faceswap')
    if request.workflow=='crossview':
        ids.append('h3-ref-crossview')
        if request.replace_subjects_first:
            ids.append('h3-ref-faceswap')
        if not request.warp_video:
            ids.append('moge2-geometry')
    from .reference_sampling import reference_sampling
    profile = reference_sampling(item, request.quality, request.steps)
    if profile.get('lora_id'):
        ids.append(profile['lora_id'])
    return ids+video_loras(item,request)+video_rewriters(request)


def required_upscale(request):
    item=entry(request.model_id)
    if item['kind']!='upscale' or item['family'] not in ('seedvr2','flashvsr','swiftvr'):
        raise ValueError('Choose a video upscaling model.')
    if item['family']=='seedvr2' and request.temporal_overlap>=request.chunk_size:
        raise ValueError('Temporal overlap must be smaller than the chunk size.')
    if item['family']=='seedvr2' and request.temporal_overlap>=request.batch_size:
        raise ValueError('Temporal overlap must be smaller than the frame batch size.')
    if item['family']=='seedvr2' and request.batch_size>request.chunk_size:
        raise ValueError('Frame batch size must not exceed the chunk size.')
    dependencies=list(item['dependencies'])
    if item['family']=='flashvsr' and request.flash_decoder=='full':
        dependencies=[model for model in dependencies if model!='flashvsr-tcdecoder-fp16']+['flashvsr-wan-vae']
    return [item['id'],*dependencies]


def state():
    with lock:
        # Read each catalog, manifest and file once per response. Re-reading them
        # for every model and dependency delayed every model picker and held the
        # download progress lock for seconds on external drives.
        entries=catalog()
        manifest=installed_manifest()
        sizes={}
        def file_size(item, file):
            key=(item['directory'],file['path'])
            if key not in sizes:
                try:
                    info=local_path(item,file).stat()
                    sizes[key]=info.st_size if stat.S_ISREG(info.st_mode) else None
                except FileNotFoundError:
                    sizes[key]=None
            return sizes[key]
        installed_by_id={}
        for item in entries:
            saved=manifest.get(item['id'],{})
            installed_by_id[item['id']]=bool(saved.get('verified') and saved.get('revision')==item['revision'] and
                all(file_size(item,file)==file['bytes'] for file in item['files']))
        items=[]
        from .orbit import LORA_ID, profile as orbit_profile
        orbit_lora=next((item for item in entries if item['id']==LORA_ID),None)
        for item in entries:
            installed=installed_by_id[item['id']]
            disk_bytes=sum(file_size(item,file) or 0 for file in item.get('removal_files',item['files']))
            # A BF16, FP16 or FP32 Qwen-Image-2.1 model that runs from its INT8 ConvRot copy says so in its title (int8_copies).
            int8=int8_copies.info(item) if installed else None
            items.append({k:v for k,v in item.items() if k not in ('files','removal_files','directory','revision')}|{
                'title':f"{item['title']} · runs as {int8['label']}" if int8 and int8['status']=='ready' else item['title'],
                'int8':int8,
                'installed':installed,
                'orbit_profile':orbit_profile(item,orbit_lora) if orbit_lora else None,
                'disk_bytes':disk_bytes,
                'ready':installed and all(installed_by_id.get(d,False) for d in item['dependencies'])})
        return {'models':items,'tools':image_tools(),'transfer':dict(transfer),'free_bytes':shutil.disk_usage(DATA_DIR).free}

class DownloadCancelled(Exception): pass

def install(model_id, *, include_dependencies=True):
    from huggingface_hub import hf_hub_download, hf_hub_url, get_hf_file_metadata
    from huggingface_hub.errors import GatedRepoError
    from tqdm.auto import tqdm
    # A gated repo needs a token: the one saved in the app (Civitai > Hugging Face), then HF_TOKEN, then the token
    # of the Hugging Face CLI. It is never logged.
    from .hf_hub import hf_token
    token=hf_token()
    items=[entry(name) for name in ([model_id] if isinstance(model_id,str) else model_id)]
    if any(item.get('kind')=='enhancer' for item in items):
        raise ValueError('Enhance prompt uses Qwen-Image PE on this computer. These old prompt model files are no longer downloaded.')
    queue=[]
    def add(model):
        if include_dependencies:
            for dep in model['dependencies']:
                add(entry(dep))
        if model['id'] not in [m['id'] for m in queue] and not is_installed(model['id']):
            queue.append(model)
    for item in items:
        add(item)
    total=sum(m['bytes'] for m in queue)
    completed=0
    try:
        # Check access before downloading any of the accompanying large files.
        for model in queue:
            if model['repo'] == 'Lightricks/LTX-2.5':
                if cancel_event.is_set(): raise DownloadCancelled()
                with lock:
                    transfer.update(model_id=model['id'], title=model['title'], stage='checking_access')
                get_hf_file_metadata(hf_hub_url(model['repo'], model['files'][0]['path'], revision=model['revision']), token=token)
        targets={(model['id'],file['path']):download_target(model,file) for model in queue for file in model['files']}
        library=sum(file['bytes'] for model in queue for file in model['files'] if targets[model['id'],file['path']]!=store_path(model,file))
        if shutil.disk_usage(DATA_DIR).free<total-library+2*1024**3:
            raise RuntimeError('Not enough free space on the model drive.')
        for model in queue:
            if cancel_event.is_set(): raise DownloadCancelled()
            with lock:
                transfer.update(model_id=model['id'],title=model['title'],stage='downloading',total_bytes=total,completed_bytes=completed)
            model_done=0
            for file in model['files']:
                if cancel_event.is_set(): raise DownloadCancelled()
                base=completed+model_done
                class Progress(tqdm):
                    def update(self,n=1):
                        if cancel_event.is_set(): raise DownloadCancelled()
                        result=super().update(n)
                        with lock:
                            transfer.update(completed_bytes=min(total,base+int(self.n)),file=file['path'])
                        return result
                target=targets[model['id'],file['path']]
                if model.get('source')=='civitai':
                    from .civitai import _download
                    def report(done,size,stage,base=base):
                        if cancel_event.is_set(): raise DownloadCancelled()
                        with lock:
                            transfer.update(completed_bytes=min(total,base+done),stage=stage,file=file['path'])
                    _download(model['civitai']['download_url'],target,file['bytes'],file.get('sha256') or '',report)
                    model_done+=file['bytes']
                    continue
                invalid=target.with_name(target.name+'.verification-failed')
                staging=model_library.staging_dir(model) if target!=store_path(model,file) else MODELS_DIR/model['directory']
                path=hf_hub_download(model['repo'],file['path'],revision=model['revision'],local_dir=staging,tqdm_class=Progress,force_download=invalid.exists(),token=token)
                with lock:
                    transfer.update(stage='verifying',file=file['path'])
                if Path(path).stat().st_size!=file['bytes']:
                    invalid.write_text('Incomplete file; force a fresh download on retry.',encoding='utf-8')
                    raise RuntimeError('Incomplete model file. Retry the download.')
                if file.get('sha256'):
                    digest=hashlib.sha256()
                    with open(path,'rb') as handle:
                        while chunk:=handle.read(8*1024*1024):
                            if cancel_event.is_set(): raise DownloadCancelled()
                            digest.update(chunk)
                    if digest.hexdigest()!=file['sha256']:
                        invalid.write_text('Checksum mismatch; force a fresh download on retry.',encoding='utf-8')
                        raise RuntimeError('Model checksum verification failed. Retry to replace the incomplete file.')
                invalid.unlink(missing_ok=True)
                model_library.settle(path,target)
                model_done+=file['bytes']
                with lock:
                    transfer.update(stage='downloading',completed_bytes=completed+model_done)
            completed+=model['bytes']
            with lock:
                saved=installed_manifest()
                saved[model['id']]={'revision':model['revision'],'verified':True}
                write_json(INSTALL_PATH,saved)
        with lock:
            transfer.update(status='succeeded',stage='complete',completed_bytes=total)
    except DownloadCancelled:
        with lock:
            transfer.update(status='cancelled',message='Download cancelled. Run it again to resume.')
    except GatedRepoError:
        with lock:
            transfer.update(status='failed',message=(
                f'Access to {model["repo"]} is restricted. Open '
                f'https://huggingface.co/{model["repo"]} and accept the model terms '
                'with the Hugging Face account used on this computer, then retry.'
            ) if token else (
                f'{model["repo"]} needs a Hugging Face token, and this computer has none. '
                'Open Civitai, choose Hugging Face, add a token, then retry.'
            ))
    except Exception as exc:
        with lock:
            transfer.update(status='failed',message=str(exc))

def _download_running_locked():
    return transfer.get('status')=='running' or (active_download is not None and not active_download['done'].is_set())


def _begin_download_locked(ids, *, owner=None, include_dependencies=True):
    """Caller holds lock; retain each result even if the next download starts."""
    global active_download
    task={'ids':list(ids),'owner':owner,'done':threading.Event(),'result':None}
    active_download=task
    transfer.clear()
    transfer.update(status='running',requested_id=ids[0],model_id=ids[0],stage='preparing',completed_bytes=0,total_bytes=0)
    cancel_event.clear()
    def run():
        try:
            install(ids,include_dependencies=include_dependencies)
        except Exception as exc:
            with lock:
                transfer.update(status='failed',message=str(exc))
        finally:
            with lock:
                task['result']=dict(transfer)
                task['done'].set()
    threading.Thread(target=run,daemon=True).start()
    return task


def ensure_installed(ids, *, owner, cancelled=lambda:False, progress=lambda state:None):
    """Download an exact validated dependency set before a queued job starts.

    Manual and automatic transfers share the same lock/cache. A cancelled job
    stops only its own download; another job can resume the cached partial file.
    """
    ids=list(dict.fromkeys(ids))
    while True:
        if cancelled():
            raise DownloadCancelled('Download cancelled.')
        with lock:
            missing=[name for name in ids if not is_installed(name)]
            if not missing:
                return
            if _download_running_locked():
                task=active_download
            else:
                task=_begin_download_locked(missing,owner=owner,include_dependencies=False)
        if task is None:
            progress({'stage':'waiting_for_download','message':'Waiting for the current model download'})
            time.sleep(.2)
            continue
        while not task['done'].is_set():
            if cancelled():
                with lock:
                    if active_download is task and task['owner']==owner:
                        cancel_event.set()
                raise DownloadCancelled('Download cancelled.')
            with lock:
                current=dict(transfer) if active_download is task else dict(task['result'] or {})
            if task['owner']==owner or set(task['ids']).intersection(ids):
                progress(current)
            else:
                progress({'stage':'waiting_for_download','message':'Waiting for the current model download'})
            task['done'].wait(.2)
        result=task['result']
        relevant=task['owner']==owner or (task['owner'] is None and bool(set(task['ids']).intersection(ids)))
        if relevant and result['status']=='cancelled':
            raise DownloadCancelled('Model download cancelled. Retry this job to resume.')
        if relevant and result['status']=='failed':
            raise RuntimeError(result.get('message','Model download failed. Retry this job to resume.'))
        if task['owner']==owner and any(not is_installed(name) for name in ids):
            raise RuntimeError('A required model file could not be verified. Retry this job to resume.')


def start_download(model_id):
    if entry(model_id).get('kind')=='enhancer':
        raise ValueError('Enhance prompt uses Qwen-Image PE on this computer. These old prompt model files are no longer downloaded.')
    entry(model_id)
    with lock:
        if _download_running_locked():
            raise ValueError('A model is already downloading.')
        _begin_download_locked([model_id])
    return {'ok':True}

def remove(model_id):
    item=entry(model_id)
    with lock:
        if _download_running_locked():
            raise ValueError('Wait for the download to finish before removing a model.')
        # Only the pinned, allowlisted files can be removed. Generated images never live here.
        for file in item.get('removal_files',item['files']):
            model_library.remove(item,file)
            path=store_path(item,file)
            if path.is_file():
                path.unlink()
        saved=installed_manifest()
        saved.pop(model_id,None)
        write_json(INSTALL_PATH,saved)
        if item.get('source') in ('civitai','trained','library'):
            from .civitai import unregister
            unregister(model_id)
        if item.get('source')=='library':
            model_library.dismiss(model_id)  # the user's own file stays in the library
        int8_copies.remove(model_id)  # the INT8 copy the app made from this model
    return {'ok':True}
