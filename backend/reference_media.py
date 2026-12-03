"""Bounded 24-fps media decoding for MiniMax H3 reference conditioning."""
from __future__ import annotations

from pathlib import Path
import math
import time


# Slot i of a read takes the first source frame whose middle is at or after the middle of the slot. For a 24 fps
# source read at 24 fps the two middles are the same number, and float rounding gave the slot that frame or the one
# after it: a 141-frame part of a 24 fps upload was read with 46 repeated and 47 skipped frames, and the overlap
# frames of two neighbouring parts were not the same frames (2026-12-03). A frame whose middle is up to this long
# before the middle of the slot fills the slot. 1 ms also covers files that keep frame times in whole milliseconds
# (mkv, webm), where a 24 fps frame sits up to 0.33 ms early.
SLOT_TOLERANCE = 1e-3


def frame_clock(stream) -> tuple[float, float]:
    """(frames per second, time of the first frame) of a video stream, as slots_filled needs them."""
    rate=float(stream.average_rate) if stream.average_rate else 24.0
    if rate<=0 or rate>1000:
        rate=24.0
    origin=float(stream.start_time*stream.time_base) if stream.start_time is not None and stream.time_base else 0.0
    return rate,origin


def slots_filled(seconds: float, rate: float, start_seconds: float, slot_seconds: float) -> int:
    """How many slots of a read are filled once the source frame at seconds (counted from the first frame of a
    stream of rate frames per second) is decoded. The read starts at start_seconds and each slot is slot_seconds
    long. read_frames and long_faceswap.source_cuts place every frame with this one rule, so a frame index is the
    same source frame in the plan of a long video and in the parts read for it."""
    return math.floor((seconds+0.5/rate+SLOT_TOLERANCE-start_seconds)/slot_seconds+0.5)


def _seek(media, stream, start_seconds: float) -> float:
    """Seek to the preceding keyframe and retain a small decode margin."""
    seek_seconds = max(0.0, start_seconds - 0.5)
    if seek_seconds and stream.time_base:
        timestamp = (stream.start_time or 0) + int(seek_seconds / float(stream.time_base))
        media.seek(timestamp, stream=stream, backward=True)
    return seek_seconds


def read_frames(path: Path, max_frames: int, max_edge: int = 1024,
                start_seconds: float = 0, end_seconds: float | None = None,
                progress=lambda done, total: None):
    import av
    import numpy as np
    import torch

    with av.open(str(path)) as media:
        stream=next((s for s in media.streams if s.type=='video'),None)
        if stream is None:
            raise ValueError('The source file has no video stream.')
        rate,origin=frame_clock(stream)
        seek_time=_seek(media,stream,start_seconds)
        end_seconds=end_seconds if end_seconds is not None else start_seconds+max_frames/24
        slot=(end_seconds-start_seconds)/max_frames
        frames=[]
        last_report=0.0
        previous_time=-1.0
        for index,frame in enumerate(media.decode(stream)):
            seconds=(frame.time-origin) if frame.time is not None else seek_time+index/rate
            if seconds<previous_time:
                seconds=previous_time+1/rate
            previous_time=seconds
            filled=slots_filled(seconds,rate,start_seconds,slot)
            if filled<=len(frames):
                continue
            if seconds>end_seconds+0.5/rate:
                break
            # Resize in libswscale before allocating RGB pixels. The old path
            # expanded every 4K frame to PIL RGB and only then reduced it.
            scale=min(1.0,max_edge/max(frame.width,frame.height))
            width,height=max(1,round(frame.width*scale)),max(1,round(frame.height*scale))
            array=frame.reformat(width=width,height=height,format='rgb24',interpolation='LANCZOS').to_ndarray()
            while len(frames)<min(filled,max_frames):
                frames.append(array)
            now=time.monotonic()
            if now-last_report>=0.5 or len(frames)==max_frames:
                progress(len(frames),max_frames)
                last_report=now
            if len(frames)>=max_frames:
                break
        if not frames:
            raise ValueError('The selected video segment has no readable frames.')
        while len(frames)<max_frames:
            frames.append(frames[-1])
        progress(max_frames,max_frames)
        result=np.stack(frames).astype(np.float32)
        result/=255.0
        return torch.from_numpy(result)


def read_audio(path: Path, max_seconds: float, start_seconds: float = 0,
               end_seconds: float | None = None):
    import av
    import numpy as np
    import torch

    with av.open(str(path)) as media:
        stream=next((s for s in media.streams if s.type=='audio'),None)
        if stream is None:
            return None
        seek_time=_seek(media,stream,start_seconds)
        origin=float(stream.start_time*stream.time_base) if stream.start_time is not None and stream.time_base else 0.0
        end_seconds=end_seconds if end_seconds is not None else start_seconds+max_seconds
        # A one-channel file is resampled as one channel and that channel goes to both sides: the resampler's own
        # mono to stereo mix puts it at 0.707 of its level in each side, 3 dB quieter than the file.
        mono=stream.channels==1
        resampler=av.AudioResampler(format='fltp',layout='mono' if mono else 'stereo',rate=32000)
        chunks=[]
        length=0
        target=round(max_seconds*32000)
        source_target=round((end_seconds-start_seconds)*32000)
        for index,frame in enumerate(media.decode(stream)):
            frame_time=(frame.time-origin) if frame.time is not None else seek_time+index*frame.samples/frame.sample_rate
            for converted in resampler.resample(frame):
                chunk=np.asarray(converted.to_ndarray(),dtype=np.float32)
                if chunk.ndim==1:
                    chunk=chunk[None,:]
                if chunk.shape[0]==1:
                    chunk=np.repeat(chunk,2,axis=0)
                chunk_time=(converted.time-origin) if converted.time is not None else frame_time
                first=max(0,min(chunk.shape[-1],round((start_seconds-chunk_time)*32000)))
                last=max(first,min(chunk.shape[-1],round((end_seconds-chunk_time)*32000)))
                if last>first:
                    chunks.append(chunk[:,first:last])
                    length+=last-first
                if length>=source_target:
                    break
            if length>=source_target or frame_time>end_seconds+0.1:
                break
        if not chunks:
            return None
        waveform=np.concatenate(chunks,axis=-1)[:,:source_target]
        if waveform.shape[-1]<source_target:
            waveform=np.pad(waveform,((0,0),(0,source_target-waveform.shape[-1])))
        if source_target!=target:
            source_positions=np.arange(source_target,dtype=np.float64)
            output_positions=np.linspace(0,max(0,source_target-1),target)
            waveform=np.stack([np.interp(output_positions,source_positions,channel)
                               for channel in waveform]).astype(np.float32)
        return {'waveform':torch.from_numpy(waveform.copy()).unsqueeze(0),
                'sample_rate':32000}


def sound_match(made, given, bins=120):
    """How close the sound a model made is to the sound it was given: the correlation of their loudness over time
    (1 is the same curve). None when one of them has no curve to compare (silence)."""
    import torch

    def level(sound):
        wave = sound['waveform'].float().mean(dim=(0, 1))
        wave = wave[:wave.shape[0] // bins * bins].reshape(bins, -1)
        return wave.pow(2).mean(dim=1).sqrt()
    if min(made['waveform'].shape[-1], given['waveform'].shape[-1]) < bins:
        return None
    match = float(torch.corrcoef(torch.stack([level(made), level(given)]))[0, 1])
    return round(match, 3) if match == match else None
