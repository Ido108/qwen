"""duet (design 8.4.1, music only): which lead sings each line when there is more than one lead singer. Scribe runs
once more on the full mix with diarize on; each lead line goes to the speaker holding most of its words. The split
is trusted only when every singer holds at least 20% of the sung words and it agrees with the listening pass genders
on at least 70% of the lead lines; otherwise the singers come from those genders alone (method 'listen', "Check this").

Output analysis/singers.json; files.speakers_with_singers() puts the singers into the song lines of speakers.json."""
from __future__ import annotations
import re
from collections import Counter
from pathlib import Path
from ..analysis import scribe
from ..analysis.files import audio_kind, file_hash, folder, read, read_input, write
from .base import Ctx

MIN_SHARE = 0.2
MIN_AGREEMENT = 0.7
GENDER_CONFIDENCE = 0.7
SINGER_HINT = re.compile(r'sing|vocal|זמר', re.I)
DUET_WORDS = re.compile(r'\bduet\b|דואט|two singers|שני זמרים|שתי זמרות', re.I)
LEAD = ('lead', 'both')


def named_singers(inp) -> int:
    """Singers the brief or the references name: references whose role hint is a singer, or 2 for a duet in words."""
    count = sum(1 for r in inp.references if SINGER_HINT.search(r.role_hint or ''))
    return max(count, 2 if DUET_WORDS.search(inp.brief or '') else 0)


def gender_switch(song_lines: list[dict], heard: dict[int, dict]) -> bool:
    """Two lead lines in a row with different singer genders, both above 0.7 confidence."""
    previous = None
    for n, line in enumerate(song_lines, start=1):
        if line['voice'] not in LEAD:
            continue
        item = heard.get(n)
        gender = item['singer_gender'] if item and item['confidence'] > GENDER_CONFIDENCE and \
            item['singer_gender'] != 'unknown' else None
        if gender and previous and gender != previous:
            return True
        previous = gender or previous
    return False


class Duet:
    name = 'duet'
    code_version = 3
    needs = ('voice_traits',)

    def applies(self, p) -> bool:
        inp = read_input(p)
        if inp.audio is None or audio_kind(p, inp) != 'music':
            return False
        listen = read(p, 'analysis/song_listen.json') or {}
        speakers = read(p, 'analysis/speakers.json') or {}
        heard = {item['line']: item for item in listen.get('lines', [])}
        return named_singers(inp) >= 2 or (listen.get('lead_singers') or 0) >= 2 or \
            gender_switch(speakers.get('song_lines', []), heard)

    def inputs(self, p) -> dict:
        inp = read_input(p)
        return {'speakers': file_hash(p, 'analysis/speakers.json'), 'listen': file_hash(p, 'analysis/song_listen.json'),
                'source': file_hash(p, 'audio/source.wav'), 'singers': named_singers(inp)}

    def run(self, p, ctx: Ctx) -> dict[str, Path]:
        root, inp = folder(p), read_input(p)
        key = scribe.elevenlabs_key()
        listen = read(p, 'analysis/song_listen.json') or {}
        song_lines = read(p, 'analysis/speakers.json')['song_lines']
        heard = {item['line']: item for item in listen.get('lines', [])}
        count = max(named_singers(inp), listen.get('lead_singers') or 0)
        answer = scribe.transcribe(root / 'audio' / 'source.wav', 'song', diarize=True,
                                   num_speakers=count if count >= 2 else None, key=key)
        words = [w for w in answer['words'] if w['type'] == 'word' and w.get('speaker') is not None]
        ids: dict[str, str] = {}
        for w in words:
            ids.setdefault(w['speaker'], f'S{len(ids) + 1}')
        assigned: dict[int, str | None] = {}
        sung = Counter()
        for n, line in enumerate(song_lines, start=1):
            if line['voice'] not in LEAD:
                continue
            inside = [ids[w['speaker']] for w in words if line['start'] - 0.1 <= (w['start'] + w['end']) / 2 <= line['end'] + 0.1]
            assigned[n] = Counter(inside).most_common(1)[0][0] if inside else None
            sung.update(inside)
        total = sum(sung.values())
        shares = {sid: sung[sid] / total for sid in ids.values()} if total else {}
        genders = {}
        for sid in ids.values():
            votes = Counter(heard[n]['singer_gender'] for n, s in assigned.items() if s == sid and n in heard and
                            heard[n]['singer_gender'] != 'unknown')
            genders[sid] = votes.most_common(1)[0][0] if votes else 'unknown'
        known = [n for n in assigned if n in heard and heard[n]['singer_gender'] != 'unknown']
        agreement = (sum(1 for n in known if assigned[n] and genders[assigned[n]] == heard[n]['singer_gender'])
                     / len(known)) if known else 0.0
        trusted = len([s for s in shares.values() if s >= MIN_SHARE]) >= 2 and agreement >= MIN_AGREEMENT
        if trusted:
            method, lines = 'scribe', [{'line': n, 'singer': s} for n, s in sorted(assigned.items())]
            singers = [{'id': sid, 'gender': genders[sid], 'share': round(shares.get(sid, 0.0), 3)}
                       for sid in ids.values()]
        else:
            order: dict[str, str] = {}
            lines = []
            for n in sorted(assigned):
                item = heard.get(n)
                gender = item['singer_gender'] if item and item['singer_gender'] != 'unknown' else None
                if gender:
                    order.setdefault(gender, f'S{len(order) + 1}')
                lines.append({'line': n, 'singer': order.get(gender) if gender else None})
            method = 'listen'
            singers = [{'id': sid, 'gender': gender, 'share': None} for gender, sid in order.items()]
            if named_singers(inp) >= 2 and len(order) < 2:
                # The brief asks for two singers but one voice is heard: they trade the lead lines two by two.
                gender = next(iter(order), 'unknown')
                lines = [{'line': n, 'singer': 'S1' if k // 2 % 2 == 0 else 'S2'} for k, n in enumerate(sorted(assigned))]
                method = 'alternate'
                singers = [{'id': 'S1', 'gender': gender, 'share': None}, {'id': 'S2', 'gender': gender, 'share': None}]
            ctx.log({'type': 'note', 'step': self.name, 'message': 'The singer split did not pass its checks; the '
                     'singers come from the voices the model heard.'})
        doc = {'method': method, 'check': not trusted, 'agreement': round(agreement, 3), 'singers': singers,
               'lines': lines}
        return {'analysis/singers.json': write(p, 'analysis/singers.json', doc)}


STEP = Duet()
