import json
import unittest
from backend.director.plan import gridding
from backend.director.plan.playbooks import load
from backend.director.schemas import Beats, Section, SongLine, Speakers, Words
from tests.director_fakes import FIXTURES

# the algorithm tests keep the short-part grid they were written for (clip3); music_clip.md now asks for longer parts
MUSIC = {**load('music_clip').config['grid'], 'min_part': 2.6, 'split_over': 5.6, 'split_bars': [3, 2]}
SPEECH = load('podcast_interview').config['grid']


def clip3():
    data = json.loads((FIXTURES / 'clip3_timing.json').read_text(encoding='utf-8'))
    words = Words.model_validate({'duration': data['duration'], 'words': data['words']})
    beats = Beats(bpm=data['beats']['bpm'], phase=data['beats']['phase'], seconds=data['beats']['seconds'],
                  beat=60 / data['beats']['bpm'], bar=240 / data['beats']['bpm'])
    return data, words, beats


def invariants(test, parts, duration):
    for part, following in zip(parts, parts[1:]):
        test.assertEqual(following.first_frame, part.first_frame + part.keep)
        test.assertEqual(following.start, part.end)
    for part in parts:
        test.assertEqual(part.render % 17, 5)
        test.assertGreaterEqual(part.render - part.keep, 4)
        test.assertLessEqual(part.render, 362)
        test.assertGreaterEqual(part.keep, 22)
    test.assertEqual(sum(p.keep for p in parts), round(duration * 24))
    test.assertEqual(parts[0].first_frame, 0)


class SnapRenderTests(unittest.TestCase):
    def test_render_is_on_the_17n_plus_5_grid_with_4_spare_frames(self):
        self.assertEqual([gridding.snap_render(k) for k in (1, 18, 19, 138, 92, 93, 358, 359)],
                         [22, 22, 39, 158, 107, 107, 362, 379])

    def test_never_below_22(self):
        self.assertEqual(gridding.snap_render(1), 22)


class MusicGridTests(unittest.TestCase):
    def test_the_clip3_grid_is_reproduced_exactly(self):
        data, words, beats = clip3()
        parts = gridding.music_grid(words, beats, [], MUSIC)
        self.assertEqual(len(parts), 56)
        for part, want in zip(parts, data['grid']):
            self.assertEqual((part.start, part.first_frame, part.keep, part.render),
                             (want['start'], want['first_frame'], want['keep'], want['render']), part.index)
            self.assertEqual(part.kind == 'sung', want['singing'], part.index)
            self.assertAlmostEqual(part.sung_seconds, want['sung_seconds'], places=2)
        # every end matches; the last part ends at the exact duration (clip3 rounded it to 227.2)
        self.assertEqual([p.end for p in parts[:-1]], [g['end'] for g in data['grid'][:-1]])
        self.assertEqual(parts[-1].end, 227.199)
        self.assertEqual(sum(p.keep for p in parts), 5453)
        self.assertEqual(sum(p.render for p in parts), 6213)
        invariants(self, parts, data['duration'])

    def test_reasons_and_the_bar_split(self):
        _, words, beats = clip3()
        parts = gridding.music_grid(words, beats, [], MUSIC)
        self.assertEqual(parts[0].cut_reason, 'start')
        self.assertEqual(parts[1].cut_reason, 'bar')       # the 20.5 s intro is split into bars
        self.assertEqual(round(parts[0].end - parts[0].start, 3), 5.753)    # 3 bars
        self.assertTrue(all(p.end - p.start <= 5.76 for p in parts))
        self.assertTrue(all(p.end - p.start >= 2.6 - 1e-3 for p in parts[:-1]))

    def test_section_starts_are_forced_cuts(self):
        data, words, beats = clip3()
        sections = [Section(label='intro', start=0, end=20.7), Section(label='verse', start=20.7, end=50.7),
                    Section(label='chorus', start=50.7, end=77.6), Section(label='verse', start=77.6, end=227.199)]
        parts = gridding.music_grid(words, beats, sections, MUSIC)
        starts = {p.start: p for p in parts}
        for section in sections[1:]:
            near = [p for p in parts if abs(p.start - section.start) <= 0.6 and p.cut_reason == 'section']
            self.assertEqual(len(near), 1, section)
            self.assertLessEqual(near[0].start, section.start)    # snapped to the beat at or before it
        self.assertEqual(starts[0.0].section, 'intro')
        self.assertEqual(parts[-1].section, 'verse')
        invariants(self, parts, data['duration'])

    def test_two_close_section_starts_keep_the_later_one(self):
        _, words, beats = clip3()
        sections = [Section(label='intro', start=0, end=40), Section(label='verse', start=40, end=41.5),
                    Section(label='chorus', start=41.5, end=227.199)]
        parts = gridding.music_grid(words, beats, sections, MUSIC)
        forced = [p.start for p in parts if p.cut_reason == 'section']
        self.assertEqual(len(forced), 1)
        self.assertAlmostEqual(forced[0], 41.5, delta=0.6)

    def test_min_part_guard_never_drops_the_start(self):
        words = Words(duration=4.0, words=[{'i': 0, 'text': 'xx', 'start': 1.5, 'end': 1.8},
                                           {'i': 1, 'text': 'xx', 'start': 3.0, 'end': 3.4}])
        beats = Beats(bpm=120, phase=0.0, seconds=4.0, beat=0.5, bar=2.0)
        parts = gridding.music_grid(words, beats, [], MUSIC)
        self.assertEqual(len(parts), 1)
        self.assertEqual((parts[0].start, parts[0].end), (0.0, 4.0))

    def test_lines_and_voices_come_from_the_song_lines(self):
        _, words, beats = clip3()
        data = json.loads((FIXTURES / 'clip3_timing.json').read_text(encoding='utf-8'))
        grid = data['grid']
        song_lines = [SongLine(start=round(grid[v['index']]['first_frame'] / 24 + l['at'], 3),
                               end=round(grid[v['index']]['first_frame'] / 24 + l['at'] + l['dur'], 3),
                               voice=l['voice'], n_words=l['n_words'])
                      for v in data['voices'] for l in v['lines']]
        lines = gridding.timeline_lines(words, Speakers(song_lines=song_lines), True)
        self.assertEqual([l['id'] for l in lines[:3]], ['L0', 'L1', 'L2'])
        parts = gridding.music_grid(words, beats, [], MUSIC, lines)
        self.assertEqual(sum(len(p.lines) for p in parts), 90)
        self.assertEqual(sum(l.voice == 'lead' for p in parts for l in p.lines), 48)
        twelve = parts[12]
        self.assertEqual([l.voice for l in twelve.lines], [l['voice'] for l in data['voices'][12]['lines']])


class GuardTests(unittest.TestCase):
    def test_a_long_part_is_split_at_the_candidate_nearest_its_middle(self):
        spans = gridding._guard([(0.0, 20.0, 'start')], [4.0, 9.5, 12.0], 4)
        self.assertEqual(spans, [(0.0, 9.5, 'start'), (9.5, 20.0, 'candidate')])
        for a, b, _ in spans:
            self.assertLessEqual(gridding.snap_render(gridding.frames(a, b)[1]), 362)

    def test_a_part_under_22_frames_joins_the_previous_one(self):
        spans = gridding._guard([(0.0, 3.0, 'start'), (3.0, 3.5, 'line'), (3.5, 6.0, 'line')], [], 4)
        self.assertEqual(spans, [(0.0, 3.5, 'start'), (3.5, 6.0, 'line')])

    def test_a_first_part_under_22_frames_joins_the_next_one(self):
        spans = gridding._guard([(0.0, 0.5, 'start'), (0.5, 4.0, 'section')], [], 4)
        self.assertEqual(spans, [(0.0, 4.0, 'start')])


def two_speakers(duration=40.0):
    """Turns of S1 and S2 every 4 s with 0.5 s gaps."""
    turns, words, t, n = [], [], 0.5, 0
    while t + 3.5 <= duration:
        speaker = 'S1' if n % 2 == 0 else 'S2'
        first = len(words)
        for k in range(5):
            words.append({'i': len(words), 'text': 'xxx', 'start': round(t + k * 0.7, 3),
                          'end': round(t + k * 0.7 + 0.5, 3), 'speaker': 'speaker_0' if speaker == 'S1' else 'speaker_1'})
        turns.append({'id': f'T{n}', 'speaker': speaker, 'start': round(t, 3), 'end': round(t + 3.3, 3),
                      'words': [first, len(words) - 1], 'text': 'xxx xxx xxx xxx xxx'})
        t += 4.0
        n += 1
    speakers = Speakers.model_validate({
        'turns': turns,
        'speakers': [{'id': 'S1', 'labels': ['speaker_0']}, {'id': 'S2', 'labels': ['speaker_1']}],
        'cut_candidates': [{'t': round(turn['end'] + 0.35, 3), 'gap': 0.7, 'speaker_change': True}
                           for turn in turns[:-1]]})
    return Words(duration=duration, source='mix', words=words), speakers


class SpeechGridTests(unittest.TestCase):
    SETUPS = {'A': ['C1', 'C2'], 'C1': ['C1'], 'C2': ['C2'], 'R': ['C2']}
    CHARS = {'S1': 'C1', 'S2': 'C2'}

    def setUp(self):
        self.words, self.speakers = two_speakers()
        self.lines = gridding.timeline_lines(self.words, self.speakers, False)
        self.candidates = gridding.speech_candidates(self.speakers, self.lines)

    def normalize(self, shots, forced=()):
        return gridding.normalize_shots(shots, self.SETUPS, self.lines, self.candidates, list(forced), 40.0, SPEECH)

    def test_starts_snap_to_a_candidate_within_04_s_or_the_shot_is_dropped(self):
        shots = self.normalize([{'setup': 'A', 'start': 0}, {'setup': 'C2', 'start': 4.2},
                                {'setup': 'C1', 'start': 6.0}, {'setup': 'C1', 'start': 8.7}])
        self.assertEqual([(s['setup'], s['start']) for s in shots][:3], [('A', 0.0), ('C2', 4.15), ('C1', 8.5)])
        for shot in shots:
            self.assertTrue(shot['start'] == 0 or shot['start'] in self.candidates)

    def test_shots_stay_between_25_and_10_s(self):
        shots = self.normalize([{'setup': 'A', 'start': 0}, {'setup': 'C2', 'start': 4.15},
                                {'setup': 'C1', 'start': 5.0}])
        for shot in shots[:-1]:
            self.assertGreaterEqual(shot['end'] - shot['start'], 2.5)
            self.assertLessEqual(shot['end'] - shot['start'], 10.0)

    def test_never_the_same_setup_twice_in_a_row(self):
        shots = self.normalize([{'setup': 'C1', 'start': 0}, {'setup': 'C1', 'start': 8.15},
                                {'setup': 'C1', 'start': 16.15}, {'setup': 'C2', 'start': 24.15}])
        for a, b in zip(shots, shots[1:]):
            self.assertNotEqual(a['setup'], b['setup'])

    def test_section_starts_are_forced_shot_starts(self):
        shots = self.normalize([{'setup': 'A', 'start': 0}, {'setup': 'C2', 'start': 4.15}], forced=[20.1])
        self.assertIn(20.15, [s['start'] for s in shots])

    def test_parts_voice_over_and_merged_silent_shots(self):
        shots = [{'setup': 'A', 'start': 0.0, 'end': 4.15}, {'setup': 'R', 'start': 4.15, 'end': 8.15},
                 {'setup': 'C1', 'start': 8.15, 'end': 12.15}, {'setup': 'R', 'start': 12.15, 'end': 16.15},
                 {'setup': 'A', 'start': 16.15, 'end': 24.15}, {'setup': 'C2', 'start': 24.15, 'end': 32.15},
                 {'setup': 'A', 'start': 32.15, 'end': 40.0}]
        setups = {**self.SETUPS, 'R': ['C1']}
        parts, coverage = gridding.speech_grid(shots, setups, self.lines, self.words.words, self.CHARS, [], SPEECH,
                                               40.0)
        self.assertEqual(parts[1].kind, 'silent')                # R shows C1 while S2 speaks: voice-over
        self.assertTrue(coverage[1]['voice_over'])
        self.assertEqual(parts[2].kind, 'speech')
        self.assertEqual(coverage[2]['speaker_visible'], 'C1')
        invariants(self, parts, 40.0)

    def test_consecutive_silent_shots_merge_into_one_part_up_to_10_s(self):
        shots = [{'setup': 'R', 'start': 0.0, 'end': 4.15}, {'setup': 'A', 'start': 4.15, 'end': 8.15},
                 {'setup': 'C1', 'start': 8.15, 'end': 16.15},
                 {'setup': 'C1', 'start': 16.15, 'end': 24.15}, {'setup': 'C1', 'start': 24.15, 'end': 32.15},
                 {'setup': 'C1', 'start': 32.15, 'end': 40.0}]
        setups = {'A': [], 'R': [], 'C1': ['C1']}
        parts, coverage = gridding.speech_grid(shots, setups, self.lines, self.words.words, self.CHARS, [], SPEECH,
                                               40.0)
        self.assertEqual(len(coverage[0]['shots']), 2)
        self.assertEqual(parts[0].end, 8.15)

    def test_a_long_monologue_shot_is_split_until_every_part_renders(self):
        words, speakers = two_speakers(200.0)
        lines = gridding.timeline_lines(words, speakers, False)
        candidates = gridding.speech_candidates(speakers, lines)
        setups = {'A': ['C1', 'C2'], 'C1': ['C1'], 'C2': ['C2']}
        shots = gridding.normalize_shots([{'setup': 'A', 'start': 0}], setups, lines, candidates, [], 200.0, SPEECH)
        self.assertTrue(all(2.5 <= s['end'] - s['start'] <= 10.0 for s in shots))
        self.assertTrue(all(a['setup'] != b['setup'] for a, b in zip(shots, shots[1:])))
        parts, _ = gridding.speech_grid(shots, setups, lines, words.words, self.CHARS, [], SPEECH, 200.0)
        invariants(self, parts, 200.0)
        # no candidate at all: split at the middle
        shots = gridding.normalize_shots([{'setup': 'A', 'start': 0}], setups, [], [], [], 60.0, SPEECH)
        self.assertTrue(all(2.5 <= s['end'] - s['start'] <= 10.0 for s in shots))

    def test_the_fallback_plan(self):
        planned = gridding.fallback_shots(self.lines, self.SETUPS, self.CHARS, 40.0, SPEECH)
        self.assertEqual(planned[0], {'setup': 'A', 'start': 0.0})
        self.assertEqual(planned[4]['setup'], 'A')                   # back to the master every 4th shot
        self.assertIn('R', [s['setup'] for s in planned])            # a reaction cutaway about every 15 s
        self.assertEqual(planned[1]['setup'], 'C2')
        shots = self.normalize(planned)
        parts, _ = gridding.speech_grid(shots, self.SETUPS, self.lines, self.words.words, self.CHARS, [], SPEECH, 40.0)
        invariants(self, parts, 40.0)


if __name__ == '__main__':
    unittest.main()


class SongSingerTests(unittest.TestCase):
    def words(self):
        return Words.model_validate({'duration': 10.0, 'words': [
            {'i': 0, 'text': 'one', 'start': 1.0, 'end': 1.5, 'type': 'word'},
            {'i': 1, 'text': 'two', 'start': 4.0, 'end': 4.5, 'type': 'word'},
            {'i': 2, 'text': 'three', 'start': 7.0, 'end': 7.5, 'type': 'word'}]})

    def test_with_one_singer_every_lead_line_is_his(self):
        from backend.director.schemas import Speaker
        speakers = Speakers(speakers=[Speaker(id='S1')], song_lines=[
            SongLine(start=1.0, end=1.5, voice='lead'), SongLine(start=4.0, end=4.5, voice='both'),
            SongLine(start=7.0, end=7.5, voice='choir')])
        lines = gridding.timeline_lines(self.words(), speakers, True)
        self.assertEqual([l['speaker'] for l in lines], ['S1', 'S1', None])

    def test_the_duet_singers_reach_the_timeline(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from backend.director.plan.stepkit import timeline
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'analysis').mkdir()
            (root / 'input.json').write_text(json.dumps({'id': 'd20261207-000000-abcdef', 'created_at': 0, 'title': 't', 'brief': '', 'format': 'music_clip',
                                                         'audio': {'upload_id': 'a.mp3', 'name': 'a.mp3'}}))
            (root / 'analysis' / 'words.json').write_text(self.words().model_dump_json())
            (root / 'analysis' / 'speakers.json').write_text(Speakers(
                speakers=[{'id': 'S1'}, {'id': 'S2'}],
                song_lines=[SongLine(start=1.0, end=1.5, voice='lead'), SongLine(start=4.0, end=4.5, voice='lead')]
            ).model_dump_json())
            (root / 'analysis' / 'singers.json').write_text(json.dumps(
                {'lines': [{'line': 1, 'singer': 'S2'}, {'line': 2, 'singer': 'S1'}]}))
            lines = timeline(SimpleNamespace(root=root))
        self.assertEqual([l['speaker'] for l in lines], ['S2', 'S1'])
