import json
import unittest
from backend.director.plan.timing import lipsync_shot, shot_of, shot_table
from backend.director.schemas import GridLine, GridPart
from tests.director_fakes import FIXTURES


def part(render, keep, lines=()):
    return GridPart(index=3, start=10.0, end=10.0 + keep / 24, first_frame=240, keep=keep, render=render, kind='sung',
                    lines=list(lines))


class ShotTableTests(unittest.TestCase):
    def test_even_spans_over_the_whole_render(self):
        for render, keep in ((22, 18), (158, 138), (362, 358)):
            for n in range(1, 6):
                timing = shot_table(part(render, keep), n)
                edges = [(s.from_frame, s.to_frame) for s in timing.table]
                self.assertEqual(edges[0][0], 0)
                self.assertEqual(edges[-1][1], render)
                for (a, b), (c, d) in zip(edges, edges[1:]):
                    self.assertEqual(b, c)
                for k, (a, b) in enumerate(edges):
                    self.assertEqual((a, b), (round(k * render / timing.shots), round((k + 1) * render / timing.shots)))
                self.assertEqual(timing.shots_requested, n)
                last = timing.table[-1]
                self.assertGreaterEqual(keep - last.from_frame, 12, (render, n))

    def test_the_project_view_example(self):
        timing = shot_table(part(158, 138), 3)
        self.assertEqual([(s.from_frame, s.to_frame) for s in timing.table], [(0, 53), (53, 105), (105, 158)])
        self.assertEqual([s.visible_to_frame for s in timing.table], [None, None, 138])
        self.assertEqual(timing.table[1].from_, 2.208)
        dumped = timing.model_dump(by_alias=True)
        self.assertIn('from', dumped['table'][0])

    def test_a_last_shot_under_12_visible_frames_drops_one_shot(self):
        timing = shot_table(part(22, 18), 4)       # spans 0,6,11,16,22: the last one shows 2 frames
        self.assertLess(timing.shots, 4)
        self.assertGreaterEqual(18 - timing.table[-1].from_frame, 12)
        self.assertEqual(shot_table(part(22, 18), 1).shots, 1)

    def test_lines_go_to_the_shot_that_holds_their_middle(self):
        lines = [GridLine(at=0.2, dur=1.0, voice='lead'), GridLine(at=2.4, dur=1.0, voice='choir'),
                 GridLine(at=4.6, dur=0.8, voice='lead')]
        timing = shot_table(part(158, 138, lines), 3, ['L7', 'L8', 'L9'])
        self.assertEqual([s.lines for s in timing.table], [['L7'], ['L8'], ['L9']])
        self.assertEqual([s.voices for s in timing.table], [['lead'], ['choir'], ['lead']])
        self.assertEqual(lipsync_shot(timing, lines[1]), 2)

    def test_shot_of_is_clamped(self):
        self.assertEqual(shot_of(0, 158, 3), 1)
        self.assertEqual(shot_of(100, 158, 3), 3)

    def test_the_fixture_tables(self):
        view = json.loads((FIXTURES / 'project_view.json').read_text(encoding='utf-8'))
        checked = 0
        for row in view['parts']:
            got = {s.shot: s for s in shot_table(part(row['render'], row['keep']), row['shots']).table}
            for want in row.get('timing') or []:
                span = got[want['shot']]
                self.assertEqual((span.from_frame, span.to_frame, span.visible_to_frame, span.from_, span.to),
                                 (want['from_frame'], want['to_frame'], want['visible_to_frame'], want['from'],
                                  want['to']))
                checked += 1
        self.assertGreater(checked, 0)

if __name__ == '__main__':
    unittest.main()
