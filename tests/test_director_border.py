import unittest
from backend.director.plan.gridding import border_candidates, move_border
from backend.director.schemas import Beats, Grid, GridLine, GridPart, Word


def grid():
    parts = [GridPart(index=0, start=0.0, end=4.0, first_frame=0, keep=96, render=107, kind='sung', cut_reason='start',
                      lines=[GridLine(at=0.5, dur=1.0, voice='lead'), GridLine(at=3.6, dur=1.0, voice='lead')]),
             GridPart(index=1, start=4.0, end=8.0, first_frame=96, keep=96, render=107, kind='sung', cut_reason='line'),
             GridPart(index=2, start=8.0, end=12.0, first_frame=192, keep=96, render=107, kind='sung',
                      cut_reason='section')]
    return Grid(parts=parts)


class BorderTests(unittest.TestCase):
    def test_moves_to_the_nearest_candidate_and_recomputes_both_parts(self):
        moved = move_border(grid(), 0, 3.4, [3.0, 3.5, 5.0])
        left, right = moved.parts[0], moved.parts[1]
        self.assertEqual((left.end, left.keep, left.render), (3.5, 84, 90))
        self.assertEqual((right.start, right.first_frame, right.keep, right.cut_reason), (3.5, 84, 108, 'border'))
        self.assertEqual(right.render % 17, 5)
        self.assertEqual([l.at for l in left.lines], [0.5])
        self.assertEqual([l.at for l in right.lines], [0.1])          # the line at 3.6 s moved to the right part
        self.assertEqual(moved.parts[2], grid().parts[2])

    def test_kind_follows_the_new_sung_seconds(self):
        words = [Word(i=0, text='la', start=0.5, end=1.5), Word(i=1, text='la', start=4.2, end=4.4)]
        parts = grid().parts
        parts[1] = parts[1].model_copy(update={'kind': 'instrumental'})
        moved = move_border(Grid(parts=parts), 0, 1.0, [1.0], words, {'singing_seconds': 0.6})
        self.assertEqual((moved.parts[0].kind, moved.parts[1].kind), ('instrumental', 'sung'))   # 0.5 s, 0.7 s
        moved = move_border(Grid(parts=parts), 0, 3.0, [3.0], words, {'singing_seconds': 0.6})
        self.assertEqual((moved.parts[0].kind, moved.parts[1].kind), ('sung', 'instrumental'))   # 1.0 s, 0.2 s

    def test_no_candidate_within_one_second(self):
        with self.assertRaisesRegex(ValueError, 'nearer a pause or a beat'):
            move_border(grid(), 0, 3.4, [1.0, 6.0])

    def test_a_section_start_never_moves(self):
        with self.assertRaisesRegex(ValueError, 'section'):
            move_border(grid(), 1, 7.6, [7.5])

    def test_too_short_a_part_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'nearer a pause or a beat'):
            move_border(grid(), 0, 0.5, [0.5])

    def test_no_border_after_the_last_part(self):
        with self.assertRaises(ValueError):
            move_border(grid(), 2, 11.0, [11.0])

    def test_candidates(self):
        beats = Beats(bpm=120, phase=0.1, seconds=4.0, beat=0.5, bar=2.0)
        music = border_candidates(True, [{'start': 1.15}], beats, duration=2.0, cfg={'snap_tolerance': 0.06})
        self.assertEqual(music, [0.1, 0.6, 1.1, 1.6])
        speech = border_candidates(False, [{'start': 2.0}], cut_candidates=[1.234567, 4.0])
        self.assertEqual(speech, [1.235, 2.0, 4.0])


if __name__ == '__main__':
    unittest.main()
