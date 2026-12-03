import sys
import tempfile
import unittest
import os
import io
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from watch_logs import LogTail, ActivityRows, activity_console, render_activity
from rich.console import Console


class ActivityTests(unittest.TestCase):
    def test_long_stage_history_scrolls_without_hiding_current_progress(self):
        job={'id':'a'*32,'kind':'video','status':'running','stage':'generating','step':2,'total_steps':4,
             'stage_started_at':95,'started_at':10,'request':{},'stage_history':[
                 {'stage':'generating','seconds':1},
                 *[{'stage':f'phase_{n}','seconds':n} for n in range(20)]]}
        def render(offset):
            output=io.StringIO()
            Console(file=output,width=120,color_system=None).print(render_activity(job,{},[],now=100,history_limit=3,history_offset=offset))
            return output.getvalue()
        latest=render(0);earlier=render(17)
        self.assertIn('Phase 19',latest);self.assertNotIn('Phase 0 ',latest)
        self.assertIn('Phase 0',earlier);self.assertNotIn('Phase 19',earlier)
        self.assertIn('2/4 | 50%',latest);self.assertIn('6.0s',latest)
        self.assertEqual(latest.count('Generating'),1)

    def test_completed_stage_times_remain_and_live_unknown_stage_has_no_fake_percent(self):
        job={'id':'a'*32,'kind':'video','status':'running','stage':'encoding_prompt','stage_started_at':90,
             'started_at':70,'stage_seconds':{'loading_encoder':20},'request':{'model_id':'h3-int8'}}
        output=io.StringIO();console=Console(file=output,width=110,color_system=None)
        console.print(render_activity(job,{'pending_count':2},[],now=100))
        text=output.getvalue()
        self.assertIn('20.0s',text);self.assertIn('10.0s',text);self.assertIn('2 waiting',text)
        self.assertIn('Working',text);self.assertNotIn('%',text)
        job.update(status='succeeded',stage='complete',finished_at=100,stage_seconds={'loading_encoder':20,'encoding_prompt':10})
        output=io.StringIO();Console(file=output,width=110,color_system=None).print(render_activity(job,{},[],now=150))
        text=output.getvalue();self.assertIn('Total 30.0s',text);self.assertIn('20.0s',text);self.assertIn('10.0s',text)
        self.assertIn('These times stay visible',text);self.assertNotIn('Working',text)

    @unittest.skipUnless(os.name=='nt','Windows Terminal environment')
    def test_real_terminal_renders_even_with_inherited_dumb_environment(self):
        stream=io.StringIO()
        stream.isatty=lambda:True
        with patch.dict(os.environ,{'WT_SESSION':'test','TERM':'dumb','TTY_INTERACTIVE':'0'}), patch('sys.stdout',stream):
            console=activity_console()
            self.assertTrue(console.is_terminal)
            self.assertTrue(console.is_interactive)
            self.assertFalse(console.is_dumb_terminal)

    def test_http_success_and_repeated_progress_stay_hidden_but_errors_remain(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'server.log'
            path.write_text('INFO: "POST /api/uploads HTTP/1.1" 200 OK\nINFO: "DELETE /api/people/id HTTP/1.1" 204 No Content\n[Civitai] downloading: 2 of 10 GB\nINFO: "GET /api/models HTTP/1.1" 500 Error\nModel load failed\n',encoding='utf-8')
            tail=LogTail(path,'Server')
            lines=tail.read()
            self.assertEqual(lines,['INFO: "GET /api/models HTTP/1.1" 500 Error','Model load failed'])
            self.assertEqual(tail.read(),[])

    def test_parallel_tasks_and_stage_changes_keep_separate_rows(self):
        state={'active':{'id':'job-a','kind':'image','stage':'generating','status':'running','step':2,'total_steps':8},
               'downloads':[{'requested_id':'civitai:1','title':'One','stage':'downloading','status':'running','completed_bytes':20,'total_bytes':100},
                            {'requested_id':'civitai:2','title':'Two','stage':'downloading','status':'running','completed_bytes':60,'total_bytes':200}]}
        tracker=ActivityRows();rows,events=tracker.update(state)
        self.assertEqual(len(rows),3);self.assertEqual(events,[])
        state['downloads'][0]['completed_bytes']=40
        rows,events=tracker.update(state)
        self.assertEqual(events,[]);self.assertEqual([r['done'] for r in rows],[2,40,60])
        state['active']['stage']='saving'
        rows,events=tracker.update(state)
        self.assertEqual(len(events),1);self.assertIn('Generating finished',events[0])
        self.assertEqual(rows[0]['total'],0)

    def test_initial_tail_drops_a_partial_success_line(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'server.log'
            path.write_text('INFO: "GET /'+('x'*13000)+' HTTP/1.1" 200 OK\nServer ready\n',encoding='utf-8')
            self.assertEqual(LogTail(path,'Server').read(),['Server ready'])


class ActivityPartTests(unittest.TestCase):
    def test_a_new_part_without_a_step_time_renders(self):
        # 2026-12-02: a new part had sampling_step_seconds None; the Activity tab crashed and Qwen stopped with it.
        from rich.console import Console
        job = {'id': 'a' * 32, 'kind': 'reference-video', 'status': 'running', 'stage': 'generating', 'step': 1,
               'total_steps': 16, 'part': 2, 'total_parts': 3, 'shot': 1, 'total_shots': 2, 'last_step_seconds': 9.8,
               'sampling_step_seconds': None, 'started_at': 1, 'stage_started_at': 1, 'request': {'steps': 8},
               'stage_history': [{'stage': 'encoding_prompt', 'phase': '', 'started_at': 1, 'seconds': 2.0, 'part': 1}]}
        output = io.StringIO()
        Console(width=120, file=output).print(render_activity(job, {'pending_count': 0}, []))
        text = output.getvalue()
        self.assertIn('Part 2 of 3', text)
        self.assertIn('1/8', text)

    @staticmethod
    def render(job, now=None):
        output = io.StringIO()
        Console(width=140, file=output, color_system=None).print(render_activity(job, {'pending_count': 0}, [], now=now))
        return output.getvalue()

    @staticmethod
    def table_rows(text):
        """The lines of the panel as words, without its border and without the progress bar."""
        return [' '.join(word for word in line.strip('│ ').split() if word.strip('-━╸╺')) for line in text.splitlines()]

    @staticmethod
    def parts_job(**values):
        # Part 1 is prepared, made and saved; part 2 is prepared, made, checked, prepared again and is in its second try.
        stages = [(None, 'decoding_source', 10), (1, 'preparing_parts', 1), (1, 'encoding_source_video', 4), (1, 'encoding_prompt', 5),
                  (1, 'decoding_source', 0.2), (1, 'initializing_video', 3), (1, 'loading_model', 6), (1, 'generating', 40),
                  (1, 'loading_video_decoder', 1), (1, 'decoding', 5), (1, 'decoding_audio', 1), (1, 'checking_part', 2),
                  (1, 'saving_part', 3), (2, 'preparing_parts', 1), (2, 'encoding_source_video', 4), (2, 'encoding_prompt', 5),
                  (2, 'decoding_source', 0.2), (2, 'preparing_conditioning', 1), (2, 'encoding_guide', 1), (2, 'loading_model', 6),
                  (2, 'generating', 30), (2, 'decoding', 5), (2, 'checking_part', 2), (2, 'preparing_parts', 1),
                  (2, 'encoding_source_video', 4), (2, 'encoding_prompt', 5), (2, 'loading_model', 6), (2, 'generating', 7)]
        history, at = [], 1000.0
        for part, stage, seconds in stages:
            history.append({'stage': stage, 'phase': '', 'started_at': at, 'seconds': seconds, 'part': part})
            at += seconds
        job = {'id': 'a' * 32, 'kind': 'reference-video', 'status': 'running', 'stage': 'generating', 'step': 3, 'total_steps': 8,
               'part': 2, 'total_parts': 2, 'parts_saved': 1, 'started_at': 990, 'stage_started_at': at, 'request': {'steps': 8},
               'stage_history': history,
               'part_retry': {'part': 2, 'attempt': 2, 'face_kept': True, 'scene_kept': True, 'timing_kept': False,
                              'scene_change': 0.0, 'timing_lag': -9}}
        job.update(values)
        return job, at

    def test_a_part_is_three_rows_and_a_part_made_again_gets_its_own_rows(self):
        job, at = self.parts_job()
        text = self.render(job, now=at + 5)
        found = [row for row in self.table_rows(text) if row.startswith(('Part 1 /', 'Part 2 /', 'Read source video'))]
        self.assertEqual(found, [
            'Read source video 10.0s Complete',
            'Part 1 / Getting ready 19.2s Complete',
            'Part 1 / Generating 40.0s Complete 8/8 steps',
            'Part 1 / Finishing 12.0s Complete',
            'Part 2 / Getting ready 18.2s Complete',
            'Part 2 / Generating 30.0s Complete 8/8 steps',
            'Part 2 / Finishing 7.0s Complete',
            'Part 2 / Getting ready (try 2) 16.0s Complete',
            # The running try counts its own time: 7 s before a pause for the GPU and 5 s since.
            'Part 2 / Generating (try 2) 12.0s 3/8 | 38%'], text)

    def test_the_save_of_the_whole_video_is_not_a_step_of_the_last_part(self):
        job, at = self.parts_job(stage='saving', parts_saved=2)
        job['stage_history'] += [{'stage': 'decoding', 'phase': '', 'started_at': at, 'seconds': 5, 'part': 2},
                                 {'stage': 'checking_part', 'phase': '', 'started_at': at + 5, 'seconds': 1, 'part': 2},
                                 {'stage': 'saving_part', 'phase': '', 'started_at': at + 6, 'seconds': 2, 'part': 2}]
        job['stage_started_at'] = at + 8
        rows = self.table_rows(self.render(job, now=at + 10))
        self.assertIn('Part 2 / Finishing (try 2) 8.0s Complete', rows)
        self.assertIn('Saving result 2.0s Working', rows)

    def test_it_says_why_a_part_is_made_again_until_the_part_is_saved(self):
        job, at = self.parts_job()
        self.assertIn('Making part 2 again (try 2): it ran 9 frames behind the source video', self.render(job, now=at))
        job['part_retry'].update(face_kept=False)
        self.assertIn('Making part 2 again (try 2): the face did not come out right', self.render(job, now=at))
        job['part_retry'].update(face_kept=True, timing_kept=True, scene_kept=False)
        self.assertIn('Making part 2 again (try 2): the background changed', self.render(job, now=at))
        job['parts_saved'] = 2
        self.assertNotIn('again', self.render(job, now=at))
        # While another part is prepared ahead, the note of the part made again before it is not shown.
        job, at = self.parts_job(part=1, parts_saved=0, total_parts=3)
        self.assertNotIn('again', self.render(job, now=at))

    def test_a_job_counted_in_frames_does_not_show_them_as_steps(self):
        job = {'id': 'a' * 32, 'kind': 'lipsync', 'status': 'running', 'stage': 'processing', 'step': 120, 'total_steps': 377,
               'started_at': 1, 'stage_started_at': 1, 'request': {}}
        text = self.render(job, now=5)
        self.assertIn('377 frames', text)
        self.assertNotIn('377 steps', text)
        job.update(kind='video', stage='generating', total_steps=8, step=2, request={'steps': 8})
        self.assertIn('8 steps', self.render(job, now=5))

