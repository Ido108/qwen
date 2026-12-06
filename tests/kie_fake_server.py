"""A tiny local fake of the Kie.ai API, for running the app isolated (no real calls, no spending).

    python tests/kie_fake_server.py 47390
then start the app with KIE_API_BASE and KIE_UPLOAD_BASE = http://127.0.0.1:47390 and any KIE_API_KEY.
A task answers waiting, then generating, then success with a small generated mp4 (a wav for Seed Audio models).
A prompt that contains "fail" ends with a failed task."""
from __future__ import annotations

import io
import json
import sys
import uuid
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TASKS: dict[str, dict] = {}


def small_video() -> bytes:
    import av
    import numpy as np
    stream_buffer = io.BytesIO()
    with av.open(stream_buffer, 'w', format='mp4') as media:
        stream = media.add_stream('libx264', rate=24)
        stream.width, stream.height, stream.pix_fmt = 320, 192, 'yuv420p'
        for index in range(48):
            picture = np.zeros((192, 320, 3), np.uint8)
            picture[:, : (index * 320) // 48] = (40, 90, 200)
            for packet in stream.encode(av.VideoFrame.from_ndarray(picture, format='rgb24')):
                media.mux(packet)
        for packet in stream.encode():
            media.mux(packet)
    return stream_buffer.getvalue()


def small_wav() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as sound:
        sound.setnchannels(1); sound.setsampwidth(2); sound.setframerate(16000)
        sound.writeframes(b'\0\4' * 32000)
    return buffer.getvalue()


VIDEO, WAV = small_video(), small_wav()


class Handler(BaseHTTPRequestHandler):
    def answer(self, body, status=200, kind='application/json'):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def authorized(self):
        if not self.headers.get('Authorization', '').startswith('Bearer '):
            self.answer({'code': 401, 'msg': 'You do not have access permissions'})
            return False
        return True

    def do_GET(self):
        path, _, query = self.path.partition('?')
        if path.startswith('/result/'):
            return self.answer(WAV if path.endswith('.wav') else VIDEO, kind='audio/wav' if path.endswith('.wav') else 'video/mp4')
        if not self.authorized():
            return
        if path == '/api/v1/chat/credit':
            return self.answer({'code': 200, 'msg': 'success', 'data': 1234.5})
        if path == '/api/v1/jobs/recordInfo':
            task = TASKS.get(dict(p.split('=', 1) for p in query.split('&') if '=' in p).get('taskId', ''))
            if not task:
                return self.answer({'code': 422, 'msg': 'recordInfo is null'})
            task['polls'] += 1
            state = 'waiting' if task['polls'] < 3 else 'generating' if task['polls'] < 6 else 'fail' if task['fail'] else 'success'
            data = {'taskId': task['id'], 'model': task['model'], 'state': state, 'creditsConsumed': 0}
            if state == 'success':
                suffix = '.wav' if 'seed-audio' in task['model'] else '.mp4'
                port = self.server.server_address[1]
                data.update(creditsConsumed=63, resultJson=json.dumps({'resultUrls': [f'http://127.0.0.1:{port}/result/{task["id"]}{suffix}']}))
            if state == 'fail':
                data.update(failCode='400', failMsg='The prompt was blocked by content moderation.')
            return self.answer({'code': 200, 'msg': 'success', 'data': data})
        self.answer({'code': 404, 'msg': 'not found'})

    def do_POST(self):
        length = int(self.headers.get('Content-Length') or 0)
        body = self.rfile.read(length)
        if not self.authorized():
            return
        if self.path == '/api/file-stream-upload':
            name = uuid.uuid4().hex[:16]
            return self.answer({'success': True, 'code': 200, 'msg': 'File upload successful',
                                'data': {'downloadUrl': f'https://tempfile.redpandaai.co/qwen/{name}'}})
        if self.path == '/api/v1/jobs/createTask':
            request = json.loads(body or b'{}')
            task_id = uuid.uuid4().hex
            TASKS[task_id] = {'id': task_id, 'model': request.get('model', ''), 'polls': 0,
                              'fail': 'fail' in json.dumps(request.get('input', {})).lower()}
            print('createTask', request.get('model'), json.dumps(request.get('input'))[:300], flush=True)
            return self.answer({'code': 200, 'msg': 'success', 'data': {'taskId': task_id}})
        self.answer({'code': 404, 'msg': 'not found'})

    def log_message(self, *args):
        pass


if __name__ == '__main__':
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 47390
    print(f'Fake Kie.ai on http://127.0.0.1:{port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', port), Handler).serve_forever()
