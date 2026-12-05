"""Headless renderer; optional FFprobe argument enables safe queued publication."""
import json
import os
import sys
import uuid
from pathlib import Path


def main():
    if len(sys.argv) not in (4, 5):
        print('ERROR: usage: queue_render snapshot.json ffmpeg output.mp4 [ffprobe]', flush=True)
        return 2
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtWidgets import QApplication
    from .workers import RenderWorker
    from .core import probe_video
    from .fonts import register_fonts
    snapshot, ffmpeg, destination = sys.argv[1:4]
    project = json.loads(Path(snapshot).read_text(encoding='utf-8'))
    final = Path(destination)
    safe = len(sys.argv) == 5
    staging = final.parent / '.staging'
    if safe:
        staging.mkdir(parents=True, exist_ok=True)
    temporary = staging / (uuid.uuid4().hex + '.partial.mp4') if safe else final
    if safe and final.exists():
        print('ERROR: queued destination already exists', flush=True)
        return 1
    app = QApplication.instance() or QApplication([])
    register_fonts()
    worker = RenderWorker(project, ffmpeg, str(temporary))
    result = {'done': False}
    def progress(i, total):
        pct = min(99, int(i * 100 / max(1, total)))
        print(f'BEATSYNC_PROGRESS {pct}', flush=True)
        print(f'BeatSyncFX rendering: {pct}%', flush=True)
    def done(path):
        result['done'] = True
    worker.progress.connect(progress)
    worker.done.connect(done)
    worker.failed.connect(lambda msg: print('ERROR: ' + msg, flush=True))
    worker.cancelled.connect(lambda: print('ERROR: BeatSyncFX render cancelled', flush=True))
    try:
        worker.run()
        app.processEvents()
        if not result['done']:
            return 1
        if safe:
            info = probe_video(sys.argv[4], str(temporary))
            fps = int(project.get('options', {}).get('fps', 24))
            expected = round(float(project['duration']) * fps) / fps
            if info['duration'] <= 0 or abs(info['duration'] - expected) > max(.35, 3 / fps):
                raise RuntimeError(f'Unexpected render duration {info["duration"]:.3f}s (expected {expected:.3f}s)')
            if (info['width'], info['height']) != (int(project['width']), int(project['height'])):
                raise RuntimeError('Unexpected output resolution')
            if final.exists():
                raise FileExistsError(str(final))
            temporary.rename(final)
        print('BEATSYNC_PROGRESS 100', flush=True)
        print('Saved ' + str(final), flush=True)
        return 0
    except Exception as exc:
        print('ERROR: ' + str(exc), flush=True)
        return 1
    finally:
        if safe:
            temporary.unlink(missing_ok=True)

if __name__ == '__main__':
    sys.exit(main())
