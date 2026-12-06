"""Make a local, self-contained comparison page plus a playable preview."""
import argparse
import json
from pathlib import Path
import subprocess


def build(directory):
    meta=json.loads((directory/'summary.json').read_text())
    rows=[json.loads(line) for line in (directory/'observations.jsonl').read_text().splitlines()]
    frames=[row for row in rows if row.get('type')=='frame']
    if frames:
        playback_fps=meta['max_fps']
        if not playback_fps:
            span=frames[-1]['received_monotonic_s']-frames[0]['received_monotonic_s']
            playback_fps=max(1,min(60,(len(frames)-1)/span)) if span>0 else 1
            meta={**meta,'preview_resampled':True,'preview_fps':playback_fps}
            frames=[{**row,'preview_time_s':i/playback_fps} for i,row in enumerate(frames)]
        if not (directory/'preview.mp4').exists():
            subprocess.run(['ffmpeg','-nostdin','-v','error','-f','mjpeg','-framerate',str(playback_fps),
                            '-i',str(directory/'frames.mjpeg'),'-an','-c:v','libx264','-preset','veryfast',
                            '-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',
                            str(directory/'preview.mp4')],check=True)
        check=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-count_frames',
                              '-show_entries','stream=nb_read_frames,width,height','-of','json',
                              str(directory/'preview.mp4')],capture_output=True,text=True,check=True)
        video=json.loads(check.stdout)['streams'][0]
        if int(video['nb_read_frames'])!=len(frames):
            raise ValueError('Preview frame count mismatch')
        (directory/'preview-verification.json').write_text(json.dumps(video,indent=2))
    payload=json.dumps({'meta':meta,'frames':frames},ensure_ascii=False).replace('<','\\u003c')
    template=Path(__file__).with_name('live_viewer.html').read_text(encoding='utf-8')
    (directory/'report.html').write_text(template.replace('/*DATA*/null',payload),encoding='utf-8')
    print(json.dumps({'report':str(directory/'report.html'),'frames':len(frames)}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    build(parser.parse_args().directory)
