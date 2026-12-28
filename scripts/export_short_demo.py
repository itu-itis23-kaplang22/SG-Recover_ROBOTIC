"""Export one complete measured episode as a short, silent presentation clip.

This is a selected qualitative illustration, never an evaluation denominator.
The checkpoint must be available and match the declared selected-model hash.
No actions, success outcomes or missing video frames are synthesized.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def validate_episode(video,episode,checkpoint,expected,task):
    row=json.loads(Path(episode).read_text(encoding='utf-8'))
    if row.get('status')!='completed' or row.get('success') is not True:
        raise ValueError('Choose an actually completed successful episode; retain failures in the experiment report')
    if len(expected)!=64 or sha256(checkpoint)!=expected.lower():
        raise ValueError('Selected-model checkpoint identity mismatch')
    video,episode=Path(video),Path(episode)
    if task=='square':
        if video.stem!=episode.stem or not episode.stem.startswith('seed-') or video.parent!=episode.parent:
            raise ValueError('Square video must have its own adjacent seed-N.json')
        association='Adjacent per-seed record; original producer did not hash video or bind checkpoint to this row. Confirm parent request weights separately.'
    else:
        hashes=row.get('evidence_sha256',{})
        if video.parent!=episode.parent or hashes.get(video.name)!=sha256(video):
            raise ValueError('Can video must match its episode evidence hash')
        association='Episode video hash verified. Confirm worker identity/model manifest agrees with selected checkpoint.'
    return row,association


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('video','episode','checkpoint','output'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--expected-checkpoint-sha256',required=True)
    p.add_argument('--task',choices=('can','square'),required=True)
    p.add_argument('--max-seconds',type=float,default=25.)
    a=p.parse_args()
    if not 5<=a.max_seconds<=35:raise ValueError('Use 5 to 35 seconds within the seven-minute talk')
    if a.output.exists():raise FileExistsError('Choose a new output directory; original evidence is never overwritten')
    row,association=validate_episode(a.video,a.episode,a.checkpoint,a.expected_checkpoint_sha256,a.task)
    import imageio.v2 as imageio
    import numpy as np
    from PIL import Image,ImageDraw,ImageFont
    reader=imageio.get_reader(str(a.video));meta=reader.get_meta_data()
    fps=float(meta['fps']);count=reader.count_frames()
    if not math.isfinite(fps) or fps<=0 or count<2:raise ValueError('Valid source frame count and FPS required')
    # Uniformly accelerate only when necessary, preserving both first and last frame.
    duration=count/fps;out_fps=20;out_count=max(2,math.ceil(min(duration,a.max_seconds)*out_fps))
    indices=np.linspace(0,count-1,out_count).round().astype(int)
    speed=duration/(out_count/out_fps)
    a.output.mkdir(parents=True)
    clip=a.output/'presentation-demo.mp4'
    font=ImageFont.load_default()
    method=row.get('method','task_policy');seed=row.get('seed','unknown')
    with imageio.get_writer(str(clip),fps=out_fps,codec='libx264',macro_block_size=2) as writer:
        for index in indices:
            frame=Image.fromarray(reader.get_data(int(index))).convert('RGB')
            # Add a caption band; do not hide any robot imagery.
            width=max(800,frame.width);height=round(frame.height*width/frame.width)
            canvas=Image.new('RGB',(width+(width%2),height+100+(height%2)),(15,23,42))
            canvas.paste(frame.resize((width,height)),(0,0));draw=ImageDraw.Draw(canvas)
            lines=[f'SG-Recover | {a.task.title()} | {method} | seed {seed}',
                f'Measured task success | source time {index/fps:.1f}s | playback {speed:.2f}x',
                'Selected qualitative example; aggregate results include all episodes.']
            for n,line in enumerate(lines):draw.text((12,height+10+25*n),line,font=font,fill='white')
            writer.append_data(np.asarray(canvas))
    reader.close()
    manifest=dict(kind='selected_qualitative_demo_v1',task=a.task,method=method,seed=seed,
        source_video=str(a.video),source_sha256=sha256(a.video),episode=str(a.episode),
        episode_sha256=sha256(a.episode),checkpoint_sha256=sha256(a.checkpoint),
        model_video_association=association,checkpoint_used_in_episode_independently_verified=False,
        source_fps=fps,source_frames=count,source_seconds=duration,output_fps=out_fps,
        output_frames=out_count,output_seconds=out_count/out_fps,playback_speed=speed,
        source_frame_indices=indices.tolist(),output_sha256=sha256(clip),audio=False,
        scope='Task success demonstration only; no claim that recovery improved success.')
    (a.output/'demo-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    (a.output/'README.md').write_text('# Short presentation demo\n\nSelected successful task episode, uniformly accelerated if needed. '
        'The full original video and all experiment failures remain in the saved output. '
        'This clip is not a recovery-effectiveness result. Check the source request/model identity before final presentation. '
        'No audio is included; presenters can narrate it.\n',encoding='utf-8')
    print(clip)


if __name__=='__main__':main()
