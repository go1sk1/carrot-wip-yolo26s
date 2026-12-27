"""Windows launcher and unattended evaluation entry point for the desktop simulator."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from sim_models import ONNX, choices, latest
from simulation import VERSION, run
from sim_world import SPEEDS, corner_for
from live_view import LiveView, Publisher

FROZEN = getattr(sys,'frozen',False)
ROOT = Path(sys.executable if FROZEN else __file__).resolve().parent
HOME = Path('E:/K5-TurnLab')
DATA = ROOT/'시뮬레이션결과'
DIRECTIONS = {'양방향':(1,-1),'좌회전':(1,),'우회전':(-1,)}
LAYOUTS = {'auto':'속도별 자동','standard':'기본','medium':'중간','wide':'넓은 도로'}


def worker(args):
    def emit(**record):
        if args.job:
            tmp = args.job/'tmp'
            tmp.write_text(json.dumps(record,ensure_ascii=False),encoding='utf8')
            for attempt in range(8):
                try:
                    os.replace(tmp,args.job/'progress')
                    break
                except PermissionError:
                    if attempt==7:
                        raise
                    time.sleep(.01)
        elif sys.stdout:
            print(record,flush=True)

    def check():
        if args.job and (args.job/'cancel').exists():
            raise InterruptedError

    try:
        for sign in DIRECTIONS[args.direction]:
            corner_for(sign,args.speed,args.layout)
        options = choices(args.result or latest(args.home))
        choice = options[0] if args.model=='auto' else next((x for x in options if x.key==args.model),None)
        if not choice or (args.expect and args.expect != choice.digest):
            raise ValueError('선택한 자동학습 모델을 다시 확인하세요.')
        live = Publisher(args.job) if args.job and args.preview else None
        if args.train:
            from retrain import retrain
            if choice.key=='path':
                choice = next(c for c in options if c.digest==choice.parent_sha256)
            if choice!=next(c for c in options if c.key!='path'):
                raise ValueError('이 회차의 기본 AI 개선 후보로 재학습하세요.')
            choice = retrain(choice,lambda f,s:emit(percent=int(50*f),message=s),check)
        start = 50 if args.train else 0
        report = run(choice,args.comma,DIRECTIONS[args.direction],args.speed,args.partial,
                     not args.shared_only,args.output,
                     lambda f,s:emit(percent=start+int((100-start)*f),message=s),check,live,args.layout)
        emit(percent=100,message='비교 완료',report=str(report.resolve()))
        return 0
    except InterruptedError:
        emit(message='시험을 중지했습니다.',cancelled=True)
        return 2
    except Exception as e:
        emit(message=f'{type(e).__name__} · {e}',error=True)
        if sys.stderr:
            traceback.print_exc()
        return 1


def gui(args):
    import tkinter as tk
    from tkinter import filedialog,ttk,messagebox
    if os.name=='nt':
        import ctypes
        ctypes.windll.user32.SetProcessDPIAware()
    win = tk.Tk()
    win.title(f'K5  ·  교차로 시뮬레이터   {VERSION}')
    win.configure(bg='#edf1f4')
    win.resizable(False,False)
    ink,muted,blue = '#132f40','#516775','#006d63'
    font = '맑은 고딕'
    win.option_add('*Font',(font,10))
    style = ttk.Style()
    style.theme_use('clam')
    style.configure('TCombobox',padding=7,font=(font,10))
    style.map('TCombobox',fieldbackground=[('readonly','white')],foreground=[('readonly',ink)])
    style.configure('TProgressbar',background=blue,troughcolor='#dce5e9',borderwidth=0)

    def label(parent,txt,size=10,color=ink,bold=False,**kw):
        return tk.Label(parent,text=txt,fg=color,bg=parent['bg'],font=(font,size,'bold' if bold else 'normal'),
                        anchor='w',**kw)

    def button(parent,text,fn,primary=False):
        return tk.Button(parent,text=text,command=fn,font=(font,10,'bold'),bd=0,relief='flat',
                         cursor='hand2',padx=15,pady=8,bg=blue if primary else '#dfe9ed',
                         fg='white' if primary else ink,activebackground='#b6dfd8')

    head = tk.Frame(win,bg=ink,padx=26,pady=18)
    head.pack(fill='x')
    label(head,'K5    /    METADRIVE     •     PC 전용',9,'#84dfcd',True).pack(fill='x')
    label(head,'교차로 좌우회전 시뮬레이터',18,'white',True).pack(fill='x',pady=(3,2))
    label(head,'콤마 주행모델과 자동학습 모델 한 개를 같은 사거리에서 비교합니다.',10,'#d4e0e5').pack(fill='x')
    body = tk.Frame(win,bg='white',padx=20,pady=15)
    body.pack(fill='x',padx=20,pady=(16,10))
    body.columnconfigure(1,weight=1)
    label(body,'콤마',10,ink,True).grid(row=0,column=0,sticky='w',padx=(0,22))
    label(body,'Carrot  ·  driving_supercombo.onnx',10).grid(row=0,column=1,sticky='w')
    link = button(body,'최신본',lambda: select())
    link.grid(row=0,column=2,sticky='e',padx=(8,0))
    label(body,'자동학습',10,ink,True).grid(row=1,column=0,sticky='w')
    model = ttk.Combobox(body,state='readonly',width=34)
    model.grid(row=1,column=1,sticky='ew',pady=(8,5))
    browse = button(body,'폴더 선택',lambda: browse_folder())
    browse.grid(row=1,column=2,padx=(8,0),sticky='e')
    info = label(body,'',9,muted,wraplength=505,justify='left')
    info.grid(row=2,column=0,columnspan=3,sticky='w',pady=(6,0))
    fields = tk.Frame(win,bg='white',padx=20,pady=15)
    fields.pack(fill='x',padx=20)
    def box(col,title,values,default,width):
        label(fields,title,10,ink,True).grid(row=0,column=col,sticky='w',pady=(0,6))
        combo = ttk.Combobox(fields,state='readonly',values=values,width=width)
        combo.grid(row=1,column=col,sticky='ew',padx=(0,9 if col<3 else 0))
        combo.current(default)
        fields.columnconfigure(col,weight=1)
        return combo
    direction = box(0,'방향',list(DIRECTIONS),list(DIRECTIONS).index(args.direction),7)
    speed = box(1,'목표 속도',[f'{v} km/h' for v in SPEEDS],SPEEDS.index(args.speed),9)
    layout = box(2,'교차로',list(LAYOUTS.values()),list(LAYOUTS).index(args.layout),12)
    start = box(3,'모델 주행 시작',['교차로 2 m 전','20° 회전 후','같은 장면만 비교'],
                2 if args.shared_only else int(args.partial),16)
    geometry = label(fields,'',9,blue,True)
    geometry.grid(row=2,column=0,columnspan=4,sticky='w',pady=(9,0))
    def refresh_road(event=None):
        kph = SPEEDS[speed.current()]
        if kph>40 and direction.get()!='좌회전':
            if event and event.widget==direction:
                speed.current(SPEEDS.index(40))
                kph = 40
            else:
                direction.set('좌회전')
        road = list(LAYOUTS)[layout.current()]
        radii = [corner_for(side,kph,road)+(7 if side==1 else 0) for side in DIRECTIONS[direction.get()]]
        description = '   /   '.join(f"{'좌' if side==1 else '우'} {r:g} m"
                                     for side,r in zip(DIRECTIONS[direction.get()],radii))
        hard = (kph/3.6)**2/min(radii)>6.
        geometry.config(text='차로 반경   '+description+('     ·     급회전 한계 시험' if hard else '     ·     좌 최대 60, 우 최대 40 km/h'),
                        fg='#9d4615' if hard else blue)
    for control in (direction,speed,layout):
        control.bind('<<ComboboxSelected>>',refresh_road)
    refresh_road()
    method=label(fields,'',9,muted)
    method.grid(
        row=3,column=0,columnspan=4,sticky='w',pady=(6,0))
    label(fields,'경로 재학습은 원본을 보존하고 별도 가중치를 학습한 뒤 비교합니다.',9,muted).grid(
        row=4,column=0,columnspan=4,sticky='w')
    foot = tk.Frame(win,bg=win['bg'])
    foot.pack(fill='x',padx=23,pady=(13,20))
    status = label(foot,'',10,ink,True,wraplength=510,justify='left')
    status.pack(fill='x')
    bar = ttk.Progressbar(foot,maximum=100)
    bar.pack(fill='x',pady=(7,14))
    options, process, tmp, closing, viewer = [],None,None,False,None

    def describe(event=None):
        if not options:
            method.config(text='')
            train.config(state='disabled')
            return
        c = options[model.current()]
        default = next(o for o in options if o.key!='path')
        train.config(state='normal' if c.name=='결합' and c.key in ('path',default.key) else 'disabled')
        method.config(text=('콤마와 재학습 전후 모델의 1초 예측을 같은 방식으로 따라갑니다. 조향 보정은 꺼집니다.'
                            if c.key=='path' else '콤마와 자동학습 원본을 비교한 뒤 카메라 조향 보정도 따로 시험합니다.'))
        extra = f'   ·   가상 {c.views:,}건' if c.views else ''
        info.config(text=f'TurnLab {c.version}   ·   회전 {c.turns}건   ·   {c.samples:,}시점{extra}   ·   원본 판정  {c.status}\n{c.folder}')

    def select(folder=None):
        nonlocal options
        options = []
        model.set('')
        try:
            path = folder or args.home
            options = choices(path if (path/'summary.json').is_file() else latest(path))
            model['values'] = [x.label for x in options]
            index = next((i for i,o in enumerate(options) if o.key==args.model),0)
            model.current(index)
            status.config(text='준비 완료   ·   개인 학습 파일은 이 PC에서만 사용합니다.')
        except Exception as e:
            model['values'] = []
            info.config(text='자동수집 폴더 또는 완료된 학습결과 폴더를 선택하세요.')
            status.config(text=f'불러오기 확인 필요   {e}')
        launch.config(state='normal' if options else 'disabled')
        describe()

    def browse_folder():
        folder = filedialog.askdirectory(title='자동학습 폴더 선택',initialdir=args.home)
        if folder:
            select(Path(folder))

    def latest_report():
        reports = sorted(args.output.glob('*/시뮬레이션.html'))
        if reports:
            os.startfile(reports[-1])
        else:
            messagebox.showinfo('최근 결과','저장된 비교 결과가 없습니다.')

    def stop():
        if process:
            (Path(tmp.name)/'cancel').touch()
            launch.config(state='disabled',text='중지 중')

    def poll():
        nonlocal process,tmp,viewer
        code = process.poll()
        try:
            state = json.loads((Path(tmp.name)/'progress').read_text(encoding='utf8'))
        except (OSError,ValueError):
            state = {}
        if state:
            bar['value'] = state.get('percent',0)
            status.config(text=state['message'])
        if code is None:
            win.after(250,poll)
            return
        process = None
        viewer.win.destroy()
        viewer = None
        watch.pack_forget()
        train.pack(side='right',padx=5)
        tmp.cleanup()
        tmp = None
        if closing:
            win.destroy()
            return
        for box in (model,speed,direction,layout,start):
            box.config(state='readonly')
        for b in (browse,link,launch):
            b.config(state='normal')
        launch.config(text='비교 시작',command=begin)
        if training and options:
            select(options[model.current()].folder)
            if options and options[0].key=='path':
                model.current(0)
        describe()
        if code==0 and state.get('report'):
            status.config(text=state['message'])
            os.startfile(state['report'])
        elif not state.get('cancelled'):
            status.config(text='시험 중단   ·   '+state.get('message','그래픽 드라이버와 실행 파일을 확인하세요.'))

    training = False
    def begin(fit=False):
        nonlocal process,tmp,viewer,training
        training = fit
        c = options[model.current()]
        tmp = tempfile.TemporaryDirectory(prefix='K5-MetaDrive-')
        cmd = [sys.executable] + ([] if FROZEN else [str(Path(__file__).resolve())])
        cmd += ['--run','--result',str(c.folder),'--model',c.key,'--expect',c.digest,'--direction',direction.get(),
                '--speed',str(SPEEDS[speed.current()]),'--job',tmp.name,'--output',str(args.output),'--comma',str(args.comma)]
        cmd += ['--preview','--layout',list(LAYOUTS)[layout.current()]]+[[],['--partial'],['--shared-only']][start.current()]
        if fit:
            cmd.append('--train')
        try:
            process = subprocess.Popen(cmd,creationflags=subprocess.CREATE_NO_WINDOW,stdin=subprocess.DEVNULL,
                                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except OSError as e:
            tmp.cleanup()
            status.config(text=str(e))
            return
        bar['value'] = 0
        status.config(text='시뮬레이터를 준비하고 있습니다.')
        for f in (model,speed,direction,layout,start,browse,link,train):
            f.config(state='disabled')
        launch.config(text='중지',command=stop)
        train.pack_forget()
        viewer = LiveView(win,Path(tmp.name),fit)
        watch.pack(side='right',padx=7)
        win.after(250,poll)

    def close():
        nonlocal closing
        if process:
            closing = True
            stop()
        else:
            win.destroy()
    launch = button(foot,'비교 시작',begin,True)
    launch.pack(side='right')
    watch = button(foot,'실시간 보기',lambda:viewer.show())
    train = button(foot,'경로 재학습',lambda:begin(True))
    train.pack(side='right',padx=5)
    model.bind('<<ComboboxSelected>>',describe)
    button(foot,'최근 결과',latest_report).pack(side='left')
    button(foot,'저장 폴더',lambda:(args.output.mkdir(parents=True,exist_ok=True),os.startfile(args.output))).pack(side='left',padx=7)
    win.protocol('WM_DELETE_WINDOW',close)
    select(args.result)
    if args.watch and options:
        win.after(300,lambda:begin(args.train))
    win.mainloop()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run',action='store_true')
    p.add_argument('--watch',action='store_true',help='실시간 비교 창으로 바로 시작')
    p.add_argument('--train',action='store_true',help='수동 조향 기록과 별도 교차로로 경로 재학습 후 비교')
    p.add_argument('--preview',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--home',type=Path,default=HOME)
    p.add_argument('--result',type=Path)
    p.add_argument('--comma',type=Path,default=ROOT/'models'/ONNX)
    p.add_argument('--model',choices=('auto','path','candidate','base'),default='auto')
    p.add_argument('--direction',choices=DIRECTIONS,default='양방향')
    p.add_argument('--speed',type=int,choices=SPEEDS,default=18)
    p.add_argument('--layout',choices=LAYOUTS,default='auto')
    p.add_argument('--partial',action='store_true')
    p.add_argument('--shared-only',action='store_true')
    p.add_argument('--output',type=Path,default=DATA)
    p.add_argument('--job',type=Path,help=argparse.SUPPRESS)
    p.add_argument('--expect',help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.run:
        # The MetaDrive asset loader creates transient .bam files on each reset.
        previous = tempfile.tempdir
        with tempfile.TemporaryDirectory(prefix='K5-render-') as cache:
            try:
                tempfile.tempdir = cache
                return worker(args)
            finally:
                tempfile.tempdir = previous
    gui(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
