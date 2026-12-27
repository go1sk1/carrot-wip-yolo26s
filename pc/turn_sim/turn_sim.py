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
from live_view import LiveView, Publisher

FROZEN = getattr(sys,'frozen',False)
ROOT = Path(sys.executable if FROZEN else __file__).resolve().parent
HOME = Path('E:/K5-TurnLab')
DATA = ROOT/'시뮬레이션결과'
SPEEDS = (12,15,18,20,24)
DIRECTIONS = {'양방향':(1,-1),'좌회전':(1,),'우회전':(-1,)}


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
        options = choices(args.result or latest(args.home))
        choice = options[0] if args.model=='auto' else next((x for x in options if x.key==args.model),None)
        if not choice or (args.expect and args.expect != choice.digest):
            raise ValueError('선택한 자동학습 모델을 다시 확인하세요.')
        live = Publisher(args.job) if args.job and args.preview else None
        report = run(choice,args.comma,DIRECTIONS[args.direction],args.speed,args.partial,
                     not args.shared_only,args.output,lambda f,s:emit(percent=int(100*f),message=s),check,live)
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
        combo.grid(row=1,column=col,sticky='ew',padx=(0,12 if col<2 else 0))
        combo.current(default)
        fields.columnconfigure(col,weight=1)
        return combo
    direction = box(0,'방향',list(DIRECTIONS),list(DIRECTIONS).index(args.direction),10)
    speed = box(1,'목표 속도',[f'{v} km/h' for v in SPEEDS],SPEEDS.index(args.speed),10)
    start = box(2,'모델 주행 시작',['교차로 2 m 전','20° 회전 후','같은 장면만 비교'],
                2 if args.shared_only else int(args.partial),18)
    label(fields,'실시간으로 콤마와 자동학습 주행을 비교한 뒤 같은 학습본의 보정 전후를 봅니다.',9,muted).grid(
        row=2,column=0,columnspan=3,sticky='w',pady=(12,0))
    label(fields,'20° 회전 후 모드는 진입을 도와준 뒤 감기와 풀기를 비교합니다.',9,muted).grid(
        row=3,column=0,columnspan=3,sticky='w')
    foot = tk.Frame(win,bg=win['bg'])
    foot.pack(fill='x',padx=23,pady=(13,20))
    status = label(foot,'',10,ink,True,wraplength=510,justify='left')
    status.pack(fill='x')
    bar = ttk.Progressbar(foot,maximum=100)
    bar.pack(fill='x',pady=(7,14))
    options, process, tmp, closing, viewer = [],None,None,False,None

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
            c = options[index]
            info.config(text=f'TurnLab {c.version}   ·   회전 {c.turns}건   ·   {c.samples:,}시점   ·   분석 판정  {c.status}\n{c.folder}')
            status.config(text='준비 완료   ·   개인 학습 파일은 이 PC에서만 사용합니다.')
        except Exception as e:
            model['values'] = []
            info.config(text='자동수집 폴더 또는 완료된 학습결과 폴더를 선택하세요.')
            status.config(text=f'불러오기 확인 필요   {e}')
        launch.config(state='normal' if options else 'disabled')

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
        tmp.cleanup()
        tmp = None
        if closing:
            win.destroy()
            return
        for box in (model,speed,direction,start):
            box.config(state='readonly')
        for b in (browse,link,launch):
            b.config(state='normal')
        launch.config(text='비교 시작',command=begin)
        if code==0 and state.get('report'):
            os.startfile(state['report'])
        elif not state.get('cancelled'):
            status.config(text='시험 중단   ·   '+state.get('message','그래픽 드라이버와 실행 파일을 확인하세요.'))

    def begin():
        nonlocal process,tmp,viewer
        c = options[model.current()]
        tmp = tempfile.TemporaryDirectory(prefix='K5-MetaDrive-')
        cmd = [sys.executable] + ([] if FROZEN else [str(Path(__file__).resolve())])
        cmd += ['--run','--result',str(c.folder),'--model',c.key,'--expect',c.digest,'--direction',direction.get(),
                '--speed',str(SPEEDS[speed.current()]),'--job',tmp.name,'--output',str(args.output),'--comma',str(args.comma)]
        cmd += ['--preview']+[[],['--partial'],['--shared-only']][start.current()]
        try:
            process = subprocess.Popen(cmd,creationflags=subprocess.CREATE_NO_WINDOW,stdin=subprocess.DEVNULL,
                                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except OSError as e:
            tmp.cleanup()
            status.config(text=str(e))
            return
        bar['value'] = 0
        status.config(text='시뮬레이터를 준비하고 있습니다.')
        for f in (model,speed,direction,start,browse,link):
            f.config(state='disabled')
        launch.config(text='중지',command=stop)
        viewer = LiveView(win,Path(tmp.name))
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
    button(foot,'최근 결과',latest_report).pack(side='left')
    button(foot,'저장 폴더',lambda:(args.output.mkdir(parents=True,exist_ok=True),os.startfile(args.output))).pack(side='left',padx=7)
    win.protocol('WM_DELETE_WINDOW',close)
    select(args.result)
    if args.watch and options:
        win.after(300,begin)
    win.mainloop()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run',action='store_true')
    p.add_argument('--watch',action='store_true',help='실시간 비교 창으로 바로 시작')
    p.add_argument('--preview',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--home',type=Path,default=HOME)
    p.add_argument('--result',type=Path)
    p.add_argument('--comma',type=Path,default=ROOT/'models'/ONNX)
    p.add_argument('--model',choices=('auto','candidate','base'),default='auto')
    p.add_argument('--direction',choices=DIRECTIONS,default='양방향')
    p.add_argument('--speed',type=int,choices=SPEEDS,default=18)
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
