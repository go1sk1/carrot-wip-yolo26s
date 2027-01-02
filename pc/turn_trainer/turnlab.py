"""K5 Turn Lab, native Windows desktop and batch entry point."""
from __future__ import annotations
import os
for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable]='1'
import argparse
import ctypes
from datetime import datetime
import json
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import archive
import auto_import as auto
import coach
import local_key
from pipeline import run, VERSION

FROZEN = getattr(sys,'frozen',False)
BASE = Path(sys.executable).parent if FROZEN else Path(os.environ.get(
    'TURNLAB_HOME',Path.home()/'K5-TurnLab'))
BG,INK,ACCENT,MUTED,LINE = '#eff4f6','#16343c','#08786e','#526b73','#d8e3e6'
WHITE = '#ffffff'


def latest(output):
    fusion_versions=('1.6.0','1.7.0','1.8.0','1.9.0','1.10.0','1.11.0','1.12.0','1.12.1',
                     '1.13.0','1.13.1','1.13.2','1.13.3','1.14.0','1.15.0','1.16.0','1.17.0','1.18.0',VERSION)
    sequence_versions=('1.2.0','1.3.0','1.3.1','1.4.0','1.5.0',*fusion_versions)
    paths=sorted(output.glob("*/summary.json"),reverse=True)
    for f in paths:
        if not f.parent.name.startswith('20') or not all((f.parent/k).is_file() for k in ('결과.html','turn_model.npz')):
            continue
        try:
            data=json.loads(f.read_text(encoding='utf-8'))
            if data.get('version') in sequence_versions and not (f.parent/'cnn_gru.npz').is_file():
                continue
            if data.get('version') in fusion_versions and not all((f.parent/k).is_file() for k in ('fusion.npz','vehicle_mlp.npz')):
                continue
            if data.get('supplement',{}).get('ready') and not all((f.parent/k).is_file()
                    for k in ('hybrid_residual.npz','보정비교.html','보정비교.csv')):
                continue
            if data.get('version') in ('1.0.0','1.1.0',*sequence_versions):
                return f.parent,data
        except (ValueError,OSError):
            pass
    return None,None


def write_settings(path,obj):
    tmp=path.with_suffix('.new')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp.replace(path)


def open_path(path):
    try:
        os.startfile(str(path.resolve()))
    except OSError as exc:
        messagebox.showerror("열기 실패",str(exc))


def label(parent,text='',size=10,fg=INK,bold=False,**kw):
    return tk.Label(parent,text=text,font=('Malgun Gothic',size,'bold' if bold else 'normal'),
                    fg=fg,bg=parent.cget('bg'),anchor='w',**kw)


def button(parent,text,fn,primary=False):
    return tk.Button(parent,text=text,command=fn,font=('Malgun Gothic',11 if primary else 10,'bold'),
                     fg=WHITE if primary else INK,bg=ACCENT if primary else '#e6eff1',
                     activebackground='#095c56' if primary else LINE,
                     activeforeground=WHITE if primary else INK,
                     cursor='hand2',relief='flat',bd=0,padx=16,pady=8)


class Window:
    def __init__(self,root,home=BASE):
        self.root=root
        self.home=home
        self.home.mkdir(parents=True,exist_ok=True)
        self.output=home/'학습결과'
        self.settings=home/'설정.json'
        self.folder,self.info=latest(self.output)
        try:
            cfg=json.loads(self.settings.read_text(encoding='utf-8'))
        except (OSError,ValueError):
            cfg={}
        self.custom=cfg.get('custom','')
        self.manual=tk.BooleanVar(value=cfg.get('manual',True))
        self.slow=tk.BooleanVar(value=cfg.get('slow',False))
        self.excluded=set(cfg.get('exclude',[]))
        self.busy=False
        self.closing=False
        self.msg=queue.Queue()
        self.cancel=threading.Event()
        root.title('K5 회전경로 학습기  ·  측면 끼어들기')
        root.configure(bg=BG)
        root.protocol('WM_DELETE_WINDOW',self.close)
        icon=Path(__file__).with_name('turn.ico')
        if icon.is_file():
            root.iconbitmap(default=str(icon))
        style=ttk.Style()
        style.theme_use('clam')
        style.configure("Turn.Horizontal.TProgressbar",troughcolor='#e2edef',
                        background='#16a093',borderwidth=0,lightcolor=ACCENT,darkcolor=ACCENT)
        bar=tk.Frame(root,bg='#133941',padx=26,pady=15)
        bar.pack(fill='x')
        label(bar,'K5   /   TURN LAB',15,'#79e2cf',True).pack(side='left')
        label(bar,'PC 녹화 학습   ·   v'+VERSION,10,'#d3e7e8').pack(side='right')
        self.auto_button=button(bar,'콤마 자동 수집',self.automatic,True)
        self.auto_button.configure(pady=4,padx=13)
        self.auto_button.pack(side='right',padx=20)
        review_button=button(bar,'AI 분석',self.coaching)
        review_button.configure(pady=4,padx=13)
        review_button.pack(side='right')
        self.cut_button=button(bar,'측면 끼어들기',self.cutin,True)
        self.cut_button.configure(pady=4,padx=13)
        self.cut_button.pack(side='right',padx=(0,12))
        self.sim_button=button(bar,'실측·가상 비교',self.simulations)
        self.sim_button.configure(pady=4,padx=12)
        self.sim_button.pack(side='right',padx=(0,12))
        self.body=tk.Frame(root,bg=BG,padx=24,pady=14)
        self.body.pack(fill='both',expand=True)
        heading=tk.Frame(self.body,bg=BG)
        heading.pack(fill='x')
        label(heading,'회전 경로와 핸들각 학습',18,INK,True).pack(side='left')
        self.loop_button=button(heading,'무한 시뮬레이션 학습',self.loop,True)
        self.loop_button.configure(pady=5,padx=14)
        self.loop_button.pack(side='right')
        label(self.body,'전방 곡률과 가감속으로 핸들 감기·풀기를 학습하고 회전이 부족한 장면을 찾습니다.',10,MUTED).pack(fill='x',pady=(1,10))
        first=self.card()
        row=tk.Frame(first,bg=WHITE)
        row.pack(fill='x')
        label(row,'녹화 위치',11,INK,True).pack(side='left')
        self.pick=button(row,'폴더 선택',self.browse)
        self.pick.pack(side='right',padx=(5,0))
        self.reset=button(row,'기본 위치',self.default)
        self.reset.pack(side='right')
        self.where=label(first,size=10,fg=ACCENT,wraplength=680,justify='left')
        self.where.pack(fill='x',pady=(3,9))
        self.show_path()
        self.options=[]
        row=tk.Frame(first,bg=WHITE)
        row.pack(fill='x')
        for text,var in [('조향 보조 꺼진 구간만',self.manual),('저속 · 연속 회전도 포함',self.slow)]:
            cb=tk.Checkbutton(row,text=text,variable=var,font=('Malgun Gothic',10),fg=INK,
                              bg=WHITE,activebackground=WHITE,highlightthickness=0,
                              padx=0,cursor='hand2',command=self.update_mode)
            cb.pack(side='left',padx=(0,20))
            self.options.append(cb)
        self.mode_note=label(first,size=9,fg='#936322',wraplength=680,justify='left')
        self.mode_note.pack(fill='x',pady=(3,0))
        self.update_mode()
        sec=self.card()
        row=tk.Frame(sec,bg=WHITE)
        row.pack(fill='x')
        self.start=button(row,'자동 학습 시작', self.train, True)
        self.start.pack(side='right',padx=(10,0))
        self.stop=button(row,'중지',self.interrupt)
        self.stop.pack(side='right')
        self.stop['state']='disabled'
        self.state=label(row,'준비 완료',11,INK,True)
        self.state.pack(side='left',fill='x',expand=True)
        self.progress=ttk.Progressbar(sec,maximum=100,style='Turn.Horizontal.TProgressbar')
        self.progress.pack(fill='x',pady=(10,4))
        device='GPU 가속 자동 선택' if os.environ.get('K5_TURN_DEVICE','auto').lower()=='auto' else 'CPU 전용'
        self.elapsed=label(sec,f'PC에서만 학습   ·   {device}   ·   학습에 쓰지 않은 주행으로 성능 비교',9,MUTED)
        self.elapsed.pack(fill='x')
        third=self.card()
        row=tk.Frame(third,bg=WHITE)
        row.pack(fill='x')
        self.source=ttk.Combobox(row,state='readonly',width=20,
                                 values=('콤마 자동 수집 결과','PC 폴더 학습 결과'))
        self.source.pack(side='left')
        self.source.bind('<<ComboboxSelected>>',lambda event:self.refresh_result(force=True))
        self.source.current(1)
        self.criterion=ttk.Combobox(row,state='readonly',width=18,
                                    values=('옆 방향 오차','핸들각 오차','동일 거리 오차','진행 방향 오차','같은 시각 위치 오차'))
        self.criterion.pack(side='left',padx=10)
        self.criterion.current(0)
        self.criterion.bind('<<ComboboxSelected>>',lambda event:self.display())
        self.when=label(row,size=9,fg=MUTED)
        self.when.pack(side='right')
        self.metric=[]
        cards=tk.Frame(third,bg=WHITE)
        cards.pack(fill='x',pady=8)
        for i,text in enumerate(['차량 MLP · 3초','광각 MLP · 3초','CNN+GRU · 3초','결합 · 3초']):
            cards.columnconfigure(i,weight=1,uniform='value')
            b=tk.Frame(cards,bg=('#eff4f6','#eff4f6','#e2edff','#dff4ef')[i],padx=10,pady=6)
            b.grid(row=0,column=i,sticky='ew',padx=(0,6 if i!=3 else 0))
            label(b,text,9,MUTED).pack(fill='x')
            n=label(b,'—',14,(INK,INK,'#245bbb',ACCENT)[i],True)
            n.pack(fill='x')
            self.metric.append(n)
        self.summary=label(third,size=10,fg=MUTED,wraplength=710,justify='left',height=2)
        self.summary.pack(fill='x',pady=(0,9))
        row=tk.Frame(third,bg=WHITE)
        row.pack(fill='x')
        self.view=button(row,'결과 보기',self.report,True)
        self.view.pack(side='left')
        self.movie=button(row,'비교 영상 만들기',self.video)
        self.movie.pack(side='left',padx=(8,0))
        self.choose=button(row,'학습 제외 설정',self.exclusions)
        self.choose.pack(side='left',padx=8)
        self.files=button(row,'결과 폴더',self.history)
        self.files.pack(side='left')
        button(row,'사용 방법',self.help).pack(side='right')
        self.refresh_result(force=True,initial=True)
        root.after(3000,self.watch_result)
        root.update_idletasks()
        root.minsize(root.winfo_reqwidth(),root.winfo_reqheight())
        scale=root.winfo_fpixels('1i')/96
        width=max(root.winfo_reqwidth(),int(812*scale))
        root.geometry(f'{width}x{root.winfo_reqheight()+8}')
        root.after(140,self.poll)
        try:
            if auto.profile(home).get('enabled') is True:
                auto.launch(home)
        except (KeyError,ValueError,OSError):
            self.auto_button.configure(text='자동 수집 설정 확인')

    def simulations(self):
        import simulation_panel
        simulation_panel.Panel(self)

    def loop(self):
        import loop_panel
        panel=getattr(self,'loop_panel',None)
        if panel and panel.top.winfo_exists():
            panel.top.deiconify()
            panel.top.lift()
            return
        self.loop_panel=loop_panel.Panel(self.root,self.home)

    def cutin(self):
        import cutin_ui
        cutin_ui.Panel(self)

    def coaching(self):
        pop=tk.Toplevel(self.root,bg=BG,padx=22,pady=16)
        pop.title('AI 분석 · API 크레딧 전용')
        pop.transient(self.root)
        pop.grab_set()
        top=tk.Frame(pop,bg=BG)
        top.pack(fill='x')
        label(top,'AI 분석과 재학습',15,INK,True).pack(side='left')
        on=tk.BooleanVar(value=coach.enabled(self.home))
        def save_setting():
            cfg=auto.read_json(self.home/coach.CONFIG)
            cfg.update(enabled=on.get())
            auto.write_json(self.home/coach.CONFIG,cfg)
        tk.Checkbutton(top,text='학습 후 자동 분석',variable=on,command=save_setting,bg=BG,
                       activebackground=BG,fg=ACCENT,font=('Malgun Gothic',10,'bold')).pack(side='right')
        label(pop,'검증 통계만 OpenAI Responses API에 보냅니다. 키가 없으면 분석은 대기합니다.',10,MUTED).pack(fill='x',pady=(4,10))
        box=tk.Frame(pop,bg=WHITE,padx=14,pady=12)
        box.pack(fill='x')
        key_status=label(box,'API 키 등록',11,INK,True)
        key_status.pack(fill='x')
        row=tk.Frame(box,bg=WHITE)
        row.pack(fill='x',pady=8)
        secret=tk.Entry(row,show='●',font=('Segoe UI',12),width=30,exportselection=False)
        secret.pack(side='left',fill='x',expand=True,ipady=5,padx=(0,8))
        def present():
            try:
                registered=bool(local_key.read())
                key_status.configure(text='API 키 등록   ·   '+('저장됨' if registered else '등록 대기'),fg=ACCENT)
            except OSError:
                key_status.configure(text='Windows 자격 증명 관리자 확인 필요',fg='#99442e')
        def retry():
            if not local_key.read():
                secret.focus_set()
                present()
                return
            if not coach.enabled(self.home):
                messagebox.showinfo('분석 꺼짐','학습 후 자동 분석을 켜 주세요.',parent=pop)
                return
            cmd=[sys.executable]
            if not FROZEN:
                cmd.append(str(Path(__file__)))
            subprocess.Popen(cmd+['--review-pending','--home',str(self.home)],
                             creationflags=subprocess.CREATE_NO_WINDOW,stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        def register():
            try:
                local_key.store(secret.get())
                secret.delete(0,'end')
                on.set(True)
                save_setting()
                present()
                retry()
            except (OSError,ValueError) as exc:
                messagebox.showwarning('API 키 등록',str(exc),parent=pop)
        def forget():
            if messagebox.askyesno('키 삭제','이 PC에서 학습기 전용 API 키를 지울까요? OpenAI의 키는 유지됩니다.',parent=pop):
                local_key.forget()
                secret.delete(0,'end')
                present()
        button(row,'저장 및 분석',register,True).pack(side='left')
        button(row,'키 삭제',forget).pack(side='right',padx=(8,0))
        label(box,'이 PC의 Windows 자격 증명 관리자에 저장합니다. 저장 시 대기 중인 분석이 시작됩니다.',9,MUTED).pack(fill='x')
        present()
        panels=[]
        for title,root in review_roots(self.home):
            panel=tk.Frame(pop,bg=WHITE,padx=14,pady=10)
            panel.pack(fill='x',pady=(9,0))
            row=tk.Frame(panel,bg=WHITE)
            row.pack(fill='x')
            label(row,title,11,INK,True).pack(side='left')
            def view(root=root):
                folder,_=coach.latest(root)
                if folder and coach.completed(folder):
                    open_path(folder/coach.RESULT/coach.REPORT)
            btn=button(row,'개선 결과 보기',view)
            btn.pack(side='right')
            note=label(panel,'',10,ACCENT,wraplength=545,justify='left')
            note.pack(fill='x',pady=(5,0))
            panels.append((root,btn,note))
        def update():
            for root,btn,note in panels:
                try:
                    folder,state=coach.latest(root)
                    done=folder and coach.completed(folder)
                    note['text']=state.get('message','새 학습 결과를 기다립니다.')
                    btn['state']='normal' if done else 'disabled'
                except (ValueError,OSError):
                    note['text']='저장 위치 확인 필요'
            pop.after(1400,update)
        row=tk.Frame(pop,bg=BG)
        row.pack(fill='x',pady=(12,0))
        button(row,'대기 분석 재시도',retry).pack(side='left')
        button(row,'닫기',pop.destroy).pack(side='right')
        label(pop,'API 사용료가 발생할 수 있습니다. 후보는 PC에만 저장되며 젯슨에 자동 적용되지 않습니다.',9,MUTED).pack(fill='x',pady=(10,0))
        update()

    def automatic(self):
        import front_capture
        try:
            cfg=auto.profile(self.home)
            if not cfg:
                messagebox.showinfo('콤마 자동 수집','연결 설정이 없습니다. 사용 방법의 자동 수집 항목을 확인하세요.')
                return
        except (ValueError,OSError,KeyError) as exc:
            messagebox.showerror('연결 설정 확인',str(exc))
            return
        store=Path(cfg['store'])
        pop=tk.Toplevel(self.root,bg=BG,padx=22,pady=19)
        pop.title('콤마 자동 수집 · 주행 학습')
        pop.transient(self.root)
        pop.grab_set()
        enabled=tk.BooleanVar(value=cfg.get('enabled') is True)
        front=tk.BooleanVar(value=cfg.get('front_turns') is True)
        def request():
            (self.home/auto.REQUEST).touch()
            auto.launch(self.home)
        def toggle():
            try:
                current=auto.profile(self.home)
                current['enabled']=enabled.get()
                current['front_turns']=front.get()
                auto.write_json(self.home/auto.PROFILE,current)
                if enabled.get():
                    request()
            except (OSError,KeyError,ValueError) as exc:
                messagebox.showerror('설정 확인',str(exc),parent=pop)
        top=tk.Frame(pop,bg=BG)
        top.pack(fill='x')
        label(top,'콤마 자동 수집',16,INK,True).pack(side='left')
        tk.Checkbutton(top,text='자동 수집 켜기',variable=enabled,command=toggle,bg=BG,fg=ACCENT,
                       activebackground=BG,font=('Malgun Gothic',11,'bold'),cursor='hand2').pack(side='right')
        label(pop,'회전 학습은 상시조향을 끈 주행만 사용합니다. 끼어들기는 별도 메뉴에서 설정합니다.',10,MUTED).pack(fill='x',pady=(6,2))
        extra=tk.Frame(pop,bg=BG)
        extra.pack(fill='x',pady=(2,8))
        tk.Checkbutton(extra,text='수동 회전 구간의 일반 전방 영상도 저장',variable=front,command=toggle,
                       bg=BG,fg=INK,activebackground=BG,font=('Malgun Gothic',10,'bold'),
                       cursor='hand2').pack(side='left')
        front_dir=store/front_capture.FOLDER
        front_files=button(extra,'일반 전방 폴더',lambda:open_path(front_dir))
        front_files.pack(side='right')
        label(pop,'진입 3.2초 전부터 종료 2초 뒤까지 겹치는 원본 파일을 분 단위로 보관합니다.',10,MUTED).pack(fill='x',pady=(0,10))
        def panel(title):
            box=tk.Frame(pop,bg=WHITE,padx=16,pady=12)
            box.pack(fill='x',pady=(0,10))
            label(box,title,10,MUTED).pack(fill='x')
            a=label(box,size=12,fg=ACCENT,bold=True,wraplength=540,justify='left')
            a.pack(fill='x',pady=(4,5))
            b=label(box,size=10,fg=INK,wraplength=540,justify='left')
            b.pack(fill='x')
            return a,b
        msg,history=panel('연결 상태   /   약 2분마다 확인')
        result,folder=panel('회전 모델 4개 자동 학습   /   조향 보조 꺼짐 기록만')
        row=tk.Frame(pop,bg=BG)
        row.pack(fill='x',pady=(6,0))
        check=button(row,'지금 확인',request,True)
        check.pack(side='left')
        def show_report():
            path,_=latest(store/'학습결과')
            if path:
                open_path(path/'결과.html')
        report=button(row,'자동 결과 보기',show_report)
        report.pack(side='left',padx=8)
        files=button(row,'수집 폴더',lambda:open_path(store))
        files.pack(side='left')
        button(row,'닫기',pop.destroy).pack(side='right')
        def refresh():
            try:
                state=auto.read_json(self.home/auto.STATUS)
                live=auto.active(self.home)
                msg['text']=('자동 수집 꺼짐' if not enabled.get() else
                             state.get('message','시작하는 중') if live else '대기 프로그램 정지 · 지금 확인을 누르세요')
                check['state']='normal' if enabled.get() else 'disabled'
                totals=state.get('total',{})
                history['text']=(f"최근 확인   {state.get('checked','—')}   ·   {state.get('via','연결 대기')}\n"
                                 f"누적 수집 {totals.get('off',0)}개   ·   상시조향 켜짐 {totals.get('on',0)}개   ·   "
                                 f"녹화 완료 미확인 {state.get('pending',0)}개\n"
                                 f"최근 복사   {state.get('last_copy','—')}")
                if front.get():
                    history['text']+='\n'+state.get('front',{}).get('summary','일반 전방 · 다음 수집 때 확인')
                front_files['state']='normal' if front_dir.is_dir() else 'disabled'
                result['text']=state.get('training','조건에 맞는 수동 주행을 기다립니다.')
                path,data=latest(store/'학습결과')
                folder['text']=str(store)+'   ·   '+('최근 결과 '+data['when'] if data else '아직 결과 없음')
                files['state']='normal' if store.is_dir() else 'disabled'
                report['state']='normal' if path else 'disabled'
            except (ValueError,OSError,KeyError) as exc:
                msg['text']=str(exc)
            pop.after(1500,refresh)
        refresh()

    def card(self):
        frame=tk.Frame(self.body,bg=WHITE,highlightbackground=LINE,highlightthickness=1,padx=17,pady=11)
        frame.pack(fill='x',pady=(0,10))
        return frame

    def refresh_result(self,force=False,initial=False):
        enabled=False
        try:
            cfg=auto.profile(self.home)
            store=Path(cfg['store']) if cfg else None
            enabled=bool(cfg and cfg.get('enabled'))
            stamp=(store/auto.TRAIN).stat().st_mtime_ns if store and (store/auto.TRAIN).is_file() else None
        except (KeyError,OSError,ValueError):
            store,stamp=None,None
        marker=(store,stamp)
        if not force and marker==self.last_auto:
            return
        self.last_auto=marker
        auto_folder,auto_info=latest(store/'학습결과') if store else (None,None)
        if initial:
            if (auto_folder and (not self.folder or auto_folder.name>=self.folder.name)) or (enabled and not self.folder):
                self.source.current(0)
        elif not force and auto_folder and (not self.folder or auto_folder.name>self.folder.name):
            self.source.current(0)
        if self.source.current()==0:
            self.folder,self.info=auto_folder,auto_info
        elif force:
            self.folder,self.info=latest(self.output)
        self.display()

    def watch_result(self):
        if not self.busy:
            self.refresh_result()
        self.root.after(3000,self.watch_result)

    def display(self):
        for b in (self.view,self.choose,self.files):
            b['state']='normal' if self.info and not self.busy else 'disabled'
        present=bool(self.info and self.info.get('comparison',{}).get('geometry'))
        self.criterion['state']='readonly' if present and not self.busy else 'disabled'
        self.movie['state']=('normal' if present and not self.busy and self.info.get('replay')
                             and self.info['comparison']['samples'] else 'disabled')
        if not self.info:
            self.when['text']=''
            for item in self.metric:
                item['text']='—'
            self.summary['text']='이 위치에 완료된 학습 결과가 없습니다. 위 목록에서 다른 결과를 선택할 수 있습니다.'
            return
        s=self.info
        label=s.get('compute',{}).get('label')
        self.when['text']=(label+'    ·    ' if label else '')+s['when']
        pair=s['comparison']
        comp=pair if present and pair['samples'] else s.get('full',pair)
        if not present:
            self.criterion.current(4)
        elif getattr(self,'old_report',False):
            self.criterion.current(0)
        self.old_report=not present
        index=self.criterion.current()
        def error(key):
            if index==1:
                wheel=comp.get('wheel_common' if comp.get('wheel_samples') else 'wheel',{})
                seq=wheel.get(key)
                return f"{seq[-1]:.1f}°" if seq and seq[-1] is not None else '—'
            if index==4:
                seq=comp.get(key)
            else:
                metric=('lateral_m','','equal_distance_m','longitudinal_m')[index]
                seq=comp['geometry']['paths'].get(key,{}).get(metric)
            return f"{seq[-1]:.2f} m" if seq and seq[-1] is not None else '—'
        for b,key in zip(self.metric,('motion','ai','cnn_gru','fusion')):
            b['text']=error(key)
        note='이전 버전 · 다시 학습하면 새 지표를 비교합니다.'
        if present:
            note=f"{s['routes']}개 주행 분리 검증" if s['folds'] else '예비 결과 · 다음 주행에서 검증합니다.'
        count=pair['samples']
        if index==1:
            count=pair.get('wheel_samples',0)
        elif index!=4:
            count=pair['geometry']['distance_n' if index==2 else 'lateral_n'][-1]
        caption='콤마 환산' if index==1 else '콤마'
        details=(f"동시 기록 {count:,}개  ·  {caption} {error('comma')}  ·  결합 {error('fusion')}"
                 if count else '콤마와 비교할 기록이 없어 PC 모델만 표시합니다.')
        if index!=1 and pair.get('wheel_common',{}).get('fusion'):
            details+=f"  ·  결합 핸들각 오차 {pair['wheel_common']['fusion'][-1]:.1f}°"
        direction=pair.get('direction_common',{})
        study=s.get('supplement',{})
        if index==1 and study.get('ready'):
            m=study['groups']['main']
            err=m['mae']
            details=(f"3초 오차 {m['n']}장 · 콤마 환산 {err['comma'][-1]:.1f}° · 독립 결합 {err['independent'][-1]:.1f}°"
                     f" · 운전자 추정 {err['paired'][-1]:.1f}° · 가상 추가 {m['changed']}장")
        elif index==1 and count and all(k in direction for k in ('legacy','fusion')):
            before=direction['legacy']['opposite'][-1]
            after=direction['fusion']['opposite'][-1]
            details+=f"  ·  반대 예측(±10°) 기존 {before} → 결합 {after}시점"
        self.summary['text']=(f"좌회전 {s['left']}건 · 우회전 {s['turns']-s['left']}건 · {s['samples']:,}시점 · 보조 포함 {s['assist']}건 · {note}\n"
                              +(details if s.get('folds') and 'fusion' in comp else '결과 보기에서 회전별 기록을 확인하세요.'))

    def report(self):
        if self.folder:
            open_path(self.folder/'결과.html')

    def history(self):
        open_path(self.folder.parent if self.folder else self.output)

    def show_path(self):
        self.where['text']=self.custom or '   +   '.join(str(p) for p in archive.DEFAULTS)

    def browse(self):
        p=filedialog.askdirectory(title='주행 자료가 들어 있는 폴더 선택',mustexist=True)
        if p:
            self.custom=p
            self.show_path()

    def default(self):
        self.custom=''
        self.show_path()

    def update_mode(self):
        text='실제 조향 보조와 토크가 꺼진 기록만 사용합니다.' if self.manual.get() else '기존 녹화를 위해 조향 보조가 섞인 기록도 학습합니다.'
        if self.slow.get():
            text+='  주차장도 포함될 수 있습니다.'
        if self.excluded:
            text+=f'  직접 제외 {len(self.excluded)}건'
        self.mode_note['text']=text

    def save(self):
        write_settings(self.settings,dict(custom=self.custom,manual=self.manual.get(),
                                          slow=self.slow.get(),exclude=sorted(self.excluded)))

    def help(self):
        file=Path(__file__).with_name('guide.txt')
        if file.is_file():
            open_path(file)
        else:
            messagebox.showinfo("사용 방법","기본 위치에서 자동 학습 시작을 누릅니다. 완료 후 결과 보기를 선택하세요.")

    def exclusions(self):
        if not self.info or self.busy:
            return
        pop=tk.Toplevel(self.root,bg=BG)
        pop.title('다음 학습에서 제외할 회전 선택')
        pop.transient(self.root)
        pop.grab_set()
        label(pop,'선택한 장면을 다음 학습에서 제외합니다. 원본은 그대로 유지됩니다.',10,INK,True).pack(padx=20,pady=14)
        box=tk.Frame(pop,bg=BG)
        box.pack(fill='both',expand=True,padx=16)
        lb=tk.Listbox(box,selectmode=tk.MULTIPLE,exportselection=False,font=('Malgun Gothic',10),
                      activestyle='none',selectbackground='#a94a37',selectforeground=WHITE,width=70,height=16)
        scroll=ttk.Scrollbar(box,command=lb.yview)
        scroll.pack(side='right',fill='y')
        lb.configure(yscrollcommand=scroll.set)
        lb.pack(fill='both',expand=True)
        keys=[]
        for row in self.info['records']:
            keys.append(row['key'])
            state=row['reason'] or row['mode']
            lb.insert('end',f"  #{row['id']:02d}     {row['direction']}      {row['speed']:.1f} km/h     {state}")
            if row['key'] in self.excluded:
                lb.selection_set(len(keys)-1)
        def apply():
            self.excluded.difference_update(keys)
            self.excluded.update(keys[i] for i in lb.curselection())
            self.update_mode()
            self.save()
            pop.destroy()
        button(pop,'설정 저장',apply,True).pack(side='right',padx=16,pady=12)
        button(pop,'모두 해제',lambda:lb.selection_clear(0,'end')).pack(side='left',padx=16,pady=12)

    def video(self):
        if self.busy or not self.folder:
            return
        folder=self.folder
        if self.source.current()==0:
            roots=[folder.parent.parent/'realdata']
        else:
            roots=[Path(self.custom)] if self.custom else archive.DEFAULTS
        def worker():
            try:
                import turn_video
                path=turn_video.export(folder,roots,lambda p,t:self.msg.put(('step',p,t)),self.cancel)
                self.msg.put(('video',path))
            except archive.Stop as exc:
                self.msg.put(('stop',str(exc)))
            except Exception as exc:
                self.msg.put(('error',str(exc),traceback.format_exc()))
        self.begin('비교 영상 만드는 중')
        threading.Thread(target=worker,daemon=False).start()

    def begin(self,title):
        self.busy=True
        self.cancel.clear()
        self.started=time.monotonic()
        self.state.configure(text=title,fg=INK)
        for widget in (self.start,self.reset,self.pick,self.cut_button,self.source,*self.options):
            widget.configure(state='disabled')
        self.display()
        self.stop['state']='normal'
        self.progress['value']=0

    def train(self):
        if self.busy:
            return
        self.save()
        roots=[Path(self.custom)] if self.custom else archive.DEFAULTS
        manual,slow,excluded=self.manual.get(),self.slow.get(),self.excluded.copy()
        self.begin('시작하는 중')
        def worker():
            try:
                res=run(roots,self.output,manual,slow,excluded,
                        lambda p,t:self.msg.put(('step',p,t)),self.cancel,coach_home=self.home)
                self.msg.put(('done',*res))
            except archive.Stop as exc:
                self.msg.put(('stop',str(exc)))
            except Exception as exc:
                self.msg.put(('error',str(exc),traceback.format_exc()))
        threading.Thread(target=worker,daemon=False).start()

    def interrupt(self):
        self.cancel.set()
        self.stop['state']='disabled'
        self.state['text']='중지하는 중'

    def poll(self):
        while not self.msg.empty():
            event,*args=self.msg.get_nowait()
            if event=='step':
                if not self.cancel.is_set():
                    self.progress['value'],self.state['text']=args
                continue
            self.busy=False
            if self.closing:
                self.root.destroy()
                return
            for b in (self.start,self.reset,self.pick,self.cut_button,*self.options):
                b['state']='normal'
            self.source['state']='readonly'
            self.stop['state']='disabled'
            if event=='video':
                self.state.configure(text='비교 영상 저장 완료',fg=ACCENT)
                self.elapsed['text']=str(args[0].name)+'   ·   결과 폴더에서 다시 열 수 있습니다.'
                open_path(args[0])
            elif event=='done':
                self.folder,self.info=args
                self.source.current(1)
                self.state['fg']=ACCENT
                self.elapsed['text']=f"완료까지 {time.monotonic()-self.started:.1f}초   ·   이전 학습자료 {self.info['reused']}건 재사용   ·   결과 보기에서 비교 가능"
            else:
                self.progress['value']=0
                self.state.configure(text='중지됨' if event=='stop' else '작업을 마치지 못했습니다',fg='#99442e')
                self.elapsed['text']='이전 학습 결과가 유지됩니다.'
                if event=='error':
                    messagebox.showwarning("자료 확인",args[0])
            self.display()
        if self.busy:
            self.elapsed['text']=f"{int(self.progress['value'])}%    ·    {int(time.monotonic()-self.started)}초 경과    ·    첫 분석에서는 영상 처리에 시간이 걸립니다."
        self.root.after(140,self.poll)

    def close(self):
        if self.busy:
            if not messagebox.askyesno("학습 중지","진행 중인 작업을 중지하고 닫을까요?"):
                return
            self.closing=True
            self.interrupt()
        else:
            self.save()
            self.root.destroy()


def review_roots(home):
    try:
        cfg=auto.profile(home)
        if cfg:
            yield '콤마 자동 수집',Path(cfg['store'])/'학습결과'
    except (KeyError,OSError,ValueError):
        pass
    yield 'PC 폴더 학습',home/'학습결과'
    import cutin
    yield cutin.TITLE,cutin.output(home)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train',action='store_true')
    p.add_argument('--video',type=Path,help='학습 결과 폴더에서 콤마와 결합 모델의 비교 MP4 만들기')
    p.add_argument('--cutin',action='store_true')
    p.add_argument('--cutin-ui',action='store_true')
    p.add_argument('--offline',action='store_true')
    p.add_argument('--watch',action='store_true')
    p.add_argument('--sync-now',action='store_true')
    p.add_argument('--review-pending',action='store_true')
    p.add_argument('--input',type=Path,action='append')
    p.add_argument('--home',type=Path,default=BASE)
    p.add_argument('--manual',action='store_true')
    p.add_argument('--slow',action='store_true')
    p.add_argument('--log',type=Path)
    simulation=p.add_mutually_exclusive_group()
    for key in ('run','report','course','library','suite','balance','restore'):
        simulation.add_argument('--sim-'+key,type=Path,metavar='RESULT')
    p.add_argument('--course-json')
    p.add_argument('--sim-partial',action='store_true')
    p.add_argument('--sim-automatic',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--loop',choices=('ui','start','pause','report'),help='PC 전용 무한 시뮬레이션 학습')
    args=p.parse_args()
    if args.loop:
        if any(v for k,v in vars(args).items() if k not in ('home','loop')):
            p.error('무한 학습은 다른 실행 모드와 별도 프로세스로 시작하세요.')
        import loop_client
        return loop_client.command(args.loop,args.home.absolute())
    action=next((k for k in ('run','report','course','library','suite','balance','restore') if getattr(args,'sim_'+k)),None)
    if ((args.course_json or args.sim_partial) and action!='course') or (args.sim_automatic and action!='run'):
        p.error('가상 비교 실행 방식을 확인하세요.')
    if action:
        if any((args.video,args.watch,args.sync_now,args.review_pending,args.train,args.cutin,args.cutin_ui,
                args.input,args.manual,args.slow,args.log,args.offline)):
            p.error('가상 비교는 단독으로 실행하세요.')
        import simulation_job
        return simulation_job.worker(args.home.absolute(),getattr(args,'sim_'+action).absolute(),action,
                                     course=args.course_json,partial=args.sim_partial,automatic=args.sim_automatic)
    if args.video and (args.watch or args.sync_now or args.review_pending or args.train or args.cutin or args.cutin_ui):
        p.error('--video는 다른 작업과 함께 사용할 수 없습니다.')
    if args.offline and (not (args.train or args.cutin or args.video) or args.watch or args.sync_now or args.review_pending):
        p.error('--offline은 --train, --cutin 또는 --video 단독 실행에서 사용하세요.')
    if args.review_pending:
        for _,root in review_roots(args.home):
            folder,_=coach.latest(root)
            if folder:
                coach.process(args.home,folder,force=True)
        return 0
    if args.watch or args.sync_now:
        args.home.mkdir(parents=True,exist_ok=True)
        return auto.watch(args.home,once=args.sync_now)
    if args.train or args.cutin or args.video:
        def status(progress,text):
            line=f"{datetime.now().isoformat(timespec='seconds')}   {progress}%  {text}"
            if args.log:
                with args.log.open('a',encoding='utf-8') as f:
                    f.write(line+'\n')
            if sys.stdout:
                print(line,flush=True)
        try:
            if args.video:
                import turn_video
                roots=args.input or [args.video.resolve().parent.parent/'realdata',*archive.DEFAULTS]
                folder=turn_video.export(args.video,roots,status)
            elif args.cutin:
                import cutin
                folder,_=cutin.run(args.home,args.input,log=status,offline=args.offline)
            else:
                folder,_=run(args.input or archive.DEFAULTS,args.home/'학습결과',
                             manual=args.manual,slow=args.slow,log=status,coach_home=None if args.offline else args.home)
            status(100,str(folder))
        except Exception:
            status(-1,traceback.format_exc())
            return 1
    else:
        if os.name=='nt':
            ctypes.windll.user32.SetProcessDPIAware()
        root=tk.Tk()
        app=Window(root,args.home)
        if args.cutin_ui:
            root.after(160,app.cutin)
        root.mainloop()
    return 0


if __name__=='__main__':
    raise SystemExit(main())
