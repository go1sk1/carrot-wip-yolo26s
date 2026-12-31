"""Local control and progress for continuous PC simulation."""
from __future__ import annotations

import ctypes
from datetime import datetime
import os
from pathlib import Path
import time
import tkinter as tk
from tkinter import messagebox

import loop_client as client
import loop_data as data
import loop_stats as stats
import loop_store as store
import simulation_link as link

BG='#eef4f5'
INK='#173a41'
MUTED='#546e76'
WHITE='#ffffff'
TEAL='#007669'
DARK='#103840'


def frame(parent,bg=WHITE,**kw):
    return tk.Frame(parent,bg=bg,**kw)


def label(parent,text,size=10,color=INK,bold=False,**kw):
    return tk.Label(parent,text=text,font=('Malgun Gothic',size,'bold' if bold else 'normal'),
                    anchor='w',bg=parent.cget('bg'),fg=color,**kw)


def button(parent,text,fn,main=False):
    return tk.Button(parent,text=text,font=('Malgun Gothic',10,'bold'),padx=15,pady=8,
                     command=fn,relief='flat',borderwidth=0,cursor='hand2',
                     bg=TEAL if main else '#deeaec',fg=WHITE if main else INK,
                     activebackground=DARK,activeforeground=WHITE,disabledforeground='#9eafaf')


def clock(t):
    return datetime.fromtimestamp(t).strftime('%m/%d  %H:%M:%S')


class Panel:
    def __init__(self,parent,home):
        self.home=Path(home).absolute()
        self.root=data.directory(self.home)
        self.top=top=tk.Toplevel(parent) if parent else tk.Tk()
        top.title('K5 Turn Lab  ·  무한 시뮬레이션 학습')
        top.configure(bg=BG)
        try:
            top.iconbitmap(str(Path(__file__).with_name('turn.ico')))
        except tk.TclError:
            pass
        self.proc=None
        self.started=0.
        self.requested=None
        self.polling=None
        self.width=round(top.winfo_fpixels('1i')*7.75)
        header=frame(top,DARK,padx=24,pady=15)
        header.pack(fill='x')
        label(header,'K5   /   TURN LAB',11,'#90e4d2',True).pack(side='left')
        label(header,'PC 단독 실행   ·   차량 전송 없음',10,'#d0e7e8').pack(side='right')
        body=frame(top,BG,padx=24,pady=16)
        body.pack(fill='both',expand=True)
        title=frame(body,BG)
        title.pack(fill='x')
        label(title,'무한 시뮬레이션 학습',18,INK,True).pack(side='left')
        self.mode=label(title,'준비',11,TEAL,True)
        self.mode.pack(side='right')
        self.explain=label(body,'',10,MUTED,wraplength=self.width,justify='left')
        self.explain.pack(fill='x',pady=(2,13))
        values=frame(body,BG)
        values.pack(fill='x')
        self.amount=[]
        for i,name in enumerate(('새 학습 코스','변형 코스','학습 시점','가중치 갱신')):
            values.grid_columnconfigure(i,weight=1,uniform='counter')
            item=frame(values,padx=13,pady=10)
            item.grid(row=0,column=i,sticky='nsew',padx=(0 if not i else 8,0))
            label(item,name,10,TEAL,True).pack(fill='x')
            number=label(item,'0',17,INK,True)
            number.pack(fill='x')
            self.amount.append(number)
        card=frame(body,padx=17,pady=14)
        card.pack(fill='x',pady=(13,0))
        bar=frame(card)
        bar.pack(fill='x')
        self.heading=label(bar,'독립 평가',13,INK,True)
        self.heading.pack(side='left')
        self.tested=label(bar,'평가 대기',9,MUTED)
        self.tested.pack(side='right')
        self.compare=[]
        for i,(name,color) in enumerate((('기준 V5','#c58635'),('선발 모델',TEAL))):
            row=frame(card)
            row.pack(fill='x',pady=4)
            label(row,name,width=11).pack(side='left')
            val=label(row,'—',11,color,True,width=11)
            val.configure(anchor='e')
            val.pack(side='right')
            progress=tk.Canvas(row,height=10,width=310,bg='#e5eff0',highlightthickness=0)
            progress.pack(side='left',expand=True,fill='x')
            shape=progress.create_rectangle(0,0,0,10,width=0,fill=color)
            self.compare.append((val,progress,shape))
        self.audit=label(card,'',10,INK,True,wraplength=self.width,justify='left')
        self.audit.pack(fill='x',pady=(6,1))
        label(card,'중심점 기준 가상 주행 결과입니다. 실제 조향 성능은 별도로 검증해야 합니다.',9,MUTED).pack(fill='x')
        self.status=label(body,'',10,INK,True,wraplength=self.width,justify='left')
        self.status.pack(fill='x',pady=(13,1))
        self.info=label(body,'',9,MUTED,wraplength=self.width,justify='left')
        self.info.pack(fill='x')
        actions=frame(body,BG)
        actions.pack(fill='x',pady=(15,4))
        self.start=button(actions,'학습 시작',self.launch,True)
        self.pause=button(actions,'일시 정지',self.stop)
        self.report=button(actions,'시간별 결과와 주행 재생',self.open_report)
        self.start.pack(side='left')
        self.pause.pack(side='left',padx=8)
        self.report.pack(side='right')
        button(actions,'결과 폴더',self.open_folder).pack(side='right',padx=8)
        label(body,'창을 닫아도 학습을 계속합니다. 일시 정지하면 마지막으로 저장한 회차에서 이어집니다.',9,MUTED).pack(fill='x',pady=(6,0))
        self.top.protocol('WM_DELETE_WINDOW',self.close)
        self.refresh()
        top.update_idletasks()
        top.minsize(max(self.width+48,top.winfo_reqwidth()),top.winfo_reqheight())

    def launch(self):
        try:
            self.proc=client.launch(self.home)
            self.started=time.monotonic()
            self.requested=None
            self.start.configure(state='disabled')
        except store.Busy:
            self.refresh()
        except Exception as e:
            messagebox.showerror('학습 준비',str(e),parent=self.top)

    def stop(self):
        try:
            if store.request_stop(self.root):
                self.requested=link.doc(self.root/'상태.json')['token']
                self.pause.configure(state='disabled')
        except Exception as e:
            messagebox.showerror('일시 정지',str(e),parent=self.top)

    def open_report(self):
        try:
            os.startfile(str(stats.render(self.root)))
        except Exception as e:
            messagebox.showerror('학습 결과',str(e),parent=self.top)

    def open_folder(self):
        try:
            self.root.mkdir(exist_ok=True,parents=True)
            os.startfile(str(self.root))
        except OSError as e:
            messagebox.showerror('결과 폴더',str(e),parent=self.top)

    def refresh(self):
        if self.polling:
            self.top.after_cancel(self.polling)
        try:
            s=link.doc(self.root/'상태.json') if (self.root/'상태.json').exists() else {}
            self.display(s,store.busy(self.root))
        except (ValueError,OSError,KeyError,TypeError) as e:
            self.mode.configure(text='상태 확인 중',fg='#9c451d')
            self.explain.configure(text=str(e)[:90])
        self.polling=self.top.after(1600,self.refresh)

    def display(self,s,running):
        r=s.get('run') or {}
        saved=bool(r.get('learner'))
        age=time.time()-s.get('time',0.)
        text=s.get('note','기존 1,200코스 v5를 한 번 복사한 뒤 가상 주행과 학습을 반복합니다.')
        waiting=bool(self.proc and self.proc.poll() is None and time.monotonic()-self.started<20 and not running)
        pending=bool(self.requested and self.requested==s.get('token') and running)
        phase=s.get('phase','시작 전')
        if waiting:
            phase,text='시작 중','독립 학습 실행 파일을 준비하고 있습니다.'
        elif pending:
            phase,text='일시 정지 요청','저장된 자료를 유지한 채 중지하고 있습니다.'
        elif running and age>100:
            phase,text='응답 확인 중','마지막 상태 갱신이 늦어졌습니다. 중복 실행을 방지하고 있습니다.'
        elif not running and s.get('state')=='active':
            phase,text='실행 중단','저장한 가중치와 기록으로 다시 시작할 수 있습니다.'
        elif self.proc and self.proc.poll() not in (None,0,3) and not running and s.get('state')!='error':
            phase,text='시작 실패','실행 파일과 저장 공간을 확인하세요.'
        self.mode.configure(text=phase,fg=TEAL if running or waiting else MUTED)
        self.explain.configure(text=text)
        for key,widget in zip(('turns','retry','frames','cycle'),self.amount):
            widget.configure(text=f'{r.get(key,0):,}')
        self.start.configure(state='disabled' if running or waiting else 'normal',text='이어서 학습' if saved else '학습 시작')
        self.pause.configure(state='normal' if running and not pending else 'disabled')
        self.report.configure(state='normal' if saved else 'disabled')
        a=r.get('audit')
        steering=(a or {}).get('steering')
        self.heading.configure(text='K5 독립 평가 · 70ms' if steering else '기본 독립 평가')
        for k,(v,p,shape) in zip(('old','new'),self.compare):
            item=(steering or a or {}).get(k,{})
            n=item.get('n',0)
            val=item.get('success',0)
            v.configure(text=f'{val} / {n}' if n else '—')
            p.coords(shape,0,0,p.winfo_width()*val/max(n,1),10)
        if a:
            b=(steering or a)['new']
            self.tested.configure(text=f"{clock(a['when'])}   ·   {a['best_at']:,}회차 모델")
            self.audit.configure(text=f"좌회전 {b['left']} / {b['left_n']}    ·    우회전 {b['right']} / {b['n']-b['left_n']}    ·    차체 폭 포함 {b['body_ok']} / {b['n']}")
        else:
            self.audit.configure(text='후보 선발 후 훈련에 사용하지 않은 교차로에서 다시 평가합니다.')
        if saved:
            selection=f"{r['best_at']:,}회차 모델 보관" if r['best_at'] else '기준 V5 유지'
            x=r.get('transfer')
            if r.get('transfer_issue'):
                extra='경로 검증 보류 · 보고서에서 원인 확인'
            elif x and x.get('steering',{}).get('status')=='measured':
                q=x['steering']
                moved=q['models']['combined']['moved_01']
                extra=f"수동 기록 재생 · 핸들각 0.1° 이상 변화 {moved}/{q['windows']}개 · PC 전용"
            elif x:
                q=x['scores']['joint']
                extra=f"결합 횡오차 {q['current']['arc']:.2f} → {q['combined']['arc']:.2f} mm · PC 전용"
            else:
                extra=f"기준 {r['seed'][:10]}"
            self.status.configure(text=f"{selection}  ·  총 {r['best_count']:,}회 선발  ·  {extra}")
            priority=f"    ·    우선순위 15    ·    가상차 {s.get('parallel',1)}대" if running and s.get('priority')=='High / Highest' else ''
            self.info.configure(text=f"첫 시작  {clock(r['start'])}    ·    마지막 저장  {clock(r['committed'])}"+priority)
        else:
            self.status.configure(text='다른 학습과 분리된 폴더에 새 모델과 평가 기록을 저장합니다.')
            self.info.configure(text='기존 PC 모델과 설정은 변경하지 않습니다.')

    def close(self):
        if self.polling:
            self.top.after_cancel(self.polling)
        self.top.destroy()


def standalone(home):
    if os.name=='nt':
        ctypes.windll.user32.SetProcessDPIAware()
    panel=Panel(None,home)
    panel.top.mainloop()
