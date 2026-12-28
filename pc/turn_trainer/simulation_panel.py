"""Local UI for verified training runs, linked simulator replays and new roads."""
from __future__ import annotations

import os
import tkinter as tk
from tkinter import messagebox,ttk

import simulation_job as job
import simulation_link as link

BG='#edf3f4'
INK='#173744'
MUTED='#506974'
TEAL='#007369'
WHITE='#fff'
SOFT='#deebed'


def text(parent,value,size=10,strong=False,color=INK,**opts):
    return tk.Label(parent,text=value,bg=parent['bg'],fg=color,anchor='w',
                    font=('맑은 고딕',size,'bold' if strong else 'normal'),**opts)


def button(parent,value,fn,accent=False):
    return tk.Button(parent,text=value,command=fn,font=('맑은 고딕',10,'bold'),cursor='hand2',
             bg=TEAL if accent else SOFT,fg=WHITE if accent else INK,highlightthickness=0,bd=0,
             padx=13,pady=7,activebackground='#0b5e59' if accent else '#c7dce0',
             activeforeground=WHITE if accent else INK)


def block(win):
    box=tk.Frame(win,bg=WHITE,padx=17,pady=12)
    box.pack(fill='x',padx=17,pady=(10,0))
    return box


class Panel:
    def __init__(self,app):
        self.home=app.home
        self.win=pop=tk.Toplevel(app.root,bg=BG)
        pop.title('K5   ·   수동 운전과 가상 교차로')
        pop.transient(app.root)
        pop.resizable(False,False)
        self.dirs={}
        self.child=None
        self.session=None
        self.job_id=None
        header=tk.Frame(pop,bg='#123640',padx=22,pady=14)
        header.pack(fill='x')
        text(header,'실측·가상 비교',15,True,WHITE).pack(side='left')
        text(header,'PC 전용   ·   차량 조향 미반영',10,True,'#a1eee2').pack(side='right')
        top=block(pop)
        row=tk.Frame(top,bg=WHITE)
        row.pack(fill='x')
        text(row,'자동 수집 회차',11,True).pack(side='left')
        self.select=ttk.Combobox(row,width=40,state='readonly',font=('맑은 고딕',10))
        self.select.pack(side='left',padx=12)
        self.select.bind('<<ComboboxSelected>>',lambda e:self.change())
        button(row,'새로고침',self.refresh).pack(side='right')
        self.hint=text(top,'',color=MUTED,justify='left',wraplength=608)
        self.hint.pack(fill='x',pady=(7,4))
        bar=tk.Frame(top,bg=WHITE)
        bar.pack(fill='x')
        self.show=button(bar,'통합 결과 열기',self.open_report,True)
        self.report=button(bar,'실측 다시 계산',lambda:self.start('report'))
        self.sim=button(bar,'시뮬레이터 열기',self.open_gui)
        self.directory=button(bar,'결과 폴더',self.open_dir)
        for b in (self.show,self.report,self.sim,self.directory):
            b.pack(side='left',padx=(0,7))
        middle=block(pop)
        row=tk.Frame(middle,bg=WHITE)
        row.pack(fill='x')
        text(row,'경로 학습과 검증',11,True).pack(side='left')
        self.run=button(row,'경로 학습·비교',lambda:self.start('run'),True)
        self.run.pack(side='right')
        training=tk.Frame(middle,bg=WHITE)
        training.pack(fill='x',pady=(8,2))
        self.merge=button(training,'1,200코스 v5 학습',lambda:self.start('balance'),True)
        self.comparison=button(training,'학습 전후 비교',self.open_balance)
        self.restore=button(training,'이전 v5 복구',self.restore_previous)
        for b in (self.merge,self.comparison,self.restore):
            b.pack(side='left',padx=(0,7))
        self.explain=text(middle,'',9,color=MUTED,justify='left',wraplength=610)
        self.explain.pack(fill='x',pady=(4,5))
        self.enabled=tk.BooleanVar()
        self.opt=tk.Checkbutton(middle,text='다음 자동 학습부터 준비된 1,200코스로 v5 갱신과 가상 비교 실행',font=('맑은 고딕',10,'bold'),
              bg=WHITE,fg=TEAL,activebackground=WHITE,activeforeground=TEAL,bd=0,variable=self.enabled,
              command=self.toggle,anchor='w',cursor='hand2')
        self.opt.pack(fill='x')
        text(middle,'수동 주행 3건 이상부터 균형 학습 · 표준 회전 18 km/h · 추가 API 비용 없음',9,color=MUTED).pack(fill='x')
        lower=block(pop)
        row=tk.Frame(lower,bg=WHITE)
        row.pack(fill='x')
        text(row,'다양한 코스 시험',11,True).pack(side='left')
        self.road=button(row,'코스 직접 지정',self.design,True)
        self.road.pack(side='right')
        self.courses=button(row,'전체 시험 보기',self.open_courses)
        self.courses.pack(side='right',padx=7)
        below=tk.Frame(lower,bg=WHITE)
        below.pack(fill='x',pady=(7,0))
        self.lib=button(below,'훈련 코스 준비',lambda:self.start('library'))
        self.lib.pack(side='right')
        self.suite=button(below,'전체 시험 · 장시간',lambda:self.start('suite'))
        self.suite.pack(side='right',padx=7)
        self.details=text(below,'',9,color=MUTED,justify='left',wraplength=310)
        self.details.pack(side='left')
        foot=tk.Frame(pop,bg=BG,padx=18,pady=13)
        foot.pack(fill='x')
        self.status=text(foot,'',10,True,wraplength=610,justify='left')
        self.status.pack(fill='x')
        self.bar=ttk.Progressbar(foot,maximum=100,style='Turn.Horizontal.TProgressbar')
        self.bar.pack(fill='x',pady=8)
        self.cancel=button(foot,'시험 중지',lambda:job.cancel(self.home))
        self.cancel.pack(side='right')
        self.last=button(foot,'최근 코스 열기',self.open_last)
        self.last.pack(side='left')
        self.action=[self.run,self.report,self.road,self.lib,self.suite,self.merge,self.restore]
        self.refresh()
        self.poll()

    def error(self,error):
        messagebox.showerror('가상 비교',str(error),parent=self.win)

    def refresh(self):
        try:
            self.enabled.set(job.settings(self.home).get('enabled') is True)
            recent=job.latest(self.home)
            dirs=[]
            for record in sorted(recent.parent.glob('20*/summary.json'),reverse=True):
                f=record.parent
                try:
                    info=link.doc(record,128<<20)
                    if (link.RESULT.fullmatch(f.name) and info.get('automatic') is True
                            and info.get('manual') is True and not info.get('assist') and info.get('folds')):
                        dirs.append((f"{info['when']}   ·   {info['turns']}회   ·   v{info['version']}",f))
                except (KeyError,TypeError,OSError,ValueError):
                    pass
            self.dirs={k+'   #'+p.name[-6:]:p for k,p in dirs}
            self.select.configure(values=list(self.dirs))
            if not self.dirs:
                raise ValueError('분리 검증을 마친 수동 회전 자료가 필요합니다.')
            self.select.current(next((i for i,x in enumerate(self.dirs.values()) if x==recent),0))
            self.change()
        except (KeyError,OSError,ValueError,TypeError) as err:
            self.session=None
            self.hint.configure(text='완료한 자동 수집 결과를 확인하세요. '+str(err)[:130])
            self.states(False)

    def states(self,busy):
        src=self.session
        for btn in (self.sim,self.show,self.directory):
            btn.configure(state='normal' if src else 'disabled')
        for btn in self.action:
            btn.configure(state='normal' if src and not busy else 'disabled')
        self.cancel.configure(state='normal' if busy else 'disabled')
        self.courses.configure(state='disabled')
        self.comparison.configure(state='disabled')
        self.explain.configure(text='')
        if not src:
            self.details.configure(text='v5 경로 학습 후 코스 시험을 시작할 수 있습니다.')
            return
        path=src.output
        self.merge.configure(text='1,200코스 v5 학습')
        tag=src.weights.get('v5',{}).get('balance')
        if tag:
            import balance_publish
            self.merge.configure(state='disabled')
            self.comparison.configure(state='normal')
            self.explain.configure(text=f"PC 기본 v5에 {tag['courses']:,}코스 반영 · 콤마 기기 전송 없음\n"
                                   f"이전 {tag['previous'][:10]}  →  현재 {src.motion[:10]}  ·  학습 전후 비교에서 결과 확인")
            if balance_publish.needs_recheck(src):
                self.merge.configure(text='분리 검증 갱신',state='disabled' if busy else 'normal')
                self.explain.configure(text=f"현재 {src.motion[:10]} · 이전 {tag['previous'][:10]} · 예전 120코스 기준 검증\n"
                                       "분리 검증 갱신은 같은 가중치를 확인하고 검증 결과만 새 폴더에 저장합니다.")
        else:
            self.restore.configure(state='disabled')
            if src.info.get('routes',0)<3:
                self.merge.configure(state='disabled')
            self.explain.configure(text="기존 PC v5에 좌우 각 600코스를 추가합니다. 이전 v5는 복구할 수 있습니다.\n"
                                  "처음에는 수 시간 걸릴 수 있습니다. 중지 후 같은 버튼으로 이어서 준비하세요.")
        if not (path/job.HTML).is_file():
            self.show.configure(state='disabled')
        if not path.is_dir():
            self.directory.configure(state='disabled')
        if (path/job.COURSES).is_file():
            self.courses.configure(state='normal')
        if not src.motion:
            self.lib.configure(state='disabled')
            self.road.configure(state='disabled')
        import course_learning as cl
        if not src.motion or not (src.output/cl.MODEL/src.motion/cl.INDEX).is_file():
            self.suite.configure(state='disabled')
        if tag:
            self.details.configure(text='1,200코스 균형 학습 적용 중\n전체 시험은 실측 다시 계산 후 실행')
            self.lib.configure(state='disabled')
        elif (cl.library(src.root)/cl.INDEX).is_file():
            self.details.configure(text='기존 비교용 120코스 준비됨\n새 v5는 위의 1,200코스 학습으로 갱신')
            self.lib.configure(state='disabled')
        else:
            self.details.configure(text='훈련 코스 준비 후 실측 다시 계산을 누르세요.\n훈련과 전체 시험은 몇 시간 걸릴 수 있습니다.')

    def change(self):
        try:
            self.session=s=link.source(self.dirs[self.select.get()])
            name='AI 분석 후보' if s.kind=='candidate' else ('경로용 기본 결합' if s.alternate else '기본 결합')
            model='v5 '+s.motion[:12] if s.motion else 'v5 경로 학습 전'
            self.hint.configure(text=f"{s.info['routes']}개 주행   ·   {s.info['samples']:,}시점   ·   {name} {s.parent[:10]}   ·   {model}")
        except (OSError,ValueError,KeyError,TypeError,AttributeError) as err:
            self.session=None
            self.hint.configure(text='회차 확인 필요   ·   '+str(err)[:150])
        self.states(job.active(self.home))

    def toggle(self):
        try:
            job.configure(self.home,self.enabled.get())
        except (ValueError,OSError) as err:
            self.enabled.set(not self.enabled.get())
            self.error(err)

    def start(self,action,**args):
        try:
            if not self.session:
                raise ValueError('수동 회전 학습 결과를 선택하세요.')
            if job.active(self.home) or (self.child and self.child.poll() is None):
                raise ValueError('이미 비교 작업이 진행 중입니다.')
            self.child=job.launch(self.home,action,self.session.folder,**args)
            self.states(True)
            self.status.configure(text='가상 비교를 준비합니다.')
            return True
        except (ValueError,OSError) as err:
            self.error(err)
            return False

    def poll(self):
        try:
            state=job.status(self.home)
            busy=job.active(self.home)
            if self.child and self.child.poll() is None and not busy:
                return
            if self.child and self.child.poll() is not None:
                self.child=None
            key=(state.get('started'),state.get('pid'),state.get('state'),busy)
            if key!=self.job_id:
                self.job_id=key
                self.change() if self.select.get() else self.states(busy)
            note=state.get('message','시험 대기 중')
            if state.get('state')=='running' and not busy:
                note='이전 시험이 종료됐습니다. 다시 실행할 수 있습니다.'
            self.bar.configure(value=state.get('percent',0))
            self.status.configure(text=note[:140],fg='#a34c12' if state.get('state')=='error' else INK)
            self.last.configure(state='normal' if self._last_file() else 'disabled')
        except (OSError,ValueError,KeyError,TypeError) as err:
            self.status.configure(text=str(err)[:140])
        finally:
            self.win.after(1100,self.poll)

    def _open(self,getter):
        try:
            p=link.plain(getter())
            os.startfile(str(p))
        except (KeyError,OSError,ValueError,TypeError) as err:
            self.error(err)

    def open_balance(self):
        import balance_publish
        self._open(lambda:balance_publish.ready(self.session))

    def restore_previous(self):
        if messagebox.askyesno('이전 PC v5 복구','이 회차의 PC 기본 모델을 추가 학습 직전 v5로 되돌릴까요?\n'
                               '가중치와 비교 기록은 보관합니다. 콤마 기기에는 영향이 없습니다.',parent=self.win):
            self.start('restore')

    def open_report(self):
        self._open(lambda:job.ready(self.session))

    def open_courses(self):
        def get():
            if not job._extra(self.session):
                raise ValueError('시험 원본의 모델 또는 파일 기록을 확인하세요.')
            return self.session.output/job.COURSES
        self._open(get)

    def open_dir(self):
        self._open(lambda:self.session.output)

    def _last_file(self,check=False):
        if not self.session:
            return
        marker=self.session.output/'직접시험'/'최근.json'
        if not marker.is_file():
            return
        info=link.doc(marker)
        name=info.get('name')
        if (isinstance(name,str) and link.RESULT.fullmatch(name) and info.get('motion')==self.session.motion):
            file=link.plain(marker.parent/name/'시험결과.html')
            if file.is_file() and (not check or link.sha(file)==info.get('sha256')):
                return file

    def open_last(self):
        self._open(lambda:self._last_file(True))

    def open_gui(self):
        try:
            job.open_sim(self.home,self.session.folder)
        except (KeyError,TypeError,ValueError,OSError) as err:
            self.error(err)

    def design(self):
        Designer(self)



class Designer:
    def __init__(self,panel):
        from turn_courses import SHAPES,LIGHT,MARK,SPEED
        self.panel=panel
        self.win=pop=tk.Toplevel(panel.win,bg=BG)
        pop.title('교차로 코스 직접 지정')
        pop.transient(panel.win)
        pop.resizable(False,False)
        pop.grab_set()
        head=tk.Frame(pop,bg='#123640',padx=18,pady=13)
        head.pack(fill='x')
        text(head,'새 교차로 만들기',14,True,WHITE).pack(side='left')
        text(head,'가상차에서만 실행',10,True,'#94e3d8').pack(side='right')
        body=block(pop)
        self.items={}
        layout=[
            ('sign','방향',('좌회전','우회전')),('kph','속도 (km/h)','18'),
            ('radius','기준 반경 (m)','17'),('angle','회전 각도 (°)','90'),
            ('shape','모양',SHAPES),('width','차로 폭 (m)','3.5'),
            ('marks','유도선',MARK),('light','조명',LIGHT),
            ('profile','속도 변화',SPEED),('lamp','방향지시등',('정상','진입 후 켬','끄고 주행','일찍 끔')),
            ('lag','조향 지연 (초)','0.12'),('drift','처음 옆편차 (m)','0.0'),
            ('tilt','카메라 기울기 (°)','0.5'),('partial','시험 시작',('교차로 2 m 전','20° 회전 후'))]
        for index,(key,title,default) in enumerate(layout):
            i,j=divmod(index,2)
            text(body,title,strong=True).grid(row=i,column=2*j,sticky='w',padx=(0,7),pady=8)
            if isinstance(default,tuple):
                widget=ttk.Combobox(body,values=list(default),state='readonly',width=15,font=('맑은 고딕',10))
                widget.current(0)
            else:
                widget=ttk.Entry(body,width=18,font=('맑은 고딕',10))
                widget.insert(0,default)
            widget.grid(row=i,column=2*j+1,padx=(0,15 if j==0 else 0),sticky='we',pady=6)
            self.items[key]=widget
        text(body,'좌회전 8~60, 우회전 8~40 km/h  ·  기준 반경 6~120 m  ·  각도 40~145°\n'
               '차로 2.8~4.4 m  ·  지연 0~0.4초  ·  옆편차 ±1.2 m  ·  기울기 −2~3°',
               9,color=MUTED,justify='left').grid(row=7,column=0,columnspan=4,pady=(12,5),sticky='w')
        self.visibility=tk.BooleanVar(body,value=False)
        ttk.Checkbutton(body,text='시야 4종 비교  ·  기본, 흐린 유도선, 앞차 가림, 복합 조건에서 최대 8가지 방식 시험',
                        variable=self.visibility).grid(row=8,column=0,columnspan=4,pady=(3,6),sticky='w')
        self.info=text(body,'',color=TEAL,strong=True,justify='left',wraplength=545)
        self.info.grid(row=9,column=0,columnspan=4,pady=5,sticky='w')
        row=tk.Frame(pop,bg=BG,padx=18,pady=12)
        row.pack(fill='x')
        button(row,'도로 정보 확인',self.describe).pack(side='left')
        button(row,'시험 시작',self.start,True).pack(side='right')
        button(row,'닫기',pop.destroy).pack(side='right',padx=6)
        self.describe()

    def options(self):
        opts={}
        for k,w in self.items.items():
            if k=='partial':
                continue
            if isinstance(w,ttk.Combobox):
                opts[k]=(1 if w.current()==0 else -1) if k=='sign' else w.current()
            else:
                opts[k]=float(w.get())
        opts['seed']=25027
        return opts

    def describe(self):
        import course_report
        from turn_courses import Route
        try:
            c=course_report.parse(self.options())
            r=Route(c).min_radius
            a=(c.kph/3.6)**2/r
            msg=f'가장 급한 곳의 반경 {r:.1f} m   ·   설정 속도 기준 횡가속도 {a:.2f} m/s²'
            if a>7.:
                msg+='\n가상차의 횡가속도 한도를 넘는 한계 시험입니다.'
            self.info.configure(text=msg,fg='#a64d1b' if a>7. else TEAL)
            return True
        except (KeyError,ValueError,TypeError,OverflowError):
            self.info.configure(text='숫자와 허용 범위를 확인하세요.',fg='#a64d1b')
            return False

    def start(self):
        if self.describe() and self.panel.start('course',course=dict(self.options(),visibility=self.visibility.get()),
                                                partial=bool(self.items['partial'].current())):
            self.win.destroy()
