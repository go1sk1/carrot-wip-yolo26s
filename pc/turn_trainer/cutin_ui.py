"""PC-only cut-in dashboard and chronological scene reviewer."""
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog,messagebox,ttk
from zipfile import ZipFile
import re
from PIL import Image,ImageDraw,ImageTk

import archive
import auto_import as auto
import coach
import cutin
import cutin_source as src
import cutin_tracks as tracks
from turnlab import BG,WHITE,INK,ACCENT,MUTED,label,button,open_path

AMBER='#9d4b15'


def row(parent,**kw):
    box=tk.Frame(parent,bg=parent.cget('bg'))
    box.pack(fill='x',**kw)
    return box


def card(parent):
    box=tk.Frame(parent,bg=WHITE,padx=16,pady=12,highlightbackground='#d9e5e7',highlightthickness=1)
    box.pack(fill='x',pady=(0,10))
    return box


def small(parent,title,fn,main=False):
    btn=button(parent,title,fn,main)
    btn.configure(padx=11,pady=6)
    return btn


def popup(parent,title):
    win=tk.Toplevel(parent,bg=BG)
    win.title(title)
    win.transient(parent)
    win.grab_set()
    return win


def center(win):
    win.update_idletasks()
    w,h=win.winfo_reqwidth(),win.winfo_reqheight()
    win.geometry(f'+{max(0,(win.winfo_screenwidth()-w)//2)}+{max(0,(win.winfo_screenheight()-h)//2-38)}')


class Panel:
    def __init__(self,app):
        self.app,self.home=app,app.home
        self.base=self.home/src.ROOT
        self.base.mkdir(parents=True,exist_ok=True)
        self.cfg=src.settings(self.home)
        self.win=popup(app.root,'측면 끼어들기 · PC 학습')
        self.win.protocol('WM_DELETE_WINDOW',self.close)
        self.stop=threading.Event()
        self.q=queue.Queue()
        self.busy=False
        self.folder=None
        self.stamp=None
        self.settings=[]
        bar=tk.Frame(self.win,bg='#133941',padx=23,pady=15)
        bar.pack(fill='x')
        label(bar,'측면 끼어들기',17,WHITE,True).pack(side='left')
        label(bar,'PC 전용   /   젯슨 전송 없음',10,'#80e4cd',True).pack(side='right')
        body=tk.Frame(self.win,bg=BG,padx=18,pady=14)
        body.pack(fill='both',expand=True)
        input_box=card(body)
        top=row(input_box)
        label(top,'광각 영상과 상세 로그',11,INK,True).pack(side='left')
        for title,fn in [('모델 선택',self.model),('기본 위치',lambda:self.folder_change('')),('녹화 폴더',self.browse)]:
            b=small(top,title,fn)
            b.pack(side='right',padx=(6,0))
            self.settings.append(b)
        self.where=label(input_box,'',10,MUTED,wraplength=684,justify='left')
        self.where.pack(fill='x',pady=(5,0))
        self.source=label(input_box,'',9,ACCENT)
        self.source.pack(fill='x')
        self.show_folder()
        a=row(input_box,pady=(5,0))
        self.flags={}
        for key,title in [('automatic','새 녹화 수집 후 학습'),('assisted','조향보조 켠 녹화도 수집')]:
            self.flags[key]=tk.BooleanVar(value=self.cfg.get(key) is True)
            cb=tk.Checkbutton(a,text=title,variable=self.flags[key],command=self.toggle,
                              bg=WHITE,fg=INK,activebackground=WHITE,highlightthickness=0,
                              font=('Malgun Gothic',10),cursor='hand2')
            cb.pack(side='left',padx=(0,12))
        self.auto_text=label(input_box,'',9,MUTED,wraplength=685,justify='left')
        self.auto_text.pack(fill='x')
        self.auto_note()
        control=card(body)
        top=row(control)
        self.begin=small(top,'끼어들기 학습 시작',self.train,True)
        self.begin.pack(side='right',padx=(8,0))
        self.halt=small(top,'중지',self.interrupt)
        self.halt.pack(side='right')
        self.state=label(top,'준비 완료',10,INK,True,wraplength=400,justify='left')
        self.state.pack(side='left',fill='x',expand=True)
        self.progress=ttk.Progressbar(control,maximum=100,style='Turn.Horizontal.TProgressbar',length=680)
        self.progress.pack(fill='x',pady=(10,4))
        self.note=label(control,'',9,MUTED,wraplength=685,justify='left')
        self.note.pack(fill='x')
        result=card(body)
        top=row(result)
        label(top,'최근 결과',11,INK,True).pack(side='left')
        self.when=label(top,'',9,MUTED)
        self.when.pack(side='right')
        stats=row(result,pady=9)
        self.numbers=[]
        for i,title in enumerate(('주행 구간','진입 표시','비진입 표시','확인 필요','예측 시점')):
            stats.columnconfigure(i,weight=1,uniform='n')
            panel=tk.Frame(stats,bg=('#eef4f5','#dcf4eb','#e6edfc','#fff1db','#eef4f5')[i],padx=10,pady=5)
            panel.grid(row=0,column=i,sticky='ew',padx=(0,6 if i!=4 else 0))
            label(panel,title,9,MUTED).pack(fill='x')
            n=label(panel,'—',15,(INK,ACCENT,'#2659ab',AMBER,INK)[i],True)
            n.pack(fill='x')
            self.numbers.append(n)
        self.summary=label(result,'',10,INK,wraplength=685,justify='left')
        self.summary.pack(fill='x')
        self.ai=label(result,'',9,ACCENT,wraplength=685,justify='left')
        self.ai.pack(fill='x',pady=(3,9))
        top=row(result)
        self.review=small(top,'장면 검토',self.inspect,True)
        self.report=small(top,'비교 보고서',lambda:open_path(self.folder/cutin.REPORT))
        self.candidate=small(top,'개선 결과',lambda:open_path(self.folder/coach.RESULT/coach.REPORT))
        self.files=small(top,'결과 폴더',lambda:open_path(self.folder))
        for b in (self.review,self.report,self.candidate,self.files):
            b.pack(side='left',padx=(0,6))
        small(top,'닫기',self.close).pack(side='right')
        label(body,'자동 표시는 추정입니다. 장면 검토에서 진입 시점과 오탐을 고치면 다음 학습에 반영됩니다.',9,MUTED).pack(fill='x')
        self.refresh()
        center(self.win)
        self.win.after(350,self.poll)

    def toggle(self):
        self.cfg.update({k:v.get() for k,v in self.flags.items()})
        auto.write_json(self.home/src.CONFIG,self.cfg)
        self.auto_note()
        if self.cfg.get('automatic') and auto.profile(self.home).get('enabled'):
            (self.base/'중지.request').unlink(missing_ok=True)
            (self.home/auto.REQUEST).touch()
            auto.launch(self.home)

    def auto_note(self):
        live=auto.profile(self.home).get('enabled') is True
        self.auto_text['text']=('콤마 자동 수집이 꺼져 있습니다.' if not live else
             '수집한 녹화와 기본 위치를 함께 사용합니다. 회전 학습의 수동운전 조건은 유지됩니다.'
             if self.flags['automatic'].get() else '새 녹화 자동 학습이 꺼져 있습니다. PC 폴더에서 바로 학습할 수 있습니다.')

    def show_folder(self):
        self.where['text']=self.cfg.get('folder') or '기본 위치   ·   E:\\주행영상  +  E:\\젯슨주행데이터\\recordings  +  자동 수집 폴더'
        present=src.model_path(self.home).is_file()
        self.source.configure(text='YOLO26s 384×256   ·   PC 기준 모델 '+('준비됨' if present else '파일을 선택하세요'),
                              fg=ACCENT if present else AMBER)

    def model(self):
        path=filedialog.askopenfilename(parent=self.win,title='PC 기준 모델',filetypes=[('YOLO26s',src.MODEL)])
        if path:
            try:
                src.check_model(Path(path))
            except (ValueError,OSError) as exc:
                messagebox.showerror('검출 모델 확인',str(exc),parent=self.win)
                return
            self.cfg['model']=path
            auto.write_json(self.home/src.CONFIG,self.cfg)
            self.show_folder()

    def browse(self):
        path=filedialog.askdirectory(parent=self.win,title='끼어들기 학습용 녹화 폴더',mustexist=True)
        if path:
            self.folder_change(path)

    def folder_change(self,path):
        self.cfg['folder']=path
        auto.write_json(self.home/src.CONFIG,self.cfg)
        self.show_folder()

    def refresh(self):
        self.folder,info=cutin.latest(self.home)
        with auto.exclusive(self.home/'cutin.lock') as ok:
            active=self.busy or not ok
        self.halt['state']='normal' if active else 'disabled'
        for b in [self.begin,*self.settings]:
            b['state']='disabled' if active else 'normal'
        for btn in (self.report,self.files):
            btn['state']='normal' if self.folder else 'disabled'
        self.candidate['state']='normal' if self.folder and coach.completed(self.folder) else 'disabled'
        self.review['state']='normal' if self.folder and not active else 'disabled'
        status=auto.read_json(self.base/cutin.STATUS)
        self.state['text']=status.get('message','준비 완료')
        self.progress['value']=status.get('percent',0)
        if status.get('percent') not in (0,100,None) and not active:
            self.state['text']='중단된 작업 · 저장된 관측부터 이어서 학습할 수 있습니다.'
        self.note['text']='차량 검출  →  연속 추적  →  진입 예측  →  AI 분석 및 비교   ·   동일한 영상은 관측을 재사용합니다.'
        if not info:
            self.summary['text']='녹화를 선택한 뒤 끼어들기 학습 시작을 누르세요.'
            self.ai['text']='처음에는 차량 검출에 시간이 걸립니다.'
            return
        self.when['text']=info['when']
        c=info['counts']
        for w,v in zip(self.numbers,[info['segments'],c['enter'],c['pass'],c['review'],info['samples']]):
            w['text']=f'{v:,}'
        self.summary['text']=(f"직접 검토 {c['verified']}건   ·   진입 재확인 보류 {c.get('withheld',0)}건   ·   장면 제외 {c['skip']}건   ·   "+
             ('MLP와 CNN+GRU 학습 완료' if info['models'] else '진입과 비진입 자료를 더 모아 주세요.'))
        state=auto.read_json(self.folder/coach.JOB)
        msg=state.get('message','예측 모델 학습 대기')
        if not coach.enabled(self.home) and not coach.completed(self.folder):
            msg='자동 분석 꺼짐 · 상단 AI 분석에서 설정하세요.'
        self.ai['text']='AI 분석   ·   '+msg

    def poll(self):
        if not self.q.empty():
            ok,reason=self.q.get()
            self.busy=False
            if not ok and reason:
                messagebox.showwarning('끼어들기 학습 확인',reason,parent=self.win)
        try:
            self.refresh()
        except (OSError,ValueError,KeyError) as exc:
            self.state['text']=str(exc)[:90]
        self.win.after(850,self.poll)

    def train(self):
        if self.busy:
            return
        self.busy=True
        self.stop.clear()
        (self.base/'중지.request').unlink(missing_ok=True)
        def check():
            if self.stop.is_set():
                raise archive.Stop()
        def worker():
            try:
                cutin.run(self.home,check=check)
                self.q.put((True,''))
            except Exception as exc:
                self.q.put((False,str(exc)))
        self.refresh()
        threading.Thread(target=worker,daemon=False).start()

    def inspect(self):
        if self.folder:
            Review(self)

    def interrupt(self):
        if self.busy:
            self.stop.set()
        else:
            self.flags['automatic'].set(False)
            self.toggle()
            (self.base/'중지.request').touch()
        self.state['text']='현재 구간을 마친 뒤 중지합니다.'

    def close(self):
        if self.busy:
            messagebox.showinfo('학습 중','직접 시작한 학습이 진행 중입니다. 중지하거나 완료된 후 닫으세요.',parent=self.win)
        else:
            self.win.destroy()


def preview(image,lines,box):
    pic=Image.fromarray(image).resize((614,384),Image.Resampling.LANCZOS)
    draw=ImageDraw.Draw(pic)
    if lines:
        for pts in lines:
            draw.line([(float(x)*614/384,float(y)*1.6) for x,y in pts],fill='#36e5cc',width=2)
    if box is not None:
        x1,y1,x2,y2=box[:4]
        draw.rectangle((x1*614/384,y1*1.6,x2*614/384,y2*1.6),outline='#ffbb26',width=3)
    return pic


def review_frames(record,index):
    """An unlabelled replay tail helps inspect an occlusion or a near pass."""
    frames=list(record['frames'])
    end=frames[-1]['t']
    for item in sorted(index.values(),key=lambda x:x['t']):
        if item['t']<=end:
            continue
        if item['t']-end>4. or not .18<=item['t']-frames[-1]['t']<=.36:
            break
        frames.append(dict(i=item['i'],t=item['t'],box=None,radar=False,speed=item['car'][0]*3.6))
    return frames


class Review:
    def __init__(self,panel):
        self.panel=panel
        self.base=panel.base
        self.path=self.base/cutin.REVIEWS
        self.records=auto.read_json(panel.folder/'scenes.json')
        if not self.records:
            messagebox.showinfo('장면 검토','연속 추적할 수 있는 옆 차량이 없습니다.',parent=panel.win)
            return
        self.edits=auto.read_json(self.path)
        self.current=None
        self.running=False
        self.win=popup(panel.win,'끼어들기 장면 검토')
        self.win.configure(padx=16,pady=14)
        top=row(self.win,pady=(0,10))
        label(top,'장면 검토',15,INK,True).pack(side='left')
        label(top,'노란색은 대상 차량, 청록색은 추정 차선입니다.',10,MUTED).pack(side='right')
        body=row(self.win)
        left=tk.Frame(body,bg=BG)
        left.pack(side='left',fill='y',padx=(0,14))
        self.category=ttk.Combobox(left,state='readonly',width=19,font=('Malgun Gothic',10),
                                  values=('모든 장면','진입 재확인 보류','진입','비진입','확인 필요','제외','직접 검토'))
        self.category.current(0)
        self.category.pack(fill='x',pady=(0,5))
        self.category.bind('<<ComboboxSelected>>',lambda e:self.fill())
        wrap=row(left,expand=True)
        self.list=tk.Listbox(wrap,width=21,height=21,font=('Malgun Gothic',10),exportselection=False,
                             activestyle='none',selectbackground=ACCENT,bd=0,highlightthickness=0)
        sc=ttk.Scrollbar(wrap,command=self.list.yview)
        sc.pack(side='right',fill='y')
        self.list.configure(yscrollcommand=sc.set)
        self.list.pack(fill='both',expand=True)
        self.list.bind('<<ListboxSelect>>',lambda e:self.select())
        right=tk.Frame(body,bg=BG)
        right.pack(side='right')
        self.pic=tk.Label(right,bg='#14353a',bd=0)
        self.pic.pack()
        self.slider=ttk.Scale(right,from_=0,to=1,command=lambda s:self.paint(int(float(s)+.5)))
        self.slider.pack(fill='x',pady=6)
        box=row(right)
        self.play=small(box,'재생',self.toggle)
        self.play.pack(side='left')
        self.pos=label(box,'',9,MUTED)
        self.pos.pack(side='left',padx=8)
        self.title=label(box,'',10,ACCENT,True)
        self.title.pack(side='right')
        self.status=label(self.win,'',10,INK,wraplength=790,justify='left')
        self.status.pack(fill='x',pady=(9,5))
        bottom=row(self.win)
        for title,action in [('이 시점에 진입','enter'),('비진입','pass'),('제외','skip'),('자동 표시 복원','undo')]:
            small(bottom,title,lambda a=action:self.save(a),action=='enter').pack(side='left',padx=(0,6))
        small(bottom,'닫기',self.win.destroy).pack(side='right')
        small(bottom,'저장한 표시로 재학습',self.again,True).pack(side='right',padx=(0,6))
        self.fill()
        center(self.win)

    def info(self,r):
        return cutin.edited(self.edits,r['key'],r['weak'],r['original'],len(r['frames']))

    def fill(self,target=None):
        self.list.delete(0,'end')
        self.items=[]
        index=0
        def held(r):
            return r.get('evidence') in tracks.HOLD_REASONS and not self.info(r)[2]
        for r in sorted(self.records,key=lambda x:(0 if held(x) else {'enter':1,'review':2,'pass':3,'skip':4}[x['weak']],x['event'])):
            kind,_,manual=self.info(r)
            options=['모든 장면',tracks.LABELS[kind]]
            if held(r):
                options.append('진입 재확인 보류')
            if manual:
                options.append('직접 검토')
            if self.category.get() not in options:
                continue
            if r['event']==target:
                index=len(self.items)
            self.items.append(r)
            side='좌' if r['side']<0 else '우'
            status='진입 보류' if held(r) else tracks.LABELS[kind]
            self.list.insert('end',f" #{r['event']+1:03d}  {side}   {status}"+(' ✓' if manual else ''))
        self.current=None
        self.pause()
        if not self.items:
            self.pic.configure(image='',text='이 분류에 해당하는 장면이 없습니다.',fg=WHITE,width=68,height=24)
            self.status['text']=self.title['text']=self.pos['text']=''
            return
        self.list.selection_set(index)
        self.list.see(index)
        self.select()

    def select(self):
        if not self.list.curselection():
            return
        self.pause()
        r=self.items[self.list.curselection()[0]]
        try:
            if not re.fullmatch('[a-f0-9]{64}',r['clip']):
                raise ValueError('장면 식별 오류')
            p=self.base/src.CACHE/(r['clip']+'.zip')
            self.index={x['i']:x for x in src.read(p)['rows']}
            self.timeline=review_frames(r,self.index)
            self.current=r
            self.path_zip=p
            self.slider.configure(to=len(self.timeline)-1)
            _,mark,_=self.info(r)
            self.slider.set(mark)
            self.paint(mark)
            self.status['text']=r.get('reason','자동 표시 검토')+' · 노란 상자가 끝난 뒤 최대 4초는 확인용입니다. 직접 표시는 PC에 저장됩니다.'
        except Exception as exc:
            self.current=None
            self.status['text']='영상 확인 필요 · '+str(exc)[:90]

    def paint(self,i):
        r=self.current
        if not r or not 0<=i<len(self.timeline):
            return
        f=self.timeline[i]
        with ZipFile(self.path_zip) as z:
            im=src.frame(z,f['i'])
        pic=preview(im,tracks.project(self.index[f['i']]),f['box'])
        self.photo=ImageTk.PhotoImage(pic,master=self.win)
        self.pic.configure(image=self.photo,text='',width=614,height=384)
        self.pos['text']=f"{i+1} / {len(self.timeline)}장   ·   {f['t']-r['frames'][0]['t']:.2f}초   ·   {f['speed']:.1f} km/h"+('   ·   레이더 대응' if f['radar'] else '')
        kind,mark,manual=self.info(r)
        self.title['text']=('직접' if manual else '자동')+' · '+tracks.LABELS[kind]+(f' {mark+1}장' if kind=='enter' else '')
        if f['box'] is None:
            self.title['text']='추적 이후 · 확인용'

    def pause(self):
        self.running=False
        self.play['text']='재생'

    def toggle(self):
        if self.running or not self.current:
            self.pause()
            return
        self.running=True
        self.play['text']='정지'
        self.slider.set(0)
        self.win.after(250,self.tick)

    def tick(self):
        if self.running and self.current:
            i=round(self.slider.get())+1
            if i<len(self.timeline):
                self.slider.set(i)
                self.win.after(250,self.tick)
            else:
                self.pause()

    def save(self,action):
        if not self.current:
            return
        self.pause()
        r=self.current
        i=round(self.slider.get()) if action=='enter' else r['original']
        if i>=len(r['frames']):
            self.status['text']='추적 이후의 화면은 확인용입니다. 노란 상자가 있는 화면에서 진입 시점을 선택하세요.'
            return
        if i<4:
            self.status['text']='앞선 영상이 네 장 이상이어야 합니다. 진입 전 기록이 부족하면 제외하세요.'
            return
        with auto.exclusive(self.panel.home/'cutin.lock') as ok:
            if not ok:
                self.status['text']='학습이 끝난 뒤 다시 저장하세요.'
                return
            self.edits=auto.read_json(self.path)
            if action=='undo':
                self.edits.pop(r['key'],None)
            else:
                self.edits[r['key']]=dict(label=action,index=i)
            auto.write_json(self.path,self.edits)
        self.fill(r['event'])
        self.status['text']='저장했습니다. 다음 학습에 반영되며 원본과 이전 보고서는 유지됩니다.'

    def again(self):
        self.win.destroy()
        self.panel.train()
