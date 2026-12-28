"""Inspect a private CARROT V5 receipt or a local ZIP. Standard-library Python 3.10+."""
import argparse
import base64
import bisect
from collections import Counter,defaultdict
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import urllib.request
import zipfile

REPOSITORY='go1sk1/CarrotCast-Diagnostics'
TOPICS={
    'carState':'stamp_ns speed_mps accel_mps2 steering_deg rate_deg_s yaw_rad_s torque eps_torque steering_pressed gas brake left right lateral_enabled can_valid fault_temp fault_perm',
    'carControl':'stamp_ns enabled lateral_active long_active curvature torque angle_deg accel',
    'carOutput':'stamp_ns curvature torque torque_can angle_deg accel',
    'controlsState':'stamp_ns desired_curvature measured_curvature active status frame model_ns native_curvature delta peak_m mode side indicator inferred weight'
}
LIMIT=4*1024*1024


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args):
        return None


class Inbox:
    def __init__(self):
        token=os.environ.get('GH_TOKEN')
        if not token:
            p=subprocess.run(['git','credential','fill'],input=b'protocol=https\nhost=github.com\n\n',
                capture_output=True,env=dict(os.environ,GIT_TERMINAL_PROMPT='0',GCM_INTERACTIVE='never'),check=True)
            token=dict(line.split('=',1) for line in p.stdout.decode().splitlines() if '=' in line)['password']
        self.headers={'Accept':'application/vnd.github+json','Authorization':'Bearer '+token,'User-Agent':'CARROT-V5-PC'}
        self.http=urllib.request.build_opener(NoRedirect)
        if self.get('')['private'] is not True:
            raise ValueError('비공개 접수 저장소를 확인하세요.')

    def get(self,path):
        req=urllib.request.Request('https://api.github.com/repos/'+REPOSITORY+path,headers=self.headers)
        with self.http.open(req,timeout=45) as r:
            return json.loads(r.read(8<<20))

    def blob(self,oid):
        if not re.fullmatch('[0-9a-f]{40}',oid):
            raise ValueError('invalid object')
        obj=self.get('/git/blobs/'+oid)
        raw=base64.b64decode(obj['content'])
        if len(raw)!=obj['size'] or obj['sha']!=oid:
            raise ValueError('blob size')
        return raw

    def lookup(self,ticket,full=None):
        matches=set()
        if not re.fullmatch('[0-9]{6}',ticket):
            raise ValueError('6자리 접수번호를 입력하세요.')
        if full and not re.fullmatch('CC-[0-9a-f]{16}',full):
            raise ValueError('CC- 형식의 전체 접수번호를 확인하세요.')
        # The service keeps the six digits in the first attachment, not in the issue.
        # Fetch only the current directory index, never unrelated diagnostic blobs.
        descriptions=set()
        for label in ('','모의 데이터 포함 · 기능 시험용\n'):
            raw=(f'CARROT-V5-{ticket}\nCARROT 조향보조 · v5 경로 비교 및 조향 기록\n'+label+
                 '전송된 파일은 시간순 JSONL을 gzip 압축 후 Base64로 인코딩했습니다.\n').encode()
            descriptions.add(hashlib.sha1(b'blob %d\0'%len(raw)+raw).hexdigest())
        url='https://github.com/'+REPOSITORY+'.git'
        env=dict(os.environ,GIT_TERMINAL_PROMPT='0',GCM_INTERACTIVE='never',GIT_CONFIG_COUNT='1',
                 GIT_CONFIG_KEY_0='http.https://github.com/.extraheader',
                 GIT_CONFIG_VALUE_0='AUTHORIZATION: basic '+base64.b64encode(
                     ('x-access-token:'+self.headers['Authorization'][7:]).encode()).decode())
        with tempfile.TemporaryDirectory(prefix='carrot-v5-index-') as folder:
            def git(*args):
                return subprocess.run(['git','-C',folder,*args],env=env,stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE,check=True,timeout=120).stdout
            git('init','--quiet','--bare')
            git('-c','protocol.version=2','fetch','--quiet','--depth=1','--no-tags','--filter=blob:none',
                url,'refs/heads/diagnostic-logs')
            for row in git('ls-tree','-r','FETCH_HEAD','--','reports').splitlines():
                hit=re.fullmatch(rb'100644 blob ([0-9a-f]{40})\treports/([0-9a-f]{64})/06-driving/00000-0000\.txt',row)
                if hit and hit[1].decode() in descriptions:
                    rid=hit[2].decode()
                    if not full or full=='CC-'+rid[:16]:
                        matches.add(rid)
        if len(matches)!=1:
            raise ValueError('일치하는 기록이 없습니다.' if not matches else '번호가 중복됩니다. 앱 접수 내역의 CC- 번호를 --full에 함께 입력하세요.')
        rid=matches.pop()
        manifest=self.get('/contents/reports/'+rid+'/manifest.json?ref=diagnostic-logs')
        raw=base64.b64decode(manifest['content']) if manifest.get('content') else self.blob(manifest['sha'])
        if digest(raw)!=rid:
            raise ValueError('manifest digest')
        return rid,json.loads(raw)

    def blocks(self,ticket,full):
        rid,manifest=self.lookup(ticket,full)
        files=manifest['files']
        if manifest['schema']!=4 or not 2<=len(files)<=17 or manifest['text_bytes']>64*1024*1024:
            raise ValueError('manifest shape')
        for i,info in enumerate(files):
            name=info['name']
            if (i==0 and name!='설명.txt') or (i and not re.fullmatch(r'[0-9]{16}\.jsonl\.gz\.b64',name)):
                raise ValueError('unknown file')
            if not 0<info['bytes']<6*1024*1024 or not 0<len(info['segments'])<=130:
                raise ValueError('file length')
            content=bytearray()
            for j,seg in enumerate(info['segments']):
                if seg['path']!=f'06-driving/{i:05}-{j:04}.txt' or seg['bytes']>180000:
                    raise ValueError('segment')
                part=self.blob(seg['git_sha1'])
                if digest(part)!=seg['sha256'] or len(part)!=seg['bytes']:
                    raise ValueError('segment digest')
                content.extend(part)
            if digest(content)!=info['text_sha256'] or len(content)!=info['bytes']:
                raise ValueError('file digest')
            if i==0:
                if not content.startswith(('CARROT-V5-'+ticket+'\n').encode()):
                    raise ValueError('wrong receipt')
                print(ticket,'CC-'+rid[:16])
            else:
                with gzip.GzipFile(fileobj=io.BytesIO(base64.b64decode(content,validate=True))) as f:
                    data=f.read(LIMIT+1)
                if len(data)>LIMIT:
                    raise ValueError('expanded data size')
                yield name[:-7],data


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def local(path):
    with zipfile.ZipFile(path) as z:
        if len(z.infolist())>16:
            raise ValueError('file count')
        for entry in sorted(z.infolist(),key=lambda e:e.filename):
            if not re.fullmatch(r'[0-9]{16}\.jsonl',entry.filename) or entry.file_size>LIMIT:
                raise ValueError('unrecognized journal')
            yield entry.filename,z.read(entry)


def movement(rows,stamp):
    # Integrate forward speed and measured yaw in the model frame (right positive).
    times,values=rows
    i=bisect.bisect_right(times,stamp)-1
    if i<0 or stamp-times[i]>50_000_000:
        return []
    t=stamp;x=y=heading=0.
    result=[]
    for step in range(1,7):
        stop=stamp+step*500_000_000
        while t<stop:
            if i+1>=len(values) or times[i+1]-times[i]>55_000_000:
                return result
            r=values[i]
            if len(r)!=17 or not r[14] or not finite(r[1],r[5]):
                return result
            end=min(stop,times[i+1]);dt=(end-t)*1e-9
            turn=-r[5]*dt
            # Match turnlab.learned.trajectory.motion_path's body centre.
            c=math.cos(heading+turn/2);s=math.sin(heading+turn/2)
            x+=r[1]*dt*c-1.71*turn*s
            y+=r[1]*dt*s+1.71*turn*c
            heading+=turn;t=end
            if t==times[i+1]:
                i+=1
        result.append([round(x,5),round(y,5)])
    return result


def finite(*values):
    return all(type(x) in (int,float) and math.isfinite(x) for x in values)


def has_features(inputs):
    try:
        for key,shape in [('x',[1,408]),('origin',[1,6,2]),('scene',[1,8]),('turn_context',[1,5])]:
            value=inputs[key]
            fmt={'<f4':'<%df','<f8':'<%dd','>f4':'>%df','>f8':'>%dd'}[value['type']]%math.prod(shape)
            if value['shape']!=shape or not finite(*struct.unpack(fmt,base64.b64decode(value['bytes'],validate=True))):
                return False
    except (KeyError,TypeError,struct.error,ValueError):
        return False
    return True


def matched_target(data,rows):
    return any(r[10:14]==[data.get('proposal'),data.get('side'),data.get('indicator'),data.get('direction_inferred')]
               and finite(r[9],data.get('peak_m')) and abs(r[9]-data['peak_m'])<=1.e-6 for r in rows)


def csvfile(path,columns,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(columns)
        for row in rows:
            writer.writerow(["'"+v if isinstance(v,str) and v.startswith(('=','+','-','@','\t','\r')) else v for v in row])


def analyze(blocks,out):
    out.mkdir(parents=True,exist_ok=False)
    groups=defaultdict(lambda:{k:{} for k in TOPICS})
    frames={};problems=Counter();states=Counter();synthetic=False;lines=0
    with zipfile.ZipFile(out/'logs.zip','w',zipfile.ZIP_DEFLATED) as backup:
        for name,raw in blocks:
            backup.writestr(name,raw)
            for line in raw.splitlines():
                try:
                    entry=json.loads(line);s=entry['snapshot'];boot=s['boot']
                    if not isinstance(boot,str) or s['protocol']!='carrot-turnlab-view-v1':
                        raise ValueError('protocol')
                    events=s.get('events') or {}
                    for topic in TOPICS:
                        for r in events.get(topic,[]):
                            if not isinstance(r,list) or len(r)<2 or not isinstance(r[0],int):
                                raise ValueError('event')
                            groups[boot][topic][r[0]]=r
                    for k in events.get('limited',[]):problems['limited_'+k]+=1
                    lines+=1
                    synthetic|=bool(s.get('fixture'))
                    d=s.get('data')
                    if not d:continue
                    if any(type(d[k])!=int for k in ('model_ns','frame','capture_ns')) or not isinstance(s.get('state'),str):
                        raise ValueError('frame')
                    key=(boot,d['model_ns'],d['frame'])
                    if key in frames:
                        old=frames[key]
                        if s['state']!='applied' and old['state']=='applied':continue
                        if not d.get('proposed') and old['data'].get('proposed'):continue
                    frames[key]=s
                except (ValueError,TypeError,KeyError,IndexError,AttributeError):
                    problems['invalid_record']+=1
    for topic,columns in TOPICS.items():
        csvfile(out/(topic+'.csv'),['boot']+columns.split(),
                ([b]+v for b,group in groups.items() for _,v in sorted(group[topic].items())))
    tracks={};confirmed=defaultdict(list);status=Counter()
    for boot,group in groups.items():
        rows=group['carState'];keys=sorted(rows);tracks[boot]=keys,[rows[t] for t in keys]
        problems['carState_gap_over_55ms']+=sum(b-a>55_000_000 for a,b in zip(keys,keys[1:]))
        for r in group['controlsState'].values():
            if len(r)>=5:status[str(r[4])]+=1
            if len(r)!=15 or not r[3] or r[4]!='control_target':continue
            if not finite(r[8],r[9],r[10],r[11]) or r[8]*r[10]*r[11]<=0 or r[9]*r[10]<=0:
                problems['unexpected_target_direction']+=1
                continue
            confirmed[(boot,r[6],r[5],r[14])].append(r)
    timeline=[];training=0;reasons=Counter();matches=0;complete=0
    with (out/'paths.jsonl').open('w',encoding='utf8') as fp:
        for (boot,stamp,frame),s in sorted(frames.items()):
            d=s['data'];cmp=s.get('comparison') or {};v=s.get('vehicle') or {}
            observed=movement(tracks.get(boot,([],[])),d['capture_ns'])
            matched=matched_target(d,confirmed.get((boot,stamp,frame,d.get('weight')),[]))
            matches+=int(matched)
            complete+=int(len(observed)==6)
            states[s['state']]+=1;reasons[d.get('reason','unknown')]+=1
            inputs=cmp.get('inputs') or {}
            candidate=bool(len(observed)==6 and not s.get('fixture') and has_features(inputs))
            training+=int(candidate)
            timeline.append([boot,stamp,frame,d.get('indicator'),d.get('direction_inferred'),d.get('side'),
                d.get('proposal'),d.get('peak_m'),d.get('reason'),cmp.get('candidate_queued'),bool(cmp.get('mpc')),
                matched,s['state'],v.get('speed_kph'),v.get('steering_deg'),v.get('override'),len(observed),candidate])
            fp.write(json.dumps(dict(boot=boot,data=d,comparison=cmp,vehicle=v,measured_estimate=observed,
                target_event_matched=matched,review_for_training=candidate),ensure_ascii=False)+'\n')
    csvfile(out/'timeline.csv','boot model_ns frame indicator inferred side proposal peak_m reason queued mpc_seen target_event_matched viewer_state speed_kph steering_deg override observed_points review_for_training'.split(),timeline)
    summary=dict(records=lines,frames=len(frames),fixture=synthetic,viewer_states=states,
                 target_frames=len(confirmed),matched_target_frames=matches,complete_motion_estimates=complete,
                 review_for_training=training,reasons=reasons,control_status=status,quality=problems)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(summary,ensure_ascii=False))
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--receipt');source.add_argument('--zip',type=Path)
    parser.add_argument('--full');parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    analyze(local(args.zip) if args.zip else Inbox().blocks(args.receipt,args.full),args.out)
