"""CPU-only candidate regression checks. No device access or deploy credential."""
import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

SIGNAL = ['openpilot/selfdrive/controls/tests/'+n for n in (
    'test_atc_dashed_lane.py','test_tesla_turn_journey.py','test_desire_helper_stalk.py','test_assistant_lane.py')]
SIGNAL += ['openpilot/selfdrive/selfdrived/tests/test_atc_lane_audio.py']
SIGNAL += ['tools/jetlink/'+n for n in ('test_blinker.py','test_blinker_auto.py','test_blinker_tbt.py')]
JETLINK = ['tools/jetlink/'+n for n in ('test_connection_startup.py','test_jetson_preparation.py',
    'test_protocol_compat.py','test_v3.py','test_output_validation.py','test_shared_input.py',
    'test_packed_codec.py','test_stateful_protocol.py','test_request_chunks.py','test_input_overlap.py')]
SIDEVISION = ['openpilot/common/tests/test_sidevision_viewer.py',
    'openpilot/selfdrive/carrot/server/tests/test_sidevision_review.py',
    'openpilot/selfdrive/carrot/server/tests/test_sidevision_shadow.py']


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--tmp',type=Path,required=True)
    parser.add_argument('--git-fixtures',type=Path,required=True)
    parser.add_argument('--branch',choices=['sidevision-review','cd210-native-research'],default='sidevision-review')
    parser.add_argument('--suite',choices=['signals','audio','jetlink','sidevision','branch-picker','maintenance-qr','cd210','model-switch','camera-ingress'])
    args=parser.parse_args()
    root=args.repo.resolve();out=args.out.resolve();tmp=args.tmp.resolve()
    out.mkdir(parents=True,exist_ok=True);tmp.mkdir(parents=True,exist_ok=True)
    args.git_fixtures.mkdir(parents=True,exist_ok=True)
    if os.environ.get('UPSTREAM_SYNC_TOKEN'):
        raise RuntimeError('Candidate validation must not receive a publication credential')
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
             SIDEVISION_TARGET_ROOT=str(root),TMPDIR=str(tmp),SIDEVISION_TEST_ROOT=str(tmp),
             PYTHONPATH=os.pathsep.join([str(root),str(root/'opendbc_repo'),str(root/'tools/jetlink'),
                 str(root/'third_party/jetlink'),os.environ.get('PYTHONPATH','')]))
    py=[sys.executable,'-B']
    ordinary=py+['-m','pytest','-c','/dev/null','--noconftest','-q']
    signal=py+['tools/signal_validation/run.py']
    suites=[
      ('signals',signal+SIGNAL,753,0),
      ('audio',signal+['openpilot/selfdrive/ui/tests/test_soundd.py','-k','not timeout'],50,0),
      ('jetlink',ordinary+JETLINK,286,1),
      ('sidevision',ordinary+SIDEVISION,19,0),
      ('branch-picker',ordinary+['openpilot/selfdrive/carrot/server/tests/test_git_config.py'],68,0),
      ('maintenance-qr',ordinary+[str(Path(__file__).with_name('candidate_contracts.py').resolve())],24,0),
    ]
    if args.branch == 'cd210-native-research':
        suites.extend([
            ('cd210',ordinary+[str(Path(__file__).with_name('cd210_contracts.py').resolve())],17,0),
            ('model-switch',ordinary+['tools/jetlink/test_viewer_model_switch.py'],14,0),
            ('camera-ingress',ordinary+['tools/sidevision_track'],166,0),
        ])
    elif args.suite in ('cd210','model-switch','camera-ingress'):
        raise RuntimeError('CD210 contracts require the CD210 target branch')
    results=[]
    for name,command,minimum,allowed_skip in suites:
        if args.suite and name != args.suite: continue
        report=out/(name+'.xml')
        temp=args.git_fixtures.resolve() if name=='branch-picker' else tmp/name
        command += ['-p','no:cacheprovider','-s','--maxfail=1','--confcutdir='+str(root),
                    '--rootdir='+str(root),'--basetemp='+str(temp),'--junitxml='+str(report)]
        start=time.monotonic()
        result=subprocess.run(command,cwd=root,env=env,capture_output=True,text=True,timeout=600)
        (out/(name+'.txt')).write_text(result.stdout+result.stderr,encoding='utf-8')
        row={'suite':name,'exit_code':result.returncode,'seconds':round(time.monotonic()-start,2)}
        if report.exists():
            cases=ET.parse(report).getroot().findall('.//testcase')
            row.update(tests=len(cases),skipped=sum(c.find('skipped') is not None for c in cases),
                       failed=sum(c.find('failure') is not None or c.find('error') is not None for c in cases))
        good=(not result.returncode and row.get('tests',0)-row.get('skipped',0)>=minimum
              and row.get('skipped',0)<=allowed_skip and not row.get('failed',1))
        row['passed']=good;results.append(row)
        print(json.dumps(row),flush=True)
        print('\n'.join((result.stdout+result.stderr).splitlines()[-5 if good else -45:]),flush=True)
        (out/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
        if not good: return 1
    # Check candidate integration Python syntax without writing bytecode.
    for relative in ('openpilot/selfdrive/modeld/modeld.py','openpilot/selfdrive/modeld/sidevision_replay.py',
                     'openpilot/selfdrive/modeld/sidevision_adapter.py','openpilot/selfdrive/ui/jetson_viewer.py',
                     'openpilot/selfdrive/ui/widgets/jetson_viewer_dialog.py'):
        ast.parse((root/relative).read_text(encoding='utf-8'),filename=relative)
    summary=os.environ.get('GITHUB_STEP_SUMMARY')
    if summary:
        with open(summary,'a',encoding='utf-8') as stream:
            stream.write('\n## Candidate regression checks\n\n|Suite|Tests|Skipped|Result|\n|---|---:|---:|---|\n')
            for r in results:stream.write(f"|{r['suite']}|{r['tests']}|{r['skipped']}|passed|\n")
            stream.write('\nCPU/loopback regression coverage; no native vehicle build or on-road hardware validation.\n')
    return 0


if __name__=='__main__':raise SystemExit(main())
