"""Fixed, signed, owner-requested phone setup. Writes only this app's DATA files.

No arbitrary command/path/URL arguments. No original Jetlink source, firmware,
OS mount, model, Wi-Fi setting, or vehicle control change. No primary restart.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import hmac
import re
import secrets
import stat
import sys
import subprocess
import time
import types

ROOT=Path('/run/carrot-data/sidevision-learning')
PUBLIC_KEY='e79c8d3948950b5c911757b385d56c0aa41ebd9b2bc23e33ffd679916bdd3db0'
OLD_MANAGER='fa9ee5a41877f1c562c0e71fdaf91b481c32d6ee625d9a6b20fade0d1eab371c'
PARKED_MANAGER='a2e5fd301ae1620251159ae0f3bcee6678169399ba0352c3556894ee05cb196c'
PHONE1_MANAGER='766305259591d8d62735fb66f5241beb7bf045aef2a7ecf45d84966c0c0096db'
PHONE2_MANAGER='0226ce70cbfe9dc56b04b844533547b2172823f54ef0fc47ce16b40ee96eeffd'
PHONE4_MANAGER='1fe3170998f92d86e1bf46ebb363af296ac6fed1e6753bbad5776a285438a8f1'
PHONE3_MANAGER='e3c53da90c346678edb42912f4a40bba3f9450e44afd47ecf08e73411a16f7ba'
PHONE5_MANAGER='771b7523f06e90ace2e3b9fa85d575ba80b21f70c9eb6209709a44b4ef846bf4'
PHONE6_MANAGER='a72e8611a3054680d5c468292560a2e576c868d573c9b0de8b45976ae8b9660f'
PHONE7_MANAGER='620e4fd37706786408b89d3b85d188825f6848846490fad4bf3e1218c9ad2abd'
PHONE8_MANAGER = 'c116f7689190ab432bbf98ca5fed9078b92a376c0a1efe12a5102add702cd485'
OLD_HELPERS={'boot.py':'6e19936a1b16c86ea24687286482fad17ce82e1d6dcdb3431a19dc8a98896507',
             'cooperative.py':'2c7de1e09c41c5c3662fd1923bc5112ab25fa50a6363755dde8d9d44a5a320b2'}
INFERENCE='sidevision-review-inference.service'
MAX_RELEASE=8<<20


def digest(data):return hashlib.sha256(data).hexdigest()
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()


def plain(path):
    path=Path(path).absolute()
    for part in (path,*path.parents):
        if part.is_symlink() or getattr(part,'is_junction',lambda:False)():raise ValueError('Linked installation path')
    if path.exists() and path.is_file() and path.stat().st_nlink!=1:raise ValueError('Shared installation file')
    return path


def read_json(path,limit=65536):
    with plain(path).open('rb') as stream:raw=stream.read(limit+1)
    if len(raw)>limit:raise ValueError('Oversized installation record')
    return json.loads(raw)


def verified_source(root=ROOT):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    source=plain(Path(__file__).absolute().parents[2])
    if source.parent!=plain(root/'app-updater/releases'):raise ValueError('Only an installed signed release can perform setup')
    envelope=read_json(source/'release.json',MAX_RELEASE)
    body=envelope['body']
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(PUBLIC_KEY)).verify(
        base64.b64decode(envelope['signature'],validate=True),canonical(body))
    if (body.get('schema')!='sidevision-app-release-v1' or body.get('mobile_setup_schema')!=1 or
            body.get('version')!=source.name or body.get('resident_protocol')!='sidevision-resident-v1' or
            body.get('vehicle_control_enabled') is not False or body.get('changes_models') is not False):
        raise ValueError('Unsupported signed setup release')
    entry=body['files']['tools/sidevision/mobile_manager.py']
    data=base64.b64decode(entry['data'],validate=True)
    if len(data)>128*1024 or len(data)!=entry['bytes'] or digest(data)!=entry['sha256']:
        raise ValueError('Invalid signed manager')
    manager=types.ModuleType('signed_phone_manager')
    exec(compile(data,'<signed-phone-manager>','exec'),manager.__dict__)
    _,files=manager.validate_release(envelope)
    for name,expected in files.items():
        if plain(source/name).read_bytes()!=expected:raise ValueError('Installed signed source changed')
    selected=manager.state(root)
    if selected.get('active')!=source.name or selected.get('transaction'):
        raise ValueError('Wait for the application update to finish before setup')
    return source,body,files,manager


def public_status(root=ROOT):
    result={'supported':True,'complete':False,'reboot_required':False}
    current_boot=None
    try:current_boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    except OSError:pass
    result['boot_id']=current_boot
    try:
        receipt=read_json(root/'mobile-setup.json')
        if receipt.get('state')=='complete':
            result.update(complete=True,version=receipt.get('version'),
                reboot_required=bool(current_boot and receipt.get('reboot_required_at_install',True) and receipt.get('boot_id')==current_boot))
    except FileNotFoundError:pass
    except (OSError,ValueError,TypeError):result['error']='설치 상태를 읽을 수 없습니다.'
    try:
        failure=read_json(root/'mobile-setup-error.json')
        if not result['complete'] or failure.get('time',0)>receipt.get('time',0):
            result.update(error_code=failure.get('error_code'),error=failure.get('error'),detail=failure.get('detail'))
    except (OSError,ValueError,TypeError):pass
    try:
        result['manager_update_required']=bool(result['complete'] and
            digest(plain(root/'app-updater/app_updater.py').read_bytes())!=digest(Path(__file__).with_name('mobile_manager.py').read_bytes()))
    except OSError:result['manager_update_required']=bool(result['complete'])
    try:
        reboot=read_json(root/'mobile-reboot.json')
        result['reboot']={'state':'complete' if current_boot and reboot.get('boot_id')!=current_boot else reboot.get('state'),
                         'error':reboot.get('error'),'requested_at':reboot.get('time')}
    except (OSError,ValueError,TypeError):pass
    try:
        shutdown=read_json(root/'mobile-shutdown.json')
        result['shutdown']={'state':'previous_boot' if current_boot and shutdown.get('boot_id')!=current_boot else shutdown.get('state'),
                           'error':shutdown.get('error'),'requested_at':shutdown.get('time')}
    except (OSError,ValueError,TypeError):pass
    return result


def worker_status(root):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as stream:
        stream.settimeout(3);stream.connect(str(root/'app-updater/control.sock'))
        stream.sendall(b'{"action":"status"}\n')
        with stream.makefile('rb') as incoming:raw=incoming.readline(16385)
    if len(raw)>16384:raise ValueError('Oversized worker response')
    value=json.loads(raw)
    if value.get('ok') is not True:raise ValueError('Worker did not answer')
    return value['result']


def plan(root,source,files,manager):
    if os.uname().machine!='aarch64' or '# R36 (release), REVISION: 4.7' not in Path('/etc/nv_tegra_release').read_text():
        raise ValueError('Unsupported Jetson runtime')
    installed=read_json(root/'install-state.json')
    if installed.get('state')!='complete' or installed.get('control_enabled') is not False:
        raise ValueError('Complete observation-only base installation required')
    if read_json(root/'collection-enabled.json').get('enabled') is not True:raise ValueError('Collection is disabled by the owner')
    from . import cooperative,boot,resident_inference
    if not cooperative.load_config(root,verify_models=True):raise ValueError('Verified cooperative configuration required')
    bootstrap=Path('/usr/lib/systemd/system/sidevision-review-bootstrap.service')
    if plain(bootstrap).read_bytes().replace(b'\r\n',b'\n')!=boot.bootstrap_text(root,cooperative=True).encode():
        raise ValueError('Existing boot registration differs; no OS changes made')
    if plain(root/'systemd'/manager.WORKER).read_text()!=manager.worker_unit(root):raise ValueError('Existing update unit differs')
    observer=plain(root/'systemd'/manager.UNIT).read_text()
    if f'ExecStart={root}/venv/bin/python -B {root}/app-updater/app_updater.py run-observer' not in observer or 'User=jetlink\n' not in observer:
        raise ValueError('Existing observer unit differs')
    mapping={
        'app-updater/app_updater.py':files['tools/sidevision/mobile_manager.py'],
        'tools/sidevision/boot.py':files['tools/sidevision/boot.py'],
        'tools/sidevision/cooperative.py':files['tools/sidevision/cooperative.py'],
        'systemd/'+INFERENCE:resident_inference.unit_text(root).encode(),
        'resident-inference.json':canonical({'schema':1,'enabled':True}),
    }
    for name,new in mapping.items():
        path=plain(root/name)
        if not path.exists():
            if name in ('resident-inference.json','systemd/'+INFERENCE):continue
            raise ValueError('Required installed helper is missing')
        old=path.read_bytes()
        if old==new:continue
        if name=='app-updater/app_updater.py' and digest(old) in (OLD_MANAGER,PARKED_MANAGER,PHONE1_MANAGER,PHONE2_MANAGER,PHONE3_MANAGER,PHONE4_MANAGER,PHONE5_MANAGER,PHONE6_MANAGER,PHONE7_MANAGER,PHONE8_MANAGER):continue
        if name.startswith('tools/sidevision/') and digest(old.replace(b'\r\n',b'\n'))==OLD_HELPERS.get(path.name):continue
        raise ValueError('An installed helper changed independently: '+name)
    return mapping


def restore_files(root,before,written,manager):
    for name,new in reversed(list(written.items())):
        path=plain(root/name)
        if path.read_bytes()!=new:raise RuntimeError('Changed setup file retained for owner review: '+name)
        previous=before[name]
        if previous is None:
            path.unlink()  # Exact newly created setup file only; never a recursive delete.
        else:manager.durable(path,previous)


def install(root,source,body,files,manager,progress=None,manager_only=False):
    if progress:progress.step('verify',force=True)
    mapping=plan(root,source,files,manager)
    if manager_only:
        status=public_status(root)
        if not manager.automatic_enabled(root) or not status['complete'] or status['reboot_required']:
            raise ValueError('Automatic manager upgrade requires completed setup and enabled policy')
        if any(not plain(root/n).is_file() or plain(root/n).read_bytes()!=v
               for n,v in mapping.items() if n!='app-updater/app_updater.py'):
            raise ValueError('Automatic upgrade cannot change boot or inference helpers')
    if progress:progress.step('admission',force=True)
    gate=manager.MaintenanceGate();gate()
    with manager.update_lock(root):
        if manager.state(root).get('transaction'):raise RuntimeError('Application update is still running')
        if (root/'mobile-setup.json').exists():
            prior=read_json(root/'mobile-setup.json')
            if (prior.get('state')=='complete' and prior.get('installed_hashes')=={n:digest(v) for n,v in mapping.items()}
                    and all(plain(root/n).read_bytes()==v for n,v in mapping.items())):
                return prior
        protected=manager.protected_state(root)
        if any('ro' not in value.split(',') for value in protected['mounts'].values()):raise ValueError('Protected filesystems must stay read-only')
        observer=manager.command('systemctl','show',manager.UNIT,'-p','MainPID','-p','NRestarts','-p','ActiveState')
        before={name:(plain(root/name).read_bytes() if plain(root/name).exists() else None) for name in mapping}
        reboot_required=any(before[n]!=v for n,v in mapping.items() if n!='app-updater/app_updater.py')
        try:
            prior=read_json(root/'mobile-setup.json')
            reboot_required=reboot_required or (prior.get('reboot_required_at_install',True) and prior.get('boot_id')==manager.boot_id())
        except FileNotFoundError:pass
        if progress:progress.step('backup',force=True)
        backup=plain(root/'installation'/('mobile-setup-'+body['version']))
        backup.mkdir(parents=True,exist_ok=True)
        snapshot={'version':body['version'],'files':{n:base64.b64encode(v).decode() if v is not None else None for n,v in before.items()}}
        if (backup/'before.json').exists():
            saved=read_json(backup/'before.json',1<<20)
            if saved.get('version')!=body['version'] or set(saved.get('files',{}))!=set(mapping):raise ValueError('Unknown setup backup retained')
        else:manager.durable(backup/'before.json',snapshot)
        gate();written={};stopped=False
        try:
            manager.command('systemctl','stop',manager.WORKER);stopped=True
            if progress:progress.step('install',force=True)
            # Only DATA helper files and our own new service. The primary and
            # observer remain running. Boot registration itself is unchanged.
            for index,(name,new) in enumerate(mapping.items(),1):
                gate()
                path=plain(root/name)
                current=path.read_bytes() if path.exists() else None
                if current!=before[name]:raise RuntimeError('File changed during setup')
                if current!=new:manager.durable(path,new);written[name]=new
                if progress:progress.step('install',index,len(mapping))
            if progress:progress.step('service',force=True)
            manager.command('systemctl','start',manager.WORKER)
            until=time.monotonic()+10
            while True:
                try:
                    if worker_status(root).get('manager_version')==manager.MANAGER_VERSION:break
                except (OSError,ValueError):pass
                if time.monotonic()>=until:raise RuntimeError('Updated manager did not answer')
                time.sleep(.2)
            if manager.protected_state(root)!=protected or manager.command('systemctl','show',manager.UNIT,'-p','MainPID','-p','NRestarts','-p','ActiveState')!=observer:
                raise RuntimeError('Protected service/settings changed independently')
            gate()
            if progress:progress.step('finalize',force=True)
            receipt={'state':'complete','version':body['version'],'manager_version':manager.MANAGER_VERSION,
                'boot_id':manager.boot_id(),'reboot_required_at_install':bool(reboot_required),'primary_restarted':False,
                'observer_restarted':False,'root_or_efi_modified':False,'time':time.time(),
                'installed_hashes':{n:digest(v) for n,v in mapping.items()}}
            manager.durable(root/'mobile-setup.json',receipt)
            return receipt
        except BaseException:
            if stopped:manager.command('systemctl','stop',manager.WORKER)
            restore_files(root,before,written,manager)
            if stopped:manager.command('systemctl','start',manager.WORKER)
            raise


def reboot(root,manager):
    with manager.update_lock(root):
        if manager.state(root).get('transaction'):raise ValueError('Update still running')
        manager.MaintenanceGate()()
        record={'state':'requested','boot_id':manager.boot_id(),'time':time.time()}
        manager.durable(root/'mobile-reboot.json',record)
        try:manager.command('systemctl','reboot')
        except Exception as error:
            manager.durable(root/'mobile-reboot.json',{**record,'state':'failed','error':'젯슨 재부팅 요청에 실패했습니다.'})
            raise
    return {'reboot_requested':True}


BENCH_GRANT = Path('/run/carrot-sidevision-bench-shutdown.json')
BENCH_TTL = 180
BENCH_CODE = re.compile(r'[A-Fa-f0-9]{24}\Z')


def require_bench_console():
    # A web request, SSH PTY, pipe, or cron is not physical console authorization.
    if not all(os.isatty(fd) and re.fullmatch(r'/dev/tty[1-6]', os.ttyname(fd))
               for fd in (0, 1)) or os.ttyname(0) != os.ttyname(1):
        raise PermissionError('젯슨 본체의 관리자 콘솔에서만 정비모드를 열 수 있습니다.')


def require_no_known_comma_link(manager):
    # This is an additional veto, not proof of safety. Local admin must confirm
    # physical separation from the vehicle before arming.
    rows = json.loads(manager.command('ip', '-j', '-4', 'addr', 'show'))
    if not isinstance(rows, list):
        raise ValueError('젯슨 연결 상태를 확인할 수 없습니다.')
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('flags'), list):
            raise ValueError('젯슨 연결 상태를 확인할 수 없습니다.')
        if 'LOWER_UP' in row['flags'] and any(
                str(item.get('local', '')).startswith('192.168.60.')
                for item in row.get('addr_info', [])):
            raise ValueError('차량 확인용 연결이 살아 있어 정비 종료를 사용할 수 없습니다.')


def arm_bench_shutdown(root, manager):
    require_bench_console()
    if input('젯슨을 차량에서 물리적으로 분리했다면 BENCH를 입력하세요: ').strip() != 'BENCH':
        raise ValueError('정비모드를 열지 않았습니다.')
    with manager.update_lock(root):
        if manager.state(root).get('transaction'):
            raise ValueError('Update still running')
        require_no_known_comma_link(manager)
        code = secrets.token_hex(12)
        record = {'boot': manager.boot_id(), 'issued': time.monotonic(),
                  'digest': hashlib.sha256(code.encode('ascii')).hexdigest()}
        # /run is root-owned. Publish atomically, with no readable code on disk.
        pending = BENCH_GRANT.with_name('.carrot-bench-' + secrets.token_hex(8))
        fd = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            with os.fdopen(fd, 'w', encoding='ascii') as out:
                json.dump(record, out)
            os.replace(pending, BENCH_GRANT)
        finally:
            pending.unlink(missing_ok=True)
    print('종료 정비 코드 (3분, 1회): ' + code, flush=True)
    return {'bench_armed': True}


def consume_bench_shutdown(manager, code):
    if not isinstance(code, str) or not BENCH_CODE.fullmatch(code):
        raise ValueError('정비 종료 코드를 확인하세요.')
    try:
        fd = os.open(BENCH_GRANT, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'r', encoding='ascii') as stream:
            st = os.fstat(stream.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_uid != 0 or stat.S_IMODE(st.st_mode) != 0o600 or st.st_size > 512:
                raise ValueError('관리자 정비 허가 파일이 올바르지 않습니다.')
            record = json.loads(stream.read(513))
        if (not isinstance(record, dict) or record.get('boot') != manager.boot_id()
                or type(record.get('issued')) not in (int, float)
                or not 0 <= time.monotonic() - record['issued'] <= BENCH_TTL
                or not isinstance(record.get('digest'), str)
                or not hmac.compare_digest(record['digest'], hashlib.sha256(code.lower().encode('ascii')).hexdigest())):
            raise ValueError('정비 종료 코드가 틀렸거나 만료되었습니다.')
    except FileNotFoundError:
        raise ValueError('젯슨 본체에서 관리자 정비모드를 먼저 열어 주세요.') from None
    require_no_known_comma_link(manager)
    BENCH_GRANT.unlink()


def shutdown(root,manager,bench_code=None):
    """Normal shutdown uses the stationary gate; bench requires a separate local grant."""
    with manager.update_lock(root):
        if manager.state(root).get('transaction'):raise ValueError('Update still running')
        if bench_code is None:
            manager.MaintenanceGate()()
        else:
            try:
                consume_bench_shutdown(manager, bench_code)
            except (OSError, ValueError) as error:
                raise manager.UpdateBlocked('bench_shutdown_denied', str(error)) from error
        record={'state':'requested','boot_id':manager.boot_id(),'time':time.time()}
        manager.durable(root/'mobile-shutdown.json',record)
        try:manager.command('systemctl','poweroff')
        except Exception:
            manager.durable(root/'mobile-shutdown.json',{**record,'state':'failed','error':'젯슨 종료 요청에 실패했습니다.'})
            raise
    return {'shutdown_requested':True}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('install','reboot','shutdown','check','auto-manager','arm-bench-shutdown'))
    args=parser.parse_args()
    if os.geteuid()!=0:raise PermissionError('This fixed action needs the installed owner sudo authorization')
    def interrupted(*_):raise KeyboardInterrupt('Setup service was interrupted')
    signal.signal(signal.SIGTERM,interrupted)
    manager=None;progress=None
    try:
        source,body,files,manager=verified_source()
        # Bound fixed systemctl/findmnt calls. No shell, user commands or paths.
        manager.command=lambda *items:subprocess.check_output(list(map(str,items)),text=True,
            stderr=subprocess.STDOUT,timeout=15).strip()
        if args.action=='check':
            plan(ROOT,source,files,manager);result={'checked':True}
        elif args.action in ('install','auto-manager'):
            progress=manager.Progress(ROOT,'setup')
            result=install(ROOT,source,body,files,manager,progress=progress,manager_only=args.action=='auto-manager')
            progress.finish()
        elif args.action=='shutdown':
            # The existing fixed sudo action remains unchanged. Never accept a
            # command, path, or additional arguments from the HTTP request.
            raw = b'' if os.isatty(0) else sys.stdin.buffer.read(64)
            if raw and (len(raw) != 25 or not raw.endswith(b'\n')):
                raise manager.UpdateBlocked('bench_shutdown_denied','정비 종료 요청 형식이 올바르지 않습니다.')
            result=shutdown(ROOT,manager,raw[:-1].decode('ascii') if raw else None)
        elif args.action=='arm-bench-shutdown':result=arm_bench_shutdown(ROOT,manager)
        else:result=reboot(ROOT,manager)
        print(json.dumps(result,ensure_ascii=False))
    except Exception as error:
        if progress:
            try:progress.finish(error)
            except (OSError,ValueError,RuntimeError):pass
        if manager is not None and isinstance(error,manager.UpdateBlocked):code,message=error.code,str(error)
        elif args.action=='reboot':code,message='reboot_failed','젯슨 재부팅 요청을 완료하지 못했습니다. 상태를 확인한 뒤 다시 시도하세요.'
        elif args.action=='shutdown':code,message='shutdown_failed','젯슨 종료 요청을 완료하지 못했습니다. 상태를 확인한 뒤 다시 시도하세요.'
        else:code,message='setup_failed','설정을 완료하지 못했습니다. 기존 파일을 보존했습니다. 진단 기록을 확인해 주세요.'
        if code=='comma_update_required':message='콤마의 sidevision-review도 최신으로 업데이트한 뒤 다시 누르세요. 지금은 실제 Offroad 대기 화면에서도 설정할 수 있습니다.'
        record={'state':'failed','error_code':code,'error':message,'detail':type(error).__name__+': '+str(error)[:400],'time':time.time()}
        if manager is not None:
            if args.action=='shutdown':
                manager.durable(ROOT/'mobile-shutdown.json',{**record,'boot_id':manager.boot_id()})
            else:manager.durable(ROOT/'mobile-setup-error.json',record)
        print(json.dumps(record,ensure_ascii=False),flush=True)
        raise SystemExit(1)


if __name__=='__main__':
    # Fixed module execution gives plan() its signed package imports.
    main()
