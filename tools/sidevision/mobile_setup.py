"""Fixed, signed phone setup and recovery of the inactive R2 preload on DATA.

No arbitrary command/path/URL arguments. Installs the signed model-update helper;
this setup step does not replace models or restart the primary service.
"""
import argparse
import base64
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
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
PHONE9_MANAGER = '26e674aba81b83b6b9fa1121d3da7deb35d399769ca3e8fffde71c652a27799b'
PHONE10_MANAGER = '30dc4164acae3c031ae9bf36ae56d4bc1fea08032ac4b712656533ef74f2515c'
PHONE11_MANAGER = 'e69ff91d650ec5af64b4c0d8c03b264b17a488fcd64b108d7b33f94e86dae25e'
PHONE12_MANAGER = 'daf79aa4a8f5405d15046fe98bcfe2aa5208420433039a8c751fa40c1dff749b'
PHONE13_MANAGER = '83b695acc25ed1ad4eb36762575ece787feddef6aaa9b264464fb9e365c2e253'
PHONE14_MANAGER = '4b2839c349b52911679576654f5eebfa59255d54854a9362e677c63ecf77a029'
PHONE15_MANAGER = 'af233b0d70623b23ed712648c318447bd9ff475b507c95d6ee9a6dad7b8f6442'
PHONE16_MANAGER = '3342601b5eb74e24c07639a6cc35bcb0d545592b5d037c7172ab8e7798527944'
PHONE17_MANAGER = '05bbaffc6ace00ee81c52332070d5a4b00678100b0106f8534b50f658b1684e2'
PRE_ACTIVATION_BOOT = '8cc4b24fc4bf761845ea4cdf84d0fa8d30867bceab0c382a669bf1e92864fdaa'
PRE_MODEL_BOOT = '8fdf3e67453aac75385a2d1bb592960a55cb0c9aa159d0002f7680e5e8a00492'
OLD_HELPERS={'boot.py':'6e19936a1b16c86ea24687286482fad17ce82e1d6dcdb3431a19dc8a98896507',
             'cooperative.py':'2c7de1e09c41c5c3662fd1923bc5112ab25fa50a6363755dde8d9d44a5a320b2'}
# Only migrate the DATA bootstrap from known signed releases.
GPU_HELPERS = {
    'tools/sidevision/gpu_schedule.py': frozenset((
        '002d5c1f73b27ca432a8bd259bce74deabcdc313d5f1406e5a8a10a0f5a3329a',
        '862859fa3d3bd61b551f54174eaaa537847178661db22c124d4407c6b5ff3de3',
        'a8966cdb158dac2ff35d3eb77a092b1e97c1198c6289d4c48bb0b8d7828c088d',
        'bc6a9157b5628c4513d3d3458a1f0fe009cdf3828fd6694a2df57434e27d37ed',
        '820a7e201a3d9a0efe9ed33e4f96e4591bc6af28c3edb54afeae01aa2e6212c0',
        'ea2b638249c1a3d6265b6274729606c330e16c21b50b37e323b496fe74d324c2',
        'f7e2e2d5e5db134ea370dcb53a3ca43511acec405de6287aeea2a8bed10ab21f',
        'ba745277de3e2ecf8bbfcc789158062180abb452a11e01b2f13e38cd533ae71f',
        '887b55f9370185c894d374d700ad0b7bb19d8879c17f989fad4e30517981fea2',
        '49de7e3965bf68e5edcbdfd5ea2f3f5ab6ef83aabc985e03d54dd17bcd6674e3',
        '7546071995e2dbc473ce35d9bde1a2e856aad3d0b53893f20b590c0bdf73522e',
    )),
    'tools/sidevision/cooperative_host.py': frozenset((
        '08c6a40039c7dbb882b216fe5e13054d0c54ddfedcac48d634747af42aa7a1ba',
        'e6136aba4f59c16d443de4adb12f70cd59e4ea16141ba90b0153b974c361de7f',
        '754ed23656ed8e35acd6e07fd19d7665ba70fb184b776aa8c8632e01beee6976',
        'fee82c3784efbb3497bc5b665e4081c6120a6e733a87aac413e416d5deedb6ed',
        'ecd8740efed120c4120ee202c50ce84cb778c40885281c330946a0e6fe42caca',
        '8c01e2f32e36a27a6019b5e7c11ede94b87b71906cbca5f694ee89e3064dbe98',
        '60d5d5a27f14a0ae093b546857a77821708dbe30c14d25686570c8aa0537362d',
    )),
    'tools/sidevision/cooperative.py': frozenset((
        'd4132e0ac8f26c20e7e92519d4a8eab9a5e9f53f6b1c5ee9a91c40790f8e8787',
        'b1ecc6b6587a1a16d616e179c5c7b6b005d3857f345213d6d13799b8908cf821',
    )),
}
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


class SetupBusy(RuntimeError):
    pass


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
            body.get('vehicle_control_enabled') is not False or type(body.get('changes_models')) is not bool):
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
    if selected.get('active')!=source.name:
        raise ValueError('Wait for the application update to finish before setup')
    if selected.get('transaction'):
        raise SetupBusy('Application activation in progress')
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
            result.update(complete=True,version=receipt.get('version'),gpu_changed=receipt.get('gpu_changed') is True,
                reboot_required=bool(current_boot and receipt.get('reboot_required_at_install',True) and receipt.get('boot_id')==current_boot))
    except FileNotFoundError:pass
    except (OSError,ValueError,TypeError):result['error']='설치 상태를 읽을 수 없습니다.'
    try:
        failure=read_json(root/'mobile-setup-error.json')
        if not result['complete'] or failure.get('time',0)>receipt.get('time',0):
            result.update(error_code=failure.get('error_code'),error=failure.get('error'),detail=failure.get('detail'))
    except (OSError,ValueError,TypeError):pass
    try:
        components={'app-updater/app_updater.py':'mobile_manager.py',
                    'app-updater/perception_updates.py':'perception_updates.py',
                    'tools/sidevision/boot.py':'boot.py'}
        def differs(installed, source):
            return digest(plain(root/installed).read_bytes()) != digest(Path(__file__).with_name(source).read_bytes())
        result['gpu_update_required'] = result['complete'] and any(
            differs(path, Path(path).name) for path in GPU_HELPERS)
        result['manager_update_required'] = result['gpu_update_required'] or (
            result['complete'] and any(differs(path, name) for path,name in components.items()))
    except (OSError,ValueError):
        result['manager_update_required']=bool(result['complete'])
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
        'app-updater/perception_updates.py':files['tools/sidevision/perception_updates.py'],
        'tools/sidevision/boot.py':files['tools/sidevision/boot.py'],
        **{path:files[path] for path in GPU_HELPERS},
        'systemd/'+INFERENCE:resident_inference.unit_text(root).encode(),
        'resident-inference.json':canonical({'schema':1,'enabled':True}),
    }
    for name,new in mapping.items():
        path=plain(root/name)
        if not path.exists():
            if name in ('resident-inference.json','systemd/'+INFERENCE,'app-updater/perception_updates.py'):continue
            raise ValueError('Required installed helper is missing')
        old=path.read_bytes()
        if old==new:continue
        if name in GPU_HELPERS and digest(old.replace(b'\r\n',b'\n')) in GPU_HELPERS[name]:continue
        if (name=='app-updater/perception_updates.py'
                and digest(old.replace(b'\r\n',b'\n'))=='bb940853ae989bcf5fe4c8c11189b235d481eafa85fd2508ed483e5873a1986e'):
            continue  # Verified two-engine update helper in the preceding signed release.
        if name=='app-updater/app_updater.py' and digest(old) in (OLD_MANAGER,PARKED_MANAGER,PHONE1_MANAGER,PHONE2_MANAGER,PHONE3_MANAGER,PHONE4_MANAGER,PHONE5_MANAGER,PHONE6_MANAGER,PHONE7_MANAGER,PHONE8_MANAGER,PHONE9_MANAGER,PHONE10_MANAGER,PHONE11_MANAGER,PHONE12_MANAGER,PHONE13_MANAGER,PHONE14_MANAGER,PHONE15_MANAGER,PHONE16_MANAGER,PHONE17_MANAGER):continue
        if name=='tools/sidevision/boot.py' and digest(old.replace(b'\r\n',b'\n')) in (PRE_MODEL_BOOT,PRE_ACTIVATION_BOOT):continue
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
        required = body.get('completion_policy') == manager.COMPLETION_POLICY
        if (not manager.automatic_enabled(root) and not required) or not status['complete'] or status['reboot_required']:
            raise ValueError('Automatic manager upgrade requires completed setup and enabled policy')
        migration={'app-updater/app_updater.py','app-updater/perception_updates.py','tools/sidevision/boot.py',*GPU_HELPERS}
        if any(not plain(root/n).is_file() or plain(root/n).read_bytes()!=v
               for n,v in mapping.items() if n not in migration):
            raise ValueError('Unexpected inference or cooperative setup change')
    if progress:progress.step('admission',force=True)
    gate=manager.MaintenanceGate();gate()
    with ExitStack() as stack:
        try:
            stack.enter_context(manager.update_lock(root))
        except BlockingIOError as error:
            # Retry only lock contention before any writes, never an I/O
            # error during installation, health checks or rollback.
            raise SetupBusy('Application update lock is held') from error
        selected=manager.state(root)
        if selected.get('active') != body['version']:
            raise RuntimeError('Active application changed during setup')
        completion = selected.get('completion') or {}
        if selected.get('transaction') or (completion.get('stage') == 'reboot_requested'
                and completion.get('boot_id') == manager.boot_id()):
            raise SetupBusy('Active application changed during setup')
        if (root/'mobile-setup.json').exists():
            prior=read_json(root/'mobile-setup.json')
            if (prior.get('state')=='complete' and prior.get('installed_hashes')=={n:digest(v) for n,v in mapping.items()}
                    and all(plain(root/n).read_bytes()==v for n,v in mapping.items())):
                return prior
        protected=manager.protected_state(root)
        if any('ro' not in value.split(',') for value in protected['mounts'].values()):raise ValueError('Protected filesystems must stay read-only')
        observer=manager.command('systemctl','show',manager.UNIT,'-p','MainPID','-p','NRestarts','-p','ActiveState')
        before={name:(plain(root/name).read_bytes() if plain(root/name).exists() else None) for name in mapping}
        # The plan was checked before taking the update lock. Recheck fixed
        # helper bytes against the allowlist inside it before any backup/write.
        for name,known in GPU_HELPERS.items():
            old=before[name]
            if old!=mapping[name] and (old is None or digest(old.replace(b'\r\n',b'\n')) not in known):
                raise ValueError('Unrecognized installed GPU helper: '+name)
        # The host is never hot-patched. A normal update reboot activates the
        # helper pair. If it already happened, keep the reboot notice visible.
        changed={n for n,v in mapping.items() if before[n]!=v}
        gpu_changed=bool(changed.intersection(GPU_HELPERS))
        reboot_required=gpu_changed or (not manager_only and bool(changed-{'app-updater/app_updater.py'}))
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
            # A helper-only update needs no service interruption.
            if changed.difference(GPU_HELPERS):
                manager.command('systemctl','stop',manager.WORKER);stopped=True
            if progress:progress.step('install',force=True)
            # Only DATA helper files and our own new service. The primary and
            # observer remain running. Boot registration itself is unchanged.
            for index,(name,new) in enumerate(mapping.items(),1):
                gate()
                path=plain(root/name)
                current=path.read_bytes() if path.exists() else None
                if current!=before[name]:raise RuntimeError('File changed during setup')
                if current!=new:
                    manager.durable(path,new);written[name]=new
                    if plain(path).read_bytes()!=new:raise RuntimeError('Setup file verification failed')
                if progress:progress.step('install',index,len(mapping))
            if progress:progress.step('service',force=True)
            manager.ensure_completion(root, migration=True)
            if stopped:manager.command('systemctl','start',manager.WORKER)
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
                'boot_id':manager.boot_id(),'reboot_required_at_install':bool(reboot_required),'gpu_changed':gpu_changed,'primary_restarted':False,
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
        selection = manager.state(root)
        if (manager.completion_pending(selection) and
                selection['completion'].get('stage') not in ('awaiting_boot','verification_failed')):
            raise manager.UpdateBlocked('completion_required', '필수 업데이트 작업에서 콤마 Git Pull 확인 후 자동으로 재부팅합니다.')
        queued = manager.pending_install(root)
        if queued and (queued['manual'] or manager.automatic_enabled(root)):
            if not queued.get('boot_id'):
                raise manager.UpdateBlocked('install_pending','설정 업데이트와 설치 준비가 끝나면 다시 시도하세요.')
            if (plain(root/'tools/sidevision/boot.py').read_bytes().replace(b'\r\n',b'\n')
                    != Path(__file__).with_name('boot.py').read_bytes().replace(b'\r\n',b'\n')):
                raise manager.UpdateBlocked('manager_required','설정 업데이트를 완료한 뒤 재부팅하세요.')
        target=manager.park_target(root)
        with ExitStack() as stack:
            try:
                stack.enter_context(manager.idle_backup(root))
            except BlockingIOError as error:
                raise manager.UpdateBlocked('usb_backup','USB 백업이 끝난 뒤 다시 시도하세요.') from error
            if target:
                mode=manager.confirm_manual_update(root,target)
                stack.enter_context(manager.update_lock(root,viewer=True))
                if target!=manager.park_target(root):
                    raise manager.UpdateBlocked('update_in_progress','업데이트 예약이 변경됐습니다. 다시 확인하세요.')
            else:
                manager.MaintenanceGate()()
            record={'state':'requested','boot_id':manager.boot_id(),'time':time.time()}
            manager.durable(root/'mobile-reboot.json',record)
            try:
                if target and manager.manual_update_mode(root)!=mode:
                    raise manager.UpdateBlocked('vehicle_state_changed','연결 또는 차량 상태가 변경됐습니다.')
                manager.command('systemctl','reboot')
            except Exception:
                manager.durable(root/'mobile-reboot.json',{**record,'state':'failed','error':'젯슨 재부팅 요청에 실패했습니다.'})
                raise
    return {'reboot_requested':True}


def model_reboot(root, manager, version, payload):
    """One confirmed, time-bounded request. Only a verified comma ack permits local reboot."""
    from . import model_switch
    if (not isinstance(payload, dict) or set(payload) != {'model', 'expected', 'started'}
            or payload['model'] not in model_switch.CHOICES or not isinstance(payload['expected'], str)
            or len(payload['expected']) != 64 or type(payload['started']) not in (int, float)
            or not 0 <= time.monotonic()-payload['started'] < 5):
        raise ValueError('재부팅 요청을 다시 확인하세요.')
    with ExitStack() as stack:
        try:
            stack.enter_context(manager.update_lock(root))
            stack.enter_context(manager.update_lock(root, viewer=True))
            stack.enter_context(manager.idle_backup(root))
        except BlockingIOError as error:
            raise ValueError('업데이트 또는 USB 백업이 끝난 뒤 다시 시도하세요.') from error
        state = manager.state(root)
        if (state.get('active') != version or state.get('transaction') or manager.completion_pending(state)
                or manager.pending_install(root) or manager.park_target(root)):
            raise ValueError('예약된 업데이트와 설치를 먼저 완료하세요.')
        boot = manager.boot_id()
        for name in ('mobile-reboot.json', 'mobile-shutdown.json'):
            previous = manager.optional_record(root/name)
            if previous.get('state') == 'requested' and previous.get('boot_id') == boot:
                raise ValueError('젯슨 전원 요청이 진행 중입니다.')
        model_switch.request_pair(manager, payload['model'], payload['expected'], payload['started'])
        try:
            manager.command('systemctl', 'reboot')
        except Exception as error:
            raise ValueError('콤마는 요청을 수락했지만 젯슨 재부팅에 실패했습니다. 정차 상태에서 젯슨을 다시 시작하세요.') from error
        manager.durable(root/'mobile-reboot.json', {'state':'requested', 'boot_id':boot, 'time':time.time(),
                                                    'model':payload['model'], 'comma_requested':True})
        return {'reboot_requested': True, 'comma_requested': True}


def shutdown(root,manager):
    """Graceful poweroff, only after the existing fresh stationary admission."""
    with manager.update_lock(root):
        if manager.state(root).get('transaction'):raise ValueError('Update still running')
        manager.MaintenanceGate()()
        record={'state':'requested','boot_id':manager.boot_id(),'time':time.time()}
        manager.durable(root/'mobile-shutdown.json',record)
        try:manager.command('systemctl','poweroff')
        except Exception:
            manager.durable(root/'mobile-shutdown.json',{**record,'state':'failed','error':'젯슨 종료 요청에 실패했습니다.'})
            raise
    return {'shutdown_requested':True}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('install','reboot','shutdown','check','auto-manager','model-reboot','install-springbok','storage-plan','storage-grow'))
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
        elif args.action in ('storage-plan', 'storage-grow'):
            from . import data_expand
            expected = None
            if args.action == 'storage-grow':
                raw = sys.stdin.buffer.readline(129)
                request = json.loads(raw)
                if (len(raw) > 128 or not isinstance(request, dict) or set(request) != {'revision'}
                        or not isinstance(request['revision'], str) or len(request['revision']) != 64):
                    raise ValueError('확장 확인 정보가 만료됐습니다.')
                expected = request['revision']
            result = data_expand.maintain(ROOT, manager, source.name, expected)
        elif args.action=='install-springbok':
            from . import springbok
            def report(stage, received):
                print(json.dumps({'model_stage':stage, 'received':received}), flush=True)
            result=springbok.prepare(ROOT,manager,source.name,report)
        elif args.action=='model-reboot':
            raw=sys.stdin.buffer.readline(513)
            if len(raw)>512:raise ValueError('잘못된 재부팅 요청입니다.')
            result=model_reboot(ROOT,manager,source.name,json.loads(raw))
        elif args.action=='shutdown':result=shutdown(ROOT,manager)
        else:result=reboot(ROOT,manager)
        print(json.dumps(result,ensure_ascii=False))
    except Exception as error:
        if progress:
            try:progress.finish(error)
            except (OSError,ValueError,RuntimeError):pass
        if isinstance(error,SetupBusy):code,message='update_in_progress','앱 전환이 끝나면 설정을 다시 확인합니다.'
        elif manager is not None and isinstance(error,manager.UpdateBlocked):code,message=error.code,str(error)
        elif args.action=='model-reboot':
            code='model_reboot_failed'
            message=str(error)[:160] if isinstance(error,ValueError) else '재부팅 요청을 확인하지 못했습니다. 두 기기 상태를 확인하세요.'
        elif args.action in ('storage-plan', 'storage-grow'):
            code = 'storage_failed'
            message = (str(error)[:160] if isinstance(error, ValueError) else
                       'SSD 상태를 확인하지 못했습니다. 전원을 유지하고 확장 가능 여부를 다시 확인하세요.')
        elif args.action=='install-springbok':
            code='model_install_failed'
            message=str(error)[:160] if isinstance(error,ValueError) else 'Springbok 설치에 실패했습니다. 인터넷 연결과 저장 공간을 확인하세요.'
        elif args.action=='reboot':code,message='reboot_failed','젯슨 재부팅 요청을 완료하지 못했습니다. 상태를 확인한 뒤 다시 시도하세요.'
        elif args.action=='shutdown':code,message='shutdown_failed','젯슨 종료 요청을 완료하지 못했습니다. 상태를 확인한 뒤 다시 시도하세요.'
        else:code,message='setup_failed','설정을 완료하지 못했습니다. 기존 파일을 보존했습니다. 진단 기록을 확인해 주세요.'
        if code=='comma_update_required':message='콤마의 sidevision-review도 최신으로 업데이트한 뒤 다시 누르세요. 지금은 실제 Offroad 대기 화면에서도 설정할 수 있습니다.'
        record={'state':'failed','error_code':code,'error':message,'detail':type(error).__name__+': '+str(error)[:400],'time':time.time()}
        if manager is not None and code!='update_in_progress' and args.action not in ('model-reboot','install-springbok','storage-plan','storage-grow'):
            if args.action=='shutdown':
                manager.durable(ROOT/'mobile-shutdown.json',{**record,'boot_id':manager.boot_id()})
            else:manager.durable(ROOT/'mobile-setup-error.json',record)
        print(json.dumps(record,ensure_ascii=False),flush=True)
        raise SystemExit(1)


if __name__=='__main__':
    # Fixed module execution gives plan() its signed package imports.
    main()
