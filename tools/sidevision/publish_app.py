"""Build a signed application release from an explicitly reviewed source snapshot."""
import argparse
import ast
import base64
import gzip
import json
from pathlib import Path
import re
from cryptography.hazmat.primitives import serialization
from . import app_updater as app


def compatibility(files, validation):
    """Derive the deployed model, track and update contracts from the reviewed source."""
    contracts = {
        'resident_protocol': ('resident_inference.py','PROTOCOL','sidevision-resident-v1'),
        'track_session_protocol': ('track_bridge.py','PROTOCOL','sidevision-track-session-v2'),
        'driving_model_protocol': ('model_switch.py','PROTOCOL','sidevision-driving-model-v1'),
        'completion_policy': ('mobile_manager.py','COMPLETION_POLICY','comma-pull-request-jetson-reboot-v1'),
    }
    if not any('tools/sidevision/'+name in files for name,_,_ in contracts.values()):
        return {}  # Legacy standalone observer.
    result = {}
    for field,(name,symbol,expected) in contracts.items():
        source = files.get('tools/sidevision/'+name, b'')
        values = [ast.literal_eval(n.value) for n in ast.parse(source).body if isinstance(n,ast.Assign)
                  and any(isinstance(t,ast.Name) and t.id==symbol for t in n.targets)]
        if values != [expected]:
            raise ValueError('Missing or unsupported application contract: '+field)
        result[field] = expected
    commit = validation.get('native_commit')
    if not isinstance(commit,str) or not re.fullmatch('[a-f0-9]{40}',commit):
        raise ValueError('Reviewed native commit required for paired release')
    result.update(mobile_setup_schema=1,automatic_model_switch=False,automatic_track_arm=True,
                  automatic_track_arm_policy='explicit-device-opt-in-native-stationary-disengaged',
                  required_comma_commit='61f8a0878b8b7bf52f1a881221f287179d0fb27d',
                  related_native_update=dict(repository='go1sk1/carrot-wip-yolo26s',branch='cd210-native-research',
                    commit=commit,requires_comma_restart=True,required_for_camera_fix=True,required_for_dedicated_usb_input=True,
                    required_for_idle_observation_stream=True,required_for_input_timings=True,required_for_model_save_fix=True,
                    required_for_model_update_diagnostics=True,required_for_source_history_fix=True,required_for_source_path_fix=True,
                    required_for_target_notices=True,required_for_usb_camera_recovery=True,required_for_strength_settings=True))
    return result


def build(source, version, sequence, notes, validation, key_path, output):
    source, output = Path(source), Path(output)
    files = {}
    for path in source.rglob('*'):
        if path.is_symlink(): raise ValueError('Linked publication source')
        if path.is_file():
            name=path.relative_to(source).as_posix();app.code_path(name);files[name]=path.read_bytes()
    hashes={n:app.digest(data) for n,data in files.items()}
    if validation.get('tests_passed') is not True or validation.get('files') != hashes:
        raise ValueError('Validation must refer to these exact source files')
    key=serialization.load_pem_private_key(Path(key_path).read_bytes(),password=None)
    if key.public_key().public_bytes(serialization.Encoding.Raw,serialization.PublicFormat.Raw).hex()!=app.PUBLIC_KEY:
        raise ValueError('Signing key does not match installed updater')
    def sign(body):return {'body':body,'signature':base64.b64encode(key.sign(app.canonical(body))).decode()}
    release=sign({**compatibility(files, validation),'schema':'sidevision-app-release-v1','version':version,'sequence':sequence,'platform':app.PLATFORM,
        'vehicle_control_enabled':False,'changes_models':False,'notes':notes,'validation':validation,
        'files':{n:{'data':base64.b64encode(data).decode(),'bytes':len(data),'sha256':hashes[n]} for n,data in files.items()}})
    app.validate_release(release, key=app.PUBLIC_KEY)
    packed=gzip.compress(app.canonical(release),mtime=0)
    output.mkdir(parents=True,exist_ok=True);releases=output/'updates/releases';releases.mkdir(parents=True,exist_ok=True)
    name=version+'.json.gz'
    with (releases/name).open('xb') as f:f.write(packed)
    channel=sign({'schema':'sidevision-app-channel-v1','notes':notes[:1000],
        'release':{'version':version,'sequence':sequence,'url':app.BASE_URL+'updates/releases/'+name,
                   'bytes':len(packed),'sha256':app.digest(packed)}})
    (output/'updates/channel.json').write_bytes(app.canonical(channel))
    return {'version':version,'bytes':len(packed),'sha256':app.digest(packed),'published':False}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['source','validation','key','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--version',required=True);p.add_argument('--sequence',type=int,required=True);p.add_argument('--notes',required=True)
    a=p.parse_args();print(json.dumps(build(a.source,a.version,a.sequence,a.notes,json.loads(a.validation.read_text()),a.key,a.output)))
