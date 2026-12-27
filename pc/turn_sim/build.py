"""Build in a clean directory with pinned, separate Carrot and MetaDrive checkouts."""
import argparse
import hashlib
from importlib.metadata import distribution
from pathlib import Path
import os
import shutil
import subprocess
import sys
import zipfile
from sim_models import ENGINE, CARROT, COMMA_SHA, ONNX


def require(path,digest):
    with path.open('rb') as fp:
        if hashlib.file_digest(fp,'sha256').hexdigest()!=digest:
            raise ValueError(f'Unexpected input SHA-256 for {path.name}')


def build(root, engine, carrot, archive):
    for path,rev in [(engine,ENGINE),(carrot,CARROT)]:
        if subprocess.check_output(['git','rev-parse','HEAD'],cwd=path,text=True).strip()!=rev:
            raise ValueError(f'Expected {rev} at {path}')
    model = carrot/'openpilot/selfdrive/modeld/models'/ONNX
    require(model,COMMA_SHA)
    require(archive,'3d944ccff1c57085723b7a221a2f0c73d5401a63859cebd76cb1e42504970590')
    folder = root/'dist/K5MetaDrive'
    if folder.exists():
        raise FileExistsError('빈 빌드 폴더에서 실행하세요.')
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not name.startswith('assets/') or '..' in name or chr(92) in name:
                raise ValueError(name)
        z.extractall(root/'build/resources')
    rt = Path(sys.executable).parent
    panda = Path(distribution('panda3d').locate_file('panda3d'))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(engine),str(root.parent/'turn_trainer')]))
    cmd = [sys.executable,'-B','-m','PyInstaller','--noupx','--onedir','--windowed',
           '--name','K5MetaDrive','--paths',str(engine),'--paths',str(root.parent/'turn_trainer'),
           '--add-data','replay.html;.', '--add-data','build/resources/assets;metadrive/assets',
           '--add-data',str(engine/'metadrive/shaders')+';metadrive/shaders',
           '--add-data',str(engine/'metadrive/third_party/simplepbr/shaders')+';metadrive/third_party/simplepbr/shaders',
           '--collect-data','panda3d','--add-binary',str(panda/'libpandagl.dll')+';panda3d',
           '--add-binary',str(panda/'libp3ptloader.dll')+';panda3d',
           '--collect-all','gltf','--collect-all','simplepbr','--hidden-import','direct.showbase.ShowBase',
           '--hidden-import','panda3d.bullet','--hidden-import','panda3d.direct',
           '--exclude-module','onnx','--exclude-module','cv2','--exclude-module','pyopencl']
    for name in ('msvcp140','msvcp140_1','msvcp140_2','vcruntime140_1','msvcp140_atomic_wait'):
        cmd.extend(['--add-binary',str(rt/(name+'.dll'))+';.'])
    subprocess.run([*cmd,'turn_sim.py'],cwd=root,check=True,env=env)
    (folder/'models').mkdir()
    shutil.copyfile(model,folder/'models'/ONNX)
    license_dir = folder/'licenses'
    license_dir.mkdir()
    shutil.copyfile(engine/'LICENSE.txt',license_dir/'MetaDrive.txt')
    shutil.copyfile(carrot/'LICENSE',license_dir/'openpilot.txt')
    for notice in (engine/'metadrive/third_party').glob('*/[Ll][Ii][Cc][Ee][Nn][Ss][Ee].txt'):
        shutil.copyfile(notice,license_dir/('MetaDrive-'+notice.parent.name+'.txt'))
    for name in ('panda3d','panda3d-gltf','panda3d-simplepbr','numpy','pillow','onnxruntime',
                 'pyinstaller','msvc-runtime','flatbuffers','packaging','typing_extensions'):
        dist = distribution(name)
        for f in dist.files:
            if any(key in f.name.lower() for key in ('license','thirdpartynotices','copying','copyright')):
                dest = license_dir/name/f
                if '..' not in f.parts:
                    dest.parent.mkdir(exist_ok=True,parents=True)
                    shutil.copyfile(dist.locate_file(f),dest)
    for f in (Path(sys.base_prefix)/'LICENSE.txt',Path(sys.base_prefix)/'tcl/tk8.6/license.terms'):
        if f.is_file():
            shutil.copyfile(f,license_dir/f.name)
    print(folder)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    for key in ('engine','carrot','archive'):
        parser.add_argument('--'+key,required=True,type=Path)
    args = parser.parse_args()
    build(Path(__file__).resolve().parent,args.engine.resolve(),args.carrot.resolve(),args.archive.resolve())
