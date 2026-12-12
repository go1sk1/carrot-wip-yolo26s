"""Versioned inference policy and validated model selection shared by PC/Jetson."""
import copy
import json
import math
import os
import time
import uuid
import zipfile
from pathlib import Path

from .core import iou, sha256


def default_path():
    return Path(__file__).resolve().parents[2]/'sidevision-data/config/recognition-profile.json'


def defaults():
    return {'schema': 'sidevision-profile-v1', 'revision': 1, 'active_model': None,
            'rules': {'vehicle_duplicate_filter': True, 'vehicle_duplicate_iou': .8},
            'history': []}


def load_profile(path=None):
    path = Path(path or default_path())
    data = json.loads(path.read_text(encoding='utf-8')) if path.exists() else defaults()
    if data.get('schema') != 'sidevision-profile-v1':
        raise ValueError('지원하지 않는 인식 규칙 파일입니다.')
    rules = data.get('rules', {})
    required = {'vehicle_duplicate_filter', 'vehicle_duplicate_iou'}
    if set(rules) not in (required, required | {'car_truck_tie'}):
        raise ValueError('인식 규칙 구성이 다릅니다. 같은 버전의 적용 코드를 사용하세요.')
    if type(rules['vehicle_duplicate_filter']) is not bool or not isinstance(rules['vehicle_duplicate_iou'], (int, float)) or not .5 <= rules['vehicle_duplicate_iou'] <= 1:
        raise ValueError('중복 검출 규칙 설정이 잘못되었습니다.')
    if 'car_truck_tie' in rules:
        validate_car_truck_tie(rules['car_truck_tie'])
    return data


def validate_car_truck_tie(policy):
    limits = {'min_width': (64, 256), 'min_aspect': (1.1, 1.4),
              'max_aspect': (1.25, 1.6), 'min_car_score': (.35, .55), 'max_gap': (.01, .10)}
    if (not isinstance(policy, dict) or set(policy) != set(limits)
            or any(type(policy[k]) not in (int, float) or not lo <= policy[k] <= hi
                   for k, (lo, hi) in limits.items())
            or policy['min_aspect'] >= policy['max_aspect']):
        raise ValueError('Invalid car/truck tie profile')


def write_profile(data, path=None):
    path = Path(path or default_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.pending')
    try:
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def resolve_model(requested='auto', profile_path=None):
    path = Path(profile_path or default_path())
    profile = load_profile(path)
    if requested != 'auto':
        return str(requested), profile
    active = profile['active_model']
    if not active:
        return str(Path(__file__).resolve().parents[2]/'yolo26s.pt'), profile
    model = Path(active['path'])
    if not model.is_absolute():
        model = path.parent/model
    if not model.is_file() or sha256(model) != active['sha256']:
        raise ValueError('자동 적용 모델이 없거나 변경되었습니다. 이전 묶음을 복원하세요.')
    return str(model.resolve()), profile


def set_duplicate_filter(enabled, path=None):
    from .corpus import TrainingLease
    path = Path(path or default_path())
    lease = TrainingLease(path.parent/'profile-lock')
    try:
        data = load_profile(path)
        data['rules']['vehicle_duplicate_filter'] = bool(enabled)
        data['revision'] += 1
        data['history'].append({'event':'rules_update', 'time':time.time(), 'rules':copy.deepcopy(data['rules'])})
        write_profile(data, path)
    finally:
        lease.close()


def filter_detections(detections, rules):
    """Conservative cross-class vehicle NMS; never globally relabel trucks as cars."""
    if not rules['vehicle_duplicate_filter']:
        return list(detections)
    kept, rejected = [], set()
    vehicles = {2, 5, 7}
    for index in sorted(range(len(detections)), key=lambda i: (-detections[i]['confidence'], i)):
        candidate = detections[index]
        duplicate = any(candidate['class_id'] in vehicles and other['class_id'] in vehicles
                        and candidate['class_id'] != other['class_id']
                        and iou(candidate['box'], other['box']) >= rules['vehicle_duplicate_iou']
                        for other in kept)
        if duplicate:
            rejected.add(index)
        else:
            kept.append(candidate)
    result = [d for i, d in enumerate(detections) if i not in rejected]
    if rejected and rules.get('car_truck_tie'):
        return resolve_vehicle_ties(result, [detections[i] for i in rejected], rules['car_truck_tie'])
    return result


def resolve_vehicle_ties(kept, suppressed, policy):
    """Select the original car hypothesis only for an isolated dual-label box."""
    result = list(kept)
    for index, truck in enumerate(kept):
        if truck['class_id'] != 7 or truck['confidence'] > .60:
            continue
        box = truck['box']
        width, height = box[2] - box[0], box[3] - box[1]
        if (width < policy['min_width'] or height <= 0 or min(box[:2]) <= 0
                or not policy['min_aspect'] <= width/height <= policy['max_aspect']):
            continue
        # Same decoder coordinates, never a different vehicle behind or beside it.
        if any(i != index and item['class_id'] in (2, 5, 7) and iou(box, item['box']) > .25
               for i, item in enumerate(kept)):
            continue
        competing = [item for item in suppressed if item['class_id'] in (2, 5, 7)
                     and iou(box, item['box']) > .25]
        if len(competing) != 1 or competing[0]['class_id'] != 2 or competing[0]['box'] != box:
            continue
        car = competing[0]
        if (car['confidence'] >= policy['min_car_score']
                and 0 < truck['confidence'] - car['confidence'] <= policy['max_gap']):
            result[index] = car
    return result


def adoption_decision(result):
    metrics = result.get('metrics', {})
    score = metrics.get('metrics/mAP50-95(B)')
    if not isinstance(score, (int, float)) or not math.isfinite(score) or score <= 0:
        return False, '유효한 검증 mAP가 없어 기존 모델을 유지합니다.'
    previous = result.get('previous_metrics')
    if previous is not None:
        old = previous.get('metrics/mAP50-95(B)')
        if not isinstance(old, (int, float)) or not math.isfinite(old):
            return False, '이전 모델과 검증 비교를 완료하지 못했습니다.'
        if score < old:
            return False, '검증 mAP가 하락하여 기존 적용 모델을 유지합니다.'
    return True, '다음 분석부터 새 모델과 공통 규칙을 자동 사용합니다.'


def activate(result, path=None, expected_active_sha=None):
    from .corpus import TrainingLease
    path = Path(path or default_path())
    lease = TrainingLease(path.parent/'profile-lock')
    try:
        data = load_profile(path)
        current = (data['active_model'] or {}).get('sha256')
        if current != expected_active_sha:
            return {'applied': False, 'note': '검증 중 적용 모델이 변경되어 자동 교체를 보류했습니다.'}
        accepted, note = adoption_decision(result)
        if not accepted:
            return {'applied': False, 'note': note}
        model = Path(result['model']).resolve(strict=True)
        if sha256(model) != result['sha256']:
            raise ValueError('학습 모델 해시가 다릅니다.')
        data['history'].append({'event': 'model_activation', 'time': time.time(),
                                'previous': data['active_model'], 'metrics': result['metrics'],
                                'model_sha256': result['sha256']})
        data['active_model'] = {'path': str(model), 'sha256': result['sha256'], 'metrics': result['metrics']}
        data['revision'] += 1
        write_profile(data, path)
        return {'applied': True, 'note': note, 'revision': data['revision']}
    finally:
        lease.close()


def export_bundle(destination, profile_path=None):
    """Portable inference snapshot, not a training corpus or TensorRT engine."""
    model, profile = resolve_model('auto', profile_path)
    model = Path(model).resolve(strict=True)
    if model.suffix != '.pt':
        raise ValueError('이전 묶음에는 대상 기기에서 변환 가능한 .pt 모델이 필요합니다.')
    portable = copy.deepcopy(profile)
    portable['active_model'] = {'path': 'model.pt', 'sha256': sha256(model),
                                'metrics': (profile['active_model'] or {}).get('metrics')}
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive mode: a previous exported snapshot is never overwritten.
    with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(model, 'model.pt')
        archive.writestr('profile.json', json.dumps(portable, ensure_ascii=False, indent=2))
        files = {}
        for name in ('__init__.py', '__main__.py', 'runner.py', 'core.py', 'runtime.py',
                     'profile.py', 'corpus.py', 'dataset.py', 'preview.py', 'folders.py', 'viewer.html'):
            source = Path(__file__).with_name(name)
            archive.write(source, 'tools/sidevision/'+name)
            files['tools/sidevision/'+name] = sha256(source)
        archive.writestr('manifest.json', json.dumps({'schema':'sidevision-bundle-v1',
            'model_sha256':portable['active_model']['sha256'], 'profile':portable,
            'code_sha256':files, 'contains_training_corpus':False}, ensure_ascii=False, indent=2))
        archive.writestr('README-KO.txt',
            '이 묶음은 누적 학습된 현재 적용 모델 + 모든 공통 규칙 + 추론 코드입니다.\n'
            'PC 원본 학습자료와 학습 이력 DB는 PC에 보존됩니다. 이 ZIP은 추론 이전용입니다.\n'
            'Jetson의 기존 PyTorch/JetPack 환경에서 ultralytics, opencv, numpy, imageio-ffmpeg가 필요합니다.\n'
            '기존 Jetson PyTorch를 PC용 패키지로 덮어쓰지 마세요.\n'
            '압축을 푼 폴더에서 실행: python -m tools.sidevision analyze VIDEO --output NEW_RUN --profile profile.json --device 0\n'
            'FP16 엔진 생성(실제 Jetson): python -m tools.sidevision export --model model.pt\n'
            '엔진 + 같은 규칙으로 분석: python -m tools.sidevision analyze VIDEO --output NEW_RUN --model model.engine --profile profile.json --device 0\n'
            '모델만 직접 YOLO에 넣으면 공통 후처리 규칙은 적용되지 않습니다. 위 분석 코드 또는 profile.filter_detections를 함께 사용하세요.\n'
            '이 묶음은 녹화 영상 추론용입니다. 실시간 카메라/차량 제어 연결과 실기 성능 검증은 별도입니다.\n')
    return destination
