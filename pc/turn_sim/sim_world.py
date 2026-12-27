"""MetaDrive-minimal X intersection. No USB, network, CAN, or openpilot services."""
from __future__ import annotations

import math
from types import ModuleType
import sys

import numpy as np
from sim_models import FPS

SIZE = (640,400)
BASE = 2.85
REAR = 1.71
RATIO = 14.0
WIDTH = 3.5
ENTRY_X = 54.
APPROACH = 5.5
SPEEDS = (12,15,18,20,24,30,40,50,60)
MAX_KPH = {1:60,-1:40}
RADII = {'standard':{1:17.,-1:10.},'medium':{1:32.,-1:24.},'wide':{1:72.,-1:40.}}


def corner_for(sign, kph, layout):
    if (sign not in MAX_KPH or kph not in SPEEDS or kph>MAX_KPH[sign]
            or layout not in (*RADII,'auto')):
        raise ValueError('좌회전은 최대 60 km/h, 우회전은 최대 40 km/h입니다. 방향과 도로를 확인하세요.')
    if layout=='auto':
        layout = 'standard' if kph<=24 else 'medium' if kph<=30 or (kph==40 and sign==1) else 'wide'
    return RADII[layout][sign]-(2*WIDTH if sign==1 else 0.)


def _missing(*a,**kw):
    raise RuntimeError('MetaDrive assets 폴더와 버전을 확인하세요. 배포 ZIP을 전부 풀어 주세요.')


def environment(sign, speed, corner=10.):
    # The upstream asset downloader imports Unix fcntl. Use only preverified bundled assets.
    offline = ModuleType('metadrive.pull_asset')
    offline.pull_asset = _missing
    sys.modules['metadrive.pull_asset'] = offline
    from panda3d.core import loadPrcFileData, Texture, GraphicsOutput
    loadPrcFileData('', 'model-cache-dir\nsync-video false\nnotify-level warning\n')
    from metadrive.envs.metadrive_env import MetaDriveEnv
    from metadrive.component.map.pg_map import MapGenerateMethod
    from metadrive.component.algorithm.blocks_prob_dist import PGBlockDistConfig
    from metadrive.component.pgblock.intersection import InterSection
    from metadrive.component.sensors.rgb_camera import RGBCamera
    from metadrive.component.vehicle.vehicle_type import DefaultVehicle
    from metadrive.obs.image_obs import ImageObservation

    # Adapted from Carrot openpilot/tools/sim/bridge/metadrive/metadrive_common.py (MIT).
    class Road(RGBCamera):
        degrees = 40

        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.texture = Texture()
            self.buffer.addRenderTexture(self.texture, GraphicsOutput.RTMCopyRam)
            self.get_lens().setFov(self.degrees)
            self.get_lens().setNear(.1)

        def get_rgb_array_cpu(self):
            return np.frombuffer(self.texture.getRamImageAs('RGB').getData(),np.uint8).reshape(
                self.texture.getYSize(),self.texture.getXSize(),3)[::-1]

    class Wide(Road):
        degrees = 120

    # The pinned engine reads its radius during construction, before map_config.
    long_road = speed>28/3.6 or corner>14.5
    entry = 114 if long_road else int(ENTRY_X)

    class Junction(InterSection):
        EXIT_PART_LENGTH = 75 if long_road else InterSection.EXIT_PART_LENGTH

        def __init__(self,*args,**kw):
            super().__init__(*args,radius=corner,**kw)

    class Blocks(PGBlockDistConfig):
        @classmethod
        def get_block(cls, block_id, version='v2'):
            return Junction if block_id=='X' else super().get_block(block_id,version)

    # One worker owns the complete engine lifetime. Snapshot the two sensors after each step.
    ImageObservation.observe = lambda self,*a,**kw: self.state
    DefaultVehicle.FRONT_WHEELBASE,DefaultVehicle.REAR_WHEELBASE = BASE-REAR,REAR
    lane, exit_node = (0, '1X2_1_') if sign == 1 else (1, '1X0_1_')
    seed = dict(spawn_lane_index=('>>','>>>',lane), spawn_longitude=entry-10-speed*APPROACH,
                destination=exit_node, spawn_velocity=[speed,0.])
    block = dict(id='X', pre_block_socket_index=0, radius=corner, change_lane_num=0, decrease_increase=0)
    return MetaDriveEnv(dict(
        block_dist_config=Blocks if corner!=10. or long_road else PGBlockDistConfig,
        map_config=dict(type=MapGenerateMethod.PG_MAP_FILE, lane_num=2,lane_width=WIDTH,
                        exit_length=entry,config=[None,block]),
        agent_configs=dict(default_agent=seed), random_spawn_lane_index=False,
        use_render=False,image_observation=True,image_on_cuda=False,interface_panel=[],
        show_logo=False,anisotropic_filtering=False,preload_models=False,traffic_density=0.,
        vehicle_config=dict(enable_reverse=False,render_vehicle=False,image_source='rgb_road'),
        sensors=dict(rgb_road=(Road,*SIZE),rgb_wide=(Wide,*SIZE)),
        decision_repeat=2,physics_world_step_size=1./(2*FPS), on_continuous_line_done=False,
        out_of_route_done=False,crash_object_done=False, crash_vehicle_done=False,
    ))


def reset(env,sign):
    env.reset(seed=0)
    car = env.agent
    if abs(car.position[1] - (WIDTH if sign > 0 else 0.)) > .05:
        raise RuntimeError('회전 방향과 출발 차로가 다릅니다.')
    cameras = [env.engine.sensors[k] for k in ('rgb_road','rgb_wide')]
    for cam in cameras:
        cam.track(car.origin,(0,0,1.22),(0,0,0))
    env.engine.graphicsEngine.renderFrame()
    env.engine.graphicsEngine.renderFrame()
    return cameras


def world_xy(pos, angle, path):
    c,s = math.cos(angle),math.sin(angle)
    return pos + path @ np.array([[c,s],[s,-c]])


class Route:
    """Samples only the requested incoming lane, turn connector and exit lane."""
    def __init__(self,env,sign,corner=10.):
        lane, branch = (0,'1X2') if sign == 1 else (1,'1X0')
        mid = branch+'_0_'
        roads = [('>>','>>>'), ('>>>',mid), (mid,branch+'_1_')]
        lanes = [env.current_map.road_network.graph[a][b][lane] for a,b in roads]
        self.start = lanes[0].length
        self.end = self.start + lanes[1].length
        self.radius = lanes[1].length*2./math.pi
        self.sign = sign
        self.center = np.concatenate([np.asarray([line.position(d,0.) for d in np.linspace(
            0., line.length, 1+round(line.length*20))[:-1]]) for line in lanes])
        self.dist = np.r_[0.,np.linalg.norm(np.diff(self.center,axis=0),axis=1).cumsum()]
        if abs(self.radius - (corner+2*WIDTH if sign==1 else corner)) > .05:
            raise RuntimeError('교차로 연결 차선이 다릅니다.')

    def nearest(self,xy):
        delta = self.center - xy
        sq = (delta*delta).sum(1)
        i = sq.argmin()
        return self.dist[i], math.sqrt(sq[i])

    def guide(self,pos,angle,speed):
        # Scripted shared-input pass only. The closed-loop controller cannot access the map.
        direction = np.array([math.cos(angle),math.sin(angle)])
        axle = pos - REAR*direction
        progress,_ = self.nearest(axle)
        i = min(len(self.center)-1,self.dist.searchsorted(progress + max(3.2,.8*speed)))
        dx,dy = self.center[i] - axle
        lateral = dy*direction[0] - dx*direction[1]
        return math.degrees(math.atan2(2*BASE*lateral, dx*dx+dy*dy))


def follow(path):
    """Same pure-pursuit approximation for both models, taking only their one-second point."""
    x,y = path[1]
    if not np.isfinite(path).all() or x < .4:
        return None
    return math.degrees(math.atan2(-2*BASE*y,x*x+y*y+2*REAR*x))


def actuator(target, current):
    return float(np.clip(current+np.clip(target-current,-28./FPS,28./FPS),-32.,32.))
