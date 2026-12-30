import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from openpilot.cereal import car, log
from openpilot.common.runtime_diagnostics import RuntimeDiagnostics
from openpilot.selfdrive.carrot.radar import effective_radar_track_mode
from openpilot.selfdrive.carrot.radar_motion.timing import front_radar_distance_delay_s
from openpilot.selfdrive.controls.lib.longitudinal_fast_radar import RadarStateOverride
from openpilot.selfdrive.controls.lib.longitudinal_stopping_lead import StoppingLeadFilter


class EndOfInputs(Exception):
  pass


def planner_namespace(**namespace):
  # Exercise the production event loop without importing hardware or the native MPC solver.
  path = Path(__file__).parents[1] / 'plannerd.py'
  tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
  tree.body = [node for node in tree.body if isinstance(node, (ast.Assign, ast.FunctionDef))]
  exec(compile(tree, str(path), 'exec'), namespace)
  return namespace


def run_planner_events(mocker, brand, configured_mode, radar_period_ms, *, stopping=False, gas_pressed=False):
  model_times = list(range(0, 1000, 50))
  radar_times = list(range(20, 1000, radar_period_ms))
  events = iter(sorted(set(model_times + radar_times)))
  services = ('modelV2', 'radarState', 'liveTracks', 'carState')
  radar_state = log.RadarState.new_message()
  radar_state.leadOne.status = radar_state.leadOne.radar = True
  radar_state.leadOne.radarTrackId = 35
  radar_state.leadOne.dRel = 5.5
  radar_state.leadOne.vLead = radar_state.leadOne.vLeadK = 0.217
  radar_state.leadOne.vRel = 0.17

  class SubMaster:
    def __init__(self):
      self.now = 10.0
      self.seen = dict.fromkeys(services, False)
      self.updated = dict.fromkeys(services, False)
      self.valid = dict.fromkeys(services, True)
      self.alive = dict.fromkeys(services, True)
      self.recv_time = dict.fromkeys(services, 0.0)
      self.logMonoTime = dict.fromkeys(services, 0)

    def update(self):
      try:
        offset_ms = next(events)
      except StopIteration:
        raise EndOfInputs from None
      self.now = 10.0 + offset_ms / 1000.0
      for service in services:
        updated = offset_ms in (radar_times if service == 'liveTracks' else model_times)
        self.updated[service] = updated
        if updated:
          self.seen[service] = True
          self.recv_time[service] = self.now
          self.logMonoTime[service] = 10_000_000_000 + offset_ms * 1_000_000

    def __getitem__(self, service):
      return {
        'selfdriveState': SimpleNamespace(experimentalMode=False),
        'carState': SimpleNamespace(vEgo=0.05 if stopping else 10.0, gasPressed=gas_pressed),
        'controlsState': SimpleNamespace(longControlState=(
          car.CarControl.Actuators.LongControlState.stopping if stopping else car.CarControl.Actuators.LongControlState.pid)),
        'radarState': radar_state,
        'modelV2': SimpleNamespace(frameId=round((self.now - 10.0) * 20)),
      }.get(service, SimpleNamespace())

    def all_checks(self, _services):
      return True

  sm = SubMaster()
  sub_master_factory = mocker.Mock(return_value=sm)
  cp = SimpleNamespace(brand=brand, flags=0, radarUnavailable=False, radarDelay=0.8, openpilotLongitudinalControl=True)
  params = mocker.Mock()
  params.get_int.return_value = configured_mode
  fast_radar = mocker.Mock()
  fast_radar.lead_one_ready.return_value = True
  fast_radar.build.return_value = SimpleNamespace(
    radar_state=radar_state, lead_mask=1, lead_one_track_id=35, lead_one_reason='active',
  )
  # main() owns the tuning reader and writer. Exercise the event loop without
  # starting a background parameter thread or reading real vehicle settings.
  mocker.patch('openpilot.common.control_io.ControlIO')
  mocker.patch('openpilot.common.control_io.Tuning')
  planner = mocker.Mock(tesla_dash=None)
  lateral = mocker.Mock()
  lateral.turnlab.cfg = None
  lateral.turnlab.frame = None
  calls = []
  planner.publish.side_effect = lambda *args, **kwargs: calls.append((sm.now, kwargs))
  namespace = {
    'time': SimpleNamespace(monotonic=lambda: sm.now, thread_time=lambda: sm.now),
    'car': car,
    'Params': lambda: params,
    'Priority': SimpleNamespace(CTRL_LOW=0),
    'config_realtime_process': mocker.Mock(),
    'cloudlog': mocker.Mock(),
    'RuntimeDiagnostics': RuntimeDiagnostics,
    'LongitudinalPlanner': mocker.Mock(return_value=planner),
    'LateralPlanner': mocker.Mock(return_value=lateral),
    'SignalModelShadow': mocker.Mock(),
    'FastRadarOverlay': mocker.Mock(return_value=fast_radar),
    'RadarStateOverride': RadarStateOverride,
    'StoppingLeadFilter': StoppingLeadFilter,
    'LaneDepartureWarning': mocker.Mock(),
    'CarrotPlanner': lambda: SimpleNamespace(mode='acc', params=params, _start_runtime=None,
                                            _signal_runtime=None, _prepare_runtime=None),
    'effective_radar_track_mode': effective_radar_track_mode,
    'front_radar_distance_delay_s': front_radar_distance_delay_s,
    'messaging': SimpleNamespace(
      log_from_bytes=lambda value, schema: cp,
      PubMaster=mocker.Mock(),
      SubMaster=sub_master_factory,
      new_message=lambda service: SimpleNamespace(driverAssistance=SimpleNamespace()),
    ),
  }
  with pytest.raises(EndOfInputs):
    planner_namespace(**namespace)['main']()
  sub_master_factory.assert_called_once()
  assert planner.update.call_count == len(calls)
  return calls, sub_master_factory.call_args.kwargs['poll'], fast_radar, planner


@pytest.mark.parametrize('brand', ('volkswagen', 'toyota', 'honda', 'ford', 'subaru'))
@pytest.mark.parametrize('radar_period_ms', (20, 40, 50))
@pytest.mark.parametrize('configured_mode', (0, 1, 3))
def test_other_brands_plan_at_model_cadence_with_a_stable_radar_lead(mocker, brand, radar_period_ms, configured_mode):
  calls, poll, fast_radar, _ = run_planner_events(mocker, brand, configured_mode, radar_period_ms)

  assert [timestamp for timestamp, _ in calls] == pytest.approx([10.0 + n * 0.05 for n in range(20)])
  assert poll == 'modelV2'
  assert all(values['planning_trigger'] == 'modelV2' for _, values in calls)
  assert all(values['fast_lead_mask'] == 0 for _, values in calls)
  fast_radar.build.assert_not_called()


@pytest.mark.parametrize('configured_mode', (1, 2, 3))
def test_hyundai_keeps_current_radar_cadence_and_overlay(mocker, configured_mode):
  calls, poll, fast_radar, _ = run_planner_events(mocker, 'hyundai', configured_mode, 50)

  # The first model arrives before radar; subsequent plans use the radar clock.
  expected = [10.0, *(10.0 + ms / 1000.0 for ms in range(70, 1000, 50))]
  assert [timestamp for timestamp, _ in calls] == pytest.approx(expected)
  assert poll == ['modelV2', 'liveTracks']
  assert calls[0][1]['planning_trigger'] == 'modelV2'
  assert all(values['planning_trigger'] == 'liveTracks' for _, values in calls[1:])
  assert fast_radar.build.call_count == len(calls) - 1


@pytest.mark.parametrize('configured_mode', (-2, -1, 0))
def test_hyundai_without_radar_tracks_keeps_model_cadence(mocker, configured_mode):
  calls, poll, fast_radar, _ = run_planner_events(mocker, 'hyundai', configured_mode, 50)

  assert [timestamp for timestamp, _ in calls] == pytest.approx([10.0 + n * 0.05 for n in range(20)])
  assert poll == 'modelV2'
  fast_radar.build.assert_not_called()


@pytest.mark.parametrize('configured_mode', (0, 1))
def test_stopping_conditions_final_planner_input_on_model_and_fast_radar_clocks(mocker, configured_mode):
  _, _, fast_radar, planner = run_planner_events(mocker, 'hyundai', configured_mode, 50, stopping=True)
  inputs = [call.args[0]['radarState'].leadOne.vLead for call in planner.update.call_args_list]
  assert inputs[0] == pytest.approx(0.217)
  assert inputs[-5:] == [0.0] * 5
  # The fast source is still noisy: conditioning happened after that refresh.
  assert fast_radar.build.return_value.radar_state.leadOne.vLead == pytest.approx(0.217)


def test_driver_gas_override_bypasses_stopping_input_filter(mocker):
  _, _, _, planner = run_planner_events(mocker, 'hyundai', 1, 50, stopping=True, gas_pressed=True)
  assert all(call.args[0]['radarState'].leadOne.vLead == pytest.approx(0.217) for call in planner.update.call_args_list)


@pytest.mark.parametrize('tracks', [False, True])
def test_turnlab_wakes_preserve_planner_health_and_live_overrides(monkeypatch, tracks):
  # Run the real SubMaster (including conflation on timeouts and frequency bounds).
  # Only the socket transport and monotonic clock are simulated.
  from openpilot.cereal import messaging

  clock = SimpleNamespace(ms=0)
  clock.monotonic = lambda: 10. + clock.ms / 1000.
  monkeypatch.setattr(messaging, 'time', clock)
  monkeypatch.delenv('SIMULATION', raising=False)
  namespace = planner_namespace(time=clock)
  services = list(namespace['TURNLAB_INPUTS'])
  poll = ['modelV2', 'liveTracks'] if tracks else 'modelV2'
  control = ['carState', 'controlsState', 'selfdriveState']
  assistance = ['carState', 'carControl', 'modelV2', 'liveParameters']

  class Socket:
    def __init__(self, name, poller, **kwargs):
      self.name = name
      self.period = 10 if name in control + ['carControl'] else 50
      self.phase = 20 if name == 'liveTracks' else 0
      self.last = -1
      if poller is not None:
        poller.sockets.append(self)

    def ready(self):
      return (clock.ms - self.phase) // self.period > self.last and not (self.name == 'carState' and clock.ms >= 2100)

    def receive(self, non_blocking):
      if not self.ready():
        return None
      self.last = (clock.ms - self.phase) // self.period
      msg = messaging.new_message(self.name, valid=not (self.name == 'carState' and clock.ms == 2000))
      if self.name == 'carState':
        msg.carState.brakePressed = 1010 <= clock.ms < 1020
      return msg.to_bytes()

  class Poller:
    def __init__(self):
      self.sockets = []

    def poll(self, timeout):
      end = clock.ms + timeout
      while not any(s.ready() for s in self.sockets) and clock.ms < end:
        clock.ms += 1
      return [s for s in self.sockets if s.ready()]

  monkeypatch.setattr(messaging, 'Poller', Poller)
  monkeypatch.setattr(messaging, 'sub_sock', Socket)
  sm = messaging.SubMaster(services + ['liveTracks'], poll=poll)
  private = messaging.SubMaster(services)
  checks = []

  def check_candidate(planner, current, pm, carrot):
    assert current is private
    checks.append((clock.ms, current['carState'].brakePressed))
    if current['carState'].brakePressed or clock.ms % 50 >= 35:
      planner.turnlab.frame = None

  assist = SimpleNamespace(frame=None, publish_if_ready=check_candidate, may_have_request=lambda: True)
  lateral = SimpleNamespace(turnlab=assist)
  observed = []
  while clock.ms < 2250:
    namespace['update_planner_inputs'](sm, private, lateral, None, None)
    observed.append(clock.ms)
    if sm.updated['modelV2']:
      assist.frame = clock.ms
    if 200 <= clock.ms < 2000 or clock.ms == 2050:
      assert sm.all_checks(control) and sm.all_checks(assistance)
    if clock.ms == 2000 or clock.ms >= 2200:
      assert not sm.all_checks(control) and not sm.all_checks(assistance)
  assert observed == [t for t in range(2251) if t % 50 == 0 or (tracks and t % 50 == 20)]
  assert (1002, False) in checks and (1007, False) in checks
  assert (1005, False) in checks
  assert (1010, True) in checks  # driver intervention before the next radar or model
  assert (1035, False) not in checks
  assert (1085, False) in checks  # a later frame can still receive its result
  assert not sm.alive['carState']


def test_empty_auxiliary_mailbox_skips_only_extra_reads(mocker):
  clock = SimpleNamespace(ms=0)
  clock.monotonic = lambda: clock.ms / 1000.
  sm, private, assist = mocker.Mock(), mocker.Mock(), mocker.Mock()
  checks = []

  def poll(ms):
    clock.ms += ms
    return clock.ms >= 15

  sm.poller.poll.side_effect = poll
  assist.may_have_request.return_value = False
  private.update.side_effect = lambda _: checks.append(clock.ms)
  planner_namespace(time=clock)['update_planner_inputs'](sm, private, SimpleNamespace(turnlab=assist), None, None)
  assert checks == [5, 10]
  assert assist.may_have_request.call_count == 2
  sm.update.assert_called_once_with(0)


def test_failed_turnlab_read_drops_candidate_but_keeps_planner_poll(mocker):
  clock = SimpleNamespace(monotonic=lambda: 10.)
  sm, private, assist = mocker.Mock(), mocker.Mock(), mocker.Mock()
  sm.poller.poll.return_value = []
  private.update.side_effect = OSError('private reader unavailable')
  planner_namespace(time=clock)['update_planner_inputs'](sm, private, SimpleNamespace(turnlab=assist), None, None)
  assert assist.frame is None and assist.reason == 'input_error'
  assist.publish_if_ready.assert_not_called()
  sm.update.assert_called_once()
  assert 0 < sm.update.call_args.args[0] <= 100
