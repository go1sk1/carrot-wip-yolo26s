"""Offline enrollment, authorization and reboot tests. Does not join a tailnet."""
import asyncio
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, patch

from aiohttp import web

from . import tailscale_viewer as vpn


PAIR = ('192.168.12.20', '192.168.12.1')


def request(body, peer=PAIR[1], local=PAIR[0]):
  return NS(transport=NS(get_extra_info=lambda _: (local, 8787)), remote=peer, host=local + ':8787',
            headers={'Origin': f'http://{local}:8787'}, content_type='application/json', content_length=96,
            query_string='', json=AsyncMock(return_value=body))


class TestSecurity(unittest.TestCase):
  def test_direct_wifi_only(self):
    req = request({})
    self.assertEqual(vpn.local_request(req, [PAIR[0]]), PAIR)
    for changes in [{'remote': '100.80.1.3'}, {'remote': '127.0.0.1'}, {'remote': '1.2.3.4'}, {'remote': PAIR[0]},
                    {'host': 'example.test:8787'}, {'content_type': 'text/plain'}, {'content_length': 1024},
                    {'query_string': 'test'}, {'headers': {'Origin': 'http://other'}},
                    {'headers': dict(req.headers, **{'Sec-Fetch-Site':'cross-site'})}]:
      with self.subTest(changes=changes), self.assertRaises(web.HTTPForbidden):
        vpn.local_request(NS(**{**vars(req), **changes}), [PAIR[0]])
    with self.assertRaises(web.HTTPForbidden):
      vpn.local_request(req, [])

  def test_gateway_on_same_interface_only(self):
    def route(device, peer):
      return json.dumps([{'dev': device, 'gateway': peer}])
    for dev, peer, expected in [('wlan0', PAIR[1], True), ('eth0', PAIR[1], False), ('wlan0', '192.168.12.22', False)]:
      with patch.object(vpn.subprocess, 'check_output', side_effect=['[{"dev":"wlan0"}]', route(dev,peer)]):
        self.assertEqual(vpn.internet_gateway(*PAIR), expected)
    with patch.object(vpn.subprocess, 'check_output', return_value=route('wlan0',PAIR[1])), self.assertRaises(ValueError):
      vpn.internet_gateway(*PAIR)

  def test_one_use_bound_challenge(self):
    owner = vpn.Owner()
    with patch.object(vpn, 'internet_gateway', return_value=True):
      item = owner.issue(PAIR)
      self.assertFalse(item['serial'])
      payload = dict(nonce=item['nonce'], proof='')
      self.assertFalse(owner.verify((PAIR[0],'192.168.12.8'),payload))
      self.assertTrue(owner.verify(PAIR,payload))
      self.assertFalse(owner.verify(PAIR,payload))
      item = owner.issue(PAIR)
      with patch.object(vpn.time,'monotonic',return_value=time.monotonic()+130):
        self.assertFalse(owner.verify(PAIR,dict(nonce=item['nonce'],proof='')))

  def test_role_change_rechecked(self):
    owner = vpn.Owner()
    with patch.object(vpn, 'internet_gateway', side_effect=[True,False]):
      item = owner.issue(PAIR)
      self.assertFalse(owner.verify(PAIR,dict(nonce=item['nonce'],proof='')))

  def test_wifi_proof_and_rate_limit(self):
    owner = vpn.Owner()
    with patch.object(vpn, 'internet_gateway', return_value=False), patch.object(vpn,'serial',return_value='EXAMPLE123'), \
         patch.object(vpn.secrets,'token_hex',return_value='1'*48):
      item=owner.issue(PAIR)
      self.assertTrue(item['serial'])
      self.assertTrue(owner.verify(PAIR,dict(nonce=item['nonce'],proof='b3674f02a030f0e882c1e68326413a96d8a0d37d24a695f6af4bc3f62603841a')))
      for proof in ('','0'*64,'incorrect',False):
        item=owner.issue(PAIR)
        self.assertFalse(owner.verify(PAIR,dict(nonce=item['nonce'],proof=proof)))
      with self.assertRaises(web.HTTPTooManyRequests):
        owner.verify(PAIR,dict(nonce=owner.issue(PAIR)['nonce'],proof=''))

  def test_safe_login_url(self):
    self.assertTrue(vpn.LOGIN.fullmatch('https://login.tailscale.com/a/abcABC123'))
    for url in ['https://login.tailscale.com.other/a/abcABC123','http://login.tailscale.com/a/abcABC123',
                'https://user@login.tailscale.com/a/abcABC123','https://login.tailscale.com/a/abcABC123?x=value']:
      self.assertFalse(vpn.LOGIN.fullmatch(url))

  def test_bad_package_never_activated(self):
    with tempfile.TemporaryDirectory() as tmp:
      folder = Path(tmp)
      archive = folder/'bad.tgz'
      archive.write_bytes(b'bad')
      with self.assertRaises(ValueError):
        vpn.unpack(archive,folder/'bin')
      self.assertFalse((folder/'bin').exists())

  def test_backend_address_is_sanitized(self):
    info = {'BackendState':'Running','TailscaleIPs':['fd7a::1','192.168.0.2','100.90.4.1'],'AuthURL':'never-send'}
    self.assertEqual(vpn.public_status(info),('ready','100.90.4.1'))
    for phase,state in [('NeedsLogin','login'),('NeedsMachineAuth','approve'),('Starting','starting')]:
      self.assertEqual(vpn.public_status(dict(info,BackendState=phase)),(state,None))


class TestProvisioning(unittest.IsolatedAsyncioTestCase):
  async def asyncSetUp(self):
    self.temp = tempfile.TemporaryDirectory()
    self.addCleanup(self.temp.cleanup)
    self.data = Path(self.temp.name)
    overrides = patch.multiple(vpn, DATA=self.data, LEGACY=(), storage=lambda:None)
    overrides.start()
    self.addCleanup(overrides.stop)
    self.net = NS(snapshot=lambda:{'wifi':[PAIR[0]]},refresh=AsyncMock())
    self.service = vpn.VPN(self.net)

  async def test_concurrent_update(self):
    with patch.object(vpn,'updating',return_value=True),patch.object(vpn,'install') as install:
      result = await self.service.handle(request({'action':'challenge'}))
      self.assertEqual(result.status,409)
      install.assert_not_called()

  async def test_no_unverified_setup(self):
    with patch.object(vpn,'install') as install:
      result = await self.service.handle(request({'action':'install','nonce':'0'*48,'proof':''}))
      self.assertEqual(result.status,403)
      with self.assertRaises(web.HTTPBadRequest):
        await self.service.handle(request({'action':'install','url':'https://somewhere.invalid/'}))
      install.assert_not_called()

  async def test_hotspot_flow_never_queries_vehicle_or_usb(self):
    with patch.object(vpn,'internet_gateway',return_value=True),patch.object(vpn.update,'stable_parked',side_effect=AssertionError), \
         patch.object(vpn.update,'parked',side_effect=AssertionError), patch.object(vpn.update,'parking_state',side_effect=AssertionError), \
         patch.object(vpn.update,'status',side_effect=AssertionError), \
         patch.object(self.service,'setup',return_value={'state':'login'}) as setup:
      challenge = json.loads((await self.service.handle(request({'action':'challenge'}))).body)
      self.assertFalse(challenge['serial'])
      response = await self.service.handle(request({'action':'install','nonce':challenge['nonce'],'proof':''}))
      self.assertEqual(response.status,200)
      self.assertEqual(response.headers['Cache-Control'],'no-store')
      setup.assert_awaited_once()

  async def test_no_automatic_install(self):
    with patch.object(vpn,'launch') as launch,patch.object(vpn,'install') as install:
      async for _ in self.service.lifecycle(None):
        await asyncio.sleep(.01)
      self.assertEqual(self.service.phase,'absent')
      launch.assert_not_called()
      install.assert_not_called()

  async def test_external_untouched(self):
    with patch.object(vpn,'LEGACY',(self.data,)),patch.object(vpn,'launch') as launch,patch.object(vpn,'install') as install:
      service=vpn.VPN(self.net)
      self.assertEqual(await service.setup(),{'state':'external'})
      self.assertEqual(service.addresses(lambda:{'vpn':['100.80.0.2']}),{'vpn':['100.80.0.2']})
      launch.assert_not_called()
      install.assert_not_called()

  async def test_two_boots_reuse_state_without_up(self):
    (self.data/'bin').mkdir()
    (self.data/'state').mkdir(mode=0o700)
    state=self.data/'state'/'tailscaled.state'
    state.write_bytes(b'test-identity')
    with patch.object(vpn,'check_bins'),patch.object(vpn,'launch',return_value=NS(returncode=0)) as launch:
      for i in range(2):
        service = vpn.VPN(self.net)
        async for _ in service.lifecycle(None):
          for _ in range(100):
            if service.daemon: break
            await asyncio.sleep(.01)
        self.assertEqual(launch.await_count,i+1)
        self.assertIn('--statedir='+str(state.parent),launch.await_args.args)
        self.assertIn('--tun=userspace-networking',launch.await_args.args)
        self.assertEqual(launch.await_args.args[0],'tailscaled')
        self.assertEqual(state.read_bytes(),b'test-identity')

  async def test_force_login_never_used(self):
    (self.data/'bin').mkdir()
    self.service.daemon=NS(returncode=None)
    self.service.phase='ready'
    with patch.object(self.service,'status',return_value=''),patch.object(vpn,'launch') as launch:
      self.assertEqual(await self.service.setup(),{'state':'ready'})
      launch.assert_not_called()

  async def test_stale_vpn_removed(self):
    self.service.phase, self.service.ip='ready','100.92.3.4'
    self.service.last=time.monotonic()
    read=lambda:{'wifi':['192.168.0.8'],'vpn':[],'errors':{'vpn':'missing'}}
    self.assertEqual(self.service.addresses(read),{'wifi':['192.168.0.8'],'vpn':['100.92.3.4'],'errors':{}})
    self.service.last-=16
    self.assertEqual(self.service.addresses(read)['vpn'],[])
