"""Synthetic GPT, admission and HTTP tests. Never open a physical device."""
import asyncio
import binascii
import contextlib
import hashlib
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from aiohttp.test_utils import TestClient, TestServer
from . import data_expand as grow, mobile_setup_ui as ui, wifi_view

SIZE = 128 << 21
TARGET = (SIZE - 33) // 2048 * 2048 - grow.START


def fixture(length=grow.ORIGINAL, size=SIZE, overlap=False):
    entries = bytearray(128 * 128)
    for i in range(17):
        start = 2048*(i+1) if i != 16 else grow.START
        end = start + (length if i == 16 else 2048) - 1
        struct.pack_into('<16s16sQQ', entries, 128*i, b'example', bytes([i+1])*16, start, end)
    if overlap:
        entries[128*17] = 1

    def header(pos, alt, slots):
        block = bytearray(512)
        struct.pack_into('<8sIIIIQQQQ16sQIII', block, 0, b'EFI PART', 65536, 92, 0, 0,
                         pos, alt, 34, size-34, b'disk', slots, 128, 128, binascii.crc32(entries))
        struct.pack_into('<I', block, 16, binascii.crc32(block[:92]))
        return block
    mbr = bytearray(512)
    mbr[450] = 238
    mbr[-2:] = b'\x55\xaa'
    struct.pack_into('<II', mbr, 454, 1, size-1)
    return bytes(mbr + header(1, size-1, 2) + entries + entries + header(size-1, 1, size-33))


class Geometry(unittest.TestCase):
    def setUp(self):
        self.table = fixture()
        self.enterContextCompat(patch.object(grow, 'FACTORY', hashlib.sha256(self.table[1024:34*512]).hexdigest()))

    def enterContextCompat(self, cm):
        result = cm.start()
        self.addCleanup(cm.stop)
        return result

    def test_exact_layout_and_already_grown(self):
        self.assertEqual(grow.layout(self.table, SIZE), (grow.ORIGINAL, TARGET))
        self.assertEqual(grow.layout(fixture(TARGET), SIZE), (TARGET, TARGET))
        self.assertEqual(grow.layout(fixture(size=grow.IMAGE), SIZE), (grow.ORIGINAL, TARGET))
        for n in (64,128,256,512,1024,2048):
            size = n << 21
            original, target = grow.layout(fixture(size=size), size)
            self.assertLess(original, target)
            self.assertEqual((grow.START+target) % 2048, 0)
            self.assertLessEqual(grow.START + target, size-33)
            self.assertLess(size-33-grow.START-target, 2048)

    def test_no_guessing_custom_layout_or_unknown_tail(self):
        for table in (fixture(overlap=True), fixture(grow.ORIGINAL+8), self.table[:-512], fixture(size=SIZE-1)):
            with self.assertRaises(ValueError):
                grow.layout(table, SIZE)
        for pos in (450, 464, 511, 512, 530, 545, 1026, 17*512, -12, -513, -3000):
            damaged = bytearray(self.table)
            damaged[pos] ^= 8
            with self.assertRaises(ValueError):
                grow.layout(damaged, SIZE)
        for size in (grow.IMAGE-1, 1<<33):
            with self.assertRaises(ValueError):
                grow.layout(self.table, size)

    @unittest.skipUnless(sys.platform=='linux','pread support')
    def test_legacy_gpt_refuses_nonempty_new_end(self):
        with tempfile.TemporaryFile() as out:
            raw = fixture(size=grow.IMAGE)
            out.write(raw[:34*512])
            out.seek((grow.IMAGE-33)*512)
            out.write(raw[34*512:])
            out.seek(SIZE*512-10)
            out.write(b'other-data')
            out.flush()
            with self.assertRaises(ValueError):
                grow.read_table(out.fileno(),SIZE)

    def test_binding_and_space_states(self):
        def plan(kernel=grow.ORIGINAL, fs=grow.ORIGINAL, length=grow.ORIGINAL, target=TARGET, boot='a'):
            return grow.Plan(SIZE, self.table,length,kernel,fs,'u',target,boot)
        self.assertEqual(plan().state,'ready')
        self.assertEqual(plan(target=grow.ORIGINAL+2048).state,'small')
        self.assertEqual(plan(length=TARGET).state,'resume')
        self.assertEqual(plan(TARGET,TARGET,TARGET).state,'full')
        self.assertNotEqual(plan().revision,plan(boot='b').revision)
        self.assertNotEqual(plan().revision,plan(TARGET).revision)

    def test_gate_and_usb_exclusion(self):
        with tempfile.TemporaryDirectory() as folder:
            dummy = Path(folder)/'dummy'
            dummy.touch()
            self.enterContextCompat(patch.object(grow,'DISK',dummy))
            m=Mock()
            m.update_lock.side_effect=lambda *a,**k:contextlib.nullcontext()
            m.idle_backup.side_effect=BlockingIOError
            m.state.return_value={'active':'v'}
            m.park_target.return_value=m.pending_install.return_value=m.completion_pending.return_value=False
            with self.assertRaisesRegex(ValueError,'USB'):
                grow.maintain(None,m,'v')
            m.idle_backup.side_effect=lambda *_:contextlib.nullcontext()
            p=grow.Plan(SIZE,self.table,grow.ORIGINAL,grow.ORIGINAL,grow.ORIGINAL,'u',TARGET,'a')
            self.enterContextCompat(patch.object(grow,'inspect',return_value=p))
            self.enterContextCompat(patch.object(grow,'rehearse',return_value=fixture(TARGET)))
            self.enterContextCompat(patch.object(grow,'DATA',Path(folder)))
            self.enterContextCompat(patch.object(grow.os,'access',return_value=True))
            power=self.enterContextCompat(patch.object(grow,'power'))
            apply=self.enterContextCompat(patch.object(grow,'apply'))
            m.MaintenanceGate.side_effect=lambda sample:sample
            m.park_target.return_value={'pending':True}
            with self.assertRaises(ValueError):
                grow.maintain(None,m,'v')
            m.park_target.return_value=None
            self.assertEqual(grow.maintain(None,m,'v')['state'],'ready')
            with self.assertRaises(ValueError):
                grow.maintain(None,m,'v','a'*64)
            m.park_sample.side_effect=RuntimeError('moving')
            with self.assertRaisesRegex(RuntimeError,'moving'):
                grow.maintain(None,m,'v',p.revision)
            power.side_effect=ValueError('power')
            with self.assertRaisesRegex(ValueError,'power'):
                grow.maintain(None,m,'v',p.revision)
            apply.assert_not_called()

    def test_failed_snapshot_and_changed_plan_stop_before_write(self):
        p=grow.Plan(SIZE,self.table,grow.ORIGINAL,grow.ORIGINAL,grow.ORIGINAL,'u',TARGET,'a')
        with patch.object(grow,'backup') as backup, patch.object(grow,'write_end') as write, patch.object(grow,'inspect') as probe:
            backup.side_effect=OSError('full')
            with self.assertRaises(OSError):
                grow.apply(-1,p,b'',Mock())
            backup.side_effect=None
            probe.return_value=None
            with self.assertRaises(ValueError):
                grow.apply(-1,p,b'',Mock())
            probe.return_value=p
            with self.assertRaises(RuntimeError):
                grow.apply(-1,p,b'',Mock(side_effect=RuntimeError('stop')))
            write.assert_not_called()


class Api(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.plan = dict(state='ready', current=17, target=220, free=5, revision='a'*64)
        self.run_helper=AsyncMock(return_value=self.plan)
        self.patches=[patch.object(ui,'execute',self.run_helper),patch.object(ui,'public_status',return_value={})]
        for p in self.patches:p.start()
        self.client=TestClient(TestServer(wifi_view.application(wifi_view.Preview(),lambda:{},ui.ROOT)))
        await self.client.start_server()
        self.origin=str(self.client.make_url('/')).rstrip('/')

    async def asyncTearDown(self):
        await self.client.close()
        for p in reversed(self.patches):p.stop()

    async def post(self,body,origin=None):
        return await self.client.post('/api/storage/expand',json=body,headers={'Origin':origin or self.origin})

    async def test_explicit_check_then_exactly_once(self):
        for url in ('/', '/api/storage','/api/setup'):
            await self.client.get(url)
        self.run_helper.assert_not_called()
        plan=await (await self.post({'action':'check'})).json()
        self.assertNotIn('revision',plan)
        self.run_helper.assert_awaited_once_with(ui.ROOT,'storage-plan',None)
        request={'action':'expand','ticket':plan['ticket'],'confirm':'expand-data'}
        self.assertEqual((await self.post(dict(request,device='/dev/sda'))).status,400)
        self.assertEqual((await self.post(dict(request,ticket='wrong'))).status,409)
        self.run_helper.return_value=dict(self.plan,state='complete')
        first,second=await asyncio.gather(self.post(request),self.post(request))
        self.assertEqual(sorted([first.status,second.status]),[200,409])
        self.run_helper.assert_awaited_with(ui.ROOT,'storage-grow',{'revision':'a'*64})
        self.assertEqual(self.run_helper.await_count,2)

    async def test_no_direct_commands_or_approval_on_unsupported_devices(self):
        self.assertEqual((await self.post({'action':'check'},'http://example.invalid')).status,403)
        for bad in ({'action':'check','path':'/dev/sda'}, {'action':'storage-grow'}, {'action':'expand'}, [], 1):
            self.assertEqual((await self.post(bad)).status,400)
        self.run_helper.assert_not_called()
        self.run_helper.return_value=dict(self.plan,state='full')
        self.assertNotIn('ticket',await (await self.post({'action':'check'})).json())

    async def test_expired_ticket(self):
        plan=await (await self.post({'action':'check'})).json()
        request={'action':'expand','ticket':plan['ticket'],'confirm':'expand-data'}
        with patch.object(ui,'time',Mock(monotonic=lambda:float('inf'))):
            self.assertEqual((await self.post(request)).status,409)
        self.run_helper.assert_awaited_once()

    async def test_fixed_worker_error(self):
        self.run_helper.side_effect=ui.SetupFailure('P단 확인')
        reply=await self.post({'action':'check'})
        self.assertEqual(reply.status,409)
        self.assertIn('P단',(await reply.json())['error'])
