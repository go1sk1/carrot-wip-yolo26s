"""Bounded real samples, no interpolated history or inherited steering vote."""
from types import SimpleNamespace as NS
import unittest

from openpilot.common.internal_identity import CD210
from openpilot.selfdrive.turnlab import observations as obs, assist_contract
from test_observation import Messages, CFG, START, MS


class CarSamplesTest(unittest.TestCase):
    def setUp(self):
        self.cs=Messages.make(CD210,-1)['carState']
        self.queue=[]
        self.reader=obs.ReadOnly(CFG,None,min_evidence_ns=assist_contract.MIN_EVIDENCE_NS)
        self.reader.samples=obs.CarSamples(NS(sub_sock=lambda name,conflate:(name,conflate),
            recv_one_or_none=lambda sock:self.queue.pop(0) if self.queue else None))
        self.assertEqual(self.reader.samples.sock,('carState',False))
        for i in range(-60,1):
            self.reader.history.add(obs.sensor_row(self.cs,START+i*10*MS))
        self.reader.voter.count=8

    def push(self,ms,**change):
        self.queue.append(NS(logMonoTime=START+ms*MS,valid=True,
                             carState=NS(**{**vars(self.cs),**change})))

    def advance(self,ms):
        self.reader.update_history(self.cs,START+ms*MS,START+(ms+1)*MS)

    def test_complete_batch_retains_only_real_measurements_and_restarts_confirmation(self):
        for i in (9,21,30,43,52,61,73):
            self.push(i,steeringAngleDeg=float(i))
        self.advance(73)
        h=self.reader.history
        self.assertEqual(h.n,68)
        self.assertEqual(h.rows[61:67,3].tolist(),[-9.,-21.,-30.,-43.,-52.,-61.])
        self.assertEqual(h.last,START+73*MS)
        self.assertEqual(self.reader.voter.count,0)
        self.assertEqual(self.reader.min_evidence_ns,330*MS)

    def test_real_gap_or_incomplete_or_stale_batch_requires_warmup(self):
        self.push(12);self.push(73)
        self.advance(73)
        self.assertEqual(self.reader.history.n,1)
        self.push(83);self.push(105);self.push(154)
        self.advance(144)
        self.assertEqual(self.reader.history.n,1)
        self.advance(154)
        self.assertEqual(self.reader.history.n,2)
        for i in range(164,275,10):
            self.push(i)
        self.advance(274)
        self.assertEqual(self.reader.history.n,1)

    def test_intervening_driver_or_fault_blocks_even_a_short_burst(self):
        for key in ('steeringPressed','gasPressed','brakePressed','steerFaultTemporary','steerFaultPermanent'):
            with self.subTest(key=key):
                self.setUp()
                self.push(10,**{key:True});self.push(20)
                self.advance(20)
                self.assertEqual(self.reader.voter.count,0)
                self.assertGreaterEqual(self.reader.blocked_until,START+320*MS)

    def test_out_of_order_invalid_or_unbounded_input_fails_closed(self):
        for times in ((12,10,73),(10,10,73),range(1,24)):
            self.setUp()
            for i in times:
                self.push(i)
            with self.assertRaises(ValueError):
                self.advance(73)
        self.setUp()
        self.push(10);self.queue[-1].valid=False;self.push(73)
        with self.assertRaises(ValueError):
            self.advance(73)

    def test_partial_batch_cannot_hide_override_or_supply_history(self):
        self.push(10,steeringPressed=True)
        self.push(30)
        self.advance(73)
        self.assertEqual(self.reader.history.n,1)
        self.assertGreaterEqual(self.reader.blocked_until,START+373*MS)
