import ast
import importlib.util
import types
import unittest
from unittest.mock import patch


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m


class MaintenancePolicyTests(unittest.TestCase):
    def test_administrative_gate_does_not_sample_vehicle(self):
        m=load('maintenance_policy','integration/legacy/maintenance_policy.py')
        def forbidden(*a,**k):raise AssertionError('vehicle state was sampled')
        mobile=types.SimpleNamespace(maintenance_sample=forbidden,park_sample=forbidden,parked_sample=forbidden)
        m.configure_mobile(mobile)
        self.assertEqual(mobile.parked_sample(),m.MODE)
        self.assertEqual(mobile.MaintenanceGate(sample=forbidden)(),m.MODE)
        namespace={'status':lambda:{'checkpoint':{'id':'saved'},'automatic':{}},'read':forbidden}
        m.configure_update(namespace)
        self.assertIsNotNone(namespace['auto_position']())
        self.assertTrue(namespace['status']()['restore_ready'])
        self.assertFalse(namespace['status']()['maintenance_condition_checks'])

    def test_checkpoint_policy_retains_integrity_assertions(self):
        m=load('checkpoint_config','tools/configure_checkpoint_policy.py')
        source="assert params['IsOffroad']=='1'\nassert link['connected'] and link['parked']\nassert digest(source)==expected\n"
        result,count=m.strip_vehicle_asserts(source)
        self.assertEqual(count,2)
        self.assertIn('digest(source) == expected',result)
        ast.parse(result)

    def test_windows_background_ssh_uses_no_window_creation_flag(self):
        m=load('pc_checkpoint_agent','tools/pc_checkpoint_agent.py')
        with patch.object(m.os,'name','nt'), patch.object(m.subprocess,'CREATE_NO_WINDOW',0x08000000,create=True), patch.object(m.subprocess,'run') as run:
            m.run_hidden(['ssh','-V'],capture_output=True)
            self.assertEqual(run.call_args.kwargs['creationflags'],0x08000000)
