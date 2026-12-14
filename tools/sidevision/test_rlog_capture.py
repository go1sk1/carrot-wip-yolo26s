import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from .runtime import configure_runtime
configure_runtime()
import cv2
import numpy as np
from .learning_events import event_archive
from .rlog_capture import capture,read_bundle
from .usb_export import export_to
from .event_inbox import import_folder


class RlogCaptureTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(tempfile.mkdtemp(prefix='rlogs-',dir=os.environ['SIDEVISION_TEST_ROOT']))
        self.spool=self.root/'spool';self.spool.mkdir()
        _,jpg=cv2.imencode('.jpg',np.zeros((96,160,3),np.uint8))
        rows=[]
        for i in range(4):
            row={'session':'test','route_id':'00000001--abc','source_segment_index':7,
                 'received_monotonic_s':i*.2,'width':160,'height':96,'detections':[], 'source_frame_id':i}
            rows.append((row,jpg.tobytes(),None))
        self.event=event_archive(self.spool/'event.zip',rows,{},[])
        self.payload=b'opaque original log bytes; archive transport does not rewrite them'
        self.entry={'segment':'00000001--abc--7','index':7,'exists':True,'closed':True,
            'name':'rlog.zst','bytes':len(self.payload),'sha256':hashlib.sha256(self.payload).hexdigest()}

    def opener(self,url,**kwargs):
        if '/api/sidevision/rlogs?' in url:
            return io.BytesIO(json.dumps({'schema':'sidevision-rlog-catalog-v1','route_id':'00000001--abc','segments':[self.entry]}).encode())
        self.assertIn('/api/dashcam/replay-source/00000001--abc--7/rlog',url)
        return io.BytesIO(self.payload)

    def test_closed_log_usb_and_pc_automatic_binding(self):
        from .rlog_capture import event_manifest
        summary=event_manifest(self.event)
        self.assertNotIn('files',summary)
        self.assertEqual(summary['source_segments'],[7])
        with patch('urllib.request.urlopen',side_effect=self.opener):
            result=capture(self.event,self.spool,'http://192.168.60.1:7000')
        metadata=read_bundle(result['bundle']);self.assertEqual(len(metadata['files']),1)
        usb=self.root/'usb';usb.mkdir();self.assertEqual(export_to(self.spool,usb)['copied'],2)
        self.assertEqual(len(list(usb.glob('sidevision-event-*.zip'))),1)
        self.assertEqual(len(list(usb.glob('sidevision-rlogs-*.zip'))),1)
        self.assertFalse((usb/'Sidevision').exists())
        (usb/'personal.zip').write_bytes(b'user-owned unrelated file')
        self.assertEqual(export_to(self.spool,usb)['copied'],0)
        reviews=import_folder(usb,self.root/'inbox');self.assertEqual(len(reviews),1)
        review=reviews[0];source=review/'logs/00000001--abc--7/rlog.zst'
        self.assertEqual(source.read_bytes(),self.payload)
        annotations=review/'annotations.json';annotations.write_text('human edits preserved')
        import_folder(usb,self.root/'inbox')
        self.assertEqual(annotations.read_text(),'human edits preserved')
        self.assertEqual((usb/'personal.zip').read_bytes(),b'user-owned unrelated file')
        self.assertEqual(json.loads((review/'summary.json').read_text())['original_rlogs'],['logs/00000001--abc--7/rlog.zst'])

    def test_open_segment_stays_pending(self):
        self.entry['closed']=False
        with patch('urllib.request.urlopen',side_effect=self.opener),self.assertRaisesRegex(ValueError,'기록 중'):
            capture(self.event,self.spool,'http://192.168.60.1:7000')
        self.assertFalse((self.spool/'rlogs').exists())

    def test_interrupted_bundle_retries_without_removing_previous_attempt(self):
        digest=hashlib.sha256(self.event.read_bytes()).hexdigest()
        pending=self.spool/'rlogs'/(digest+'.pending')
        pending.parent.mkdir();pending.write_bytes(b'interrupted original attempt')
        with patch('urllib.request.urlopen',side_effect=self.opener):
            result=capture(self.event,self.spool,'http://192.168.60.1:7000')
        self.assertEqual(result['state'],'complete')
        self.assertEqual(pending.read_bytes(),b'interrupted original attempt')
        self.assertEqual(read_bundle(result['bundle'])['event_sha256'],digest)

    def test_truncated_or_modified_download_not_published(self):
        self.entry['sha256']='0'*64
        with patch('urllib.request.urlopen',side_effect=self.opener),self.assertRaisesRegex(ValueError,'SHA256'):
            capture(self.event,self.spool,'http://192.168.60.1:7000')
        self.assertFalse((self.spool/'rlogs').exists())


if __name__=='__main__':unittest.main()
