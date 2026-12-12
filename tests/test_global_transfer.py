import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments import global_transfer
from methane_forecast import global_archive
from methane_forecast.odds import continuation


class GlobalTransferTests(unittest.TestCase):
    def test_archive_partitions_blank_inputs_and_does_not_parse_future_responses(self):
        columns = ["test","set","lab_id","file_id","bottle_id","substrate",
                   "mass_inoc","mass_sub","c_vs_sub_m","c_vs_inoc","anchor_day","target_day"]
        roster = pd.DataFrame([
            (1,1.3,"E01",1,10,"Cellulose",10,1,.9,.2,6,14),
            (1,1.3,"E01",1,11,"Cellulose",10,1,.9,.2,7,14),
            (1,1.3,"E01",2,12,"Cellulose",10,1,.9,.2,7,14),
        ],columns=columns)
        blanks = pd.DataFrame([
            (1,1.3,"E01",1,20,"Blank",10,0,0,.2,None,None),
            (1,1.3,"E01",2,21,"Blank",10,0,0,.2,None,None),
        ],columns=columns)
        setup = pd.concat([roster,blanks],ignore_index=True).drop(columns=["anchor_day","target_day"])
        records = ["bottle_id,time_d,cvCH4"]
        for b,a in zip((10,11,12),(6,7,7),strict=True):
            records.extend(f"{b},{d},{v}" for d,v in [(2,12),(3,25),(4,40),(a,55),(14,"UNPARSED")])
        records.extend(["20,2,2","20,4,4","20,6,6","20,7,60","20,8,UNPARSED","21,3,30","21,6,60",
                        "200,1,UNPARSED"])
        blob = "\n".join(records).encode("ascii")
        with patch.object(global_archive,"schedule",return_value=(roster,None)):
            with patch.object(global_archive,"GAS_SHA",hashlib.sha256(blob).hexdigest()):
                out, excluded = global_archive.load_prefixes(setup,blob)
        self.assertEqual(len(excluded),0)
        self.assertNotIn("gain",out)
        self.assertTrue(out.carried_origin.all())
        np.testing.assert_array_equal(out.n_blank,[1,1,1])
        np.testing.assert_allclose(out.b100,[3,30,30])
        np.testing.assert_allclose(out.b50,[1.5,1.75,17.5])

    def test_tampered_forecast_fails_before_any_source_access(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            protocol=root/"protocol"
            protocol.write_bytes(b"frozen protocol")
            for name in global_transfer.LOCKED:
                (root/name).write_bytes(b"frozen evidence")
            lock=dict(archive=global_archive.REV,protocol_sha256=global_transfer.digest(protocol),
                      implementation=global_transfer.implementation(),training={},
                      locked={name:global_transfer.digest(root/name) for name in global_transfer.LOCKED})
            (root/"lock.json").write_text(json.dumps(lock),encoding="ascii")
            (root/"forecasts.csv").write_bytes(b"edited forecast")
            with (patch.object(global_transfer,"DEST",root), patch.object(global_transfer,"PROTOCOL",protocol),
                  patch.object(global_transfer,"TRAIN",()),patch.object(global_archive,"source") as fetch):
                with self.assertRaisesRegex(ValueError,"differ from the lock"):
                    global_transfer.score()
                fetch.assert_not_called()

    def test_trend_can_reverse_plateau_monotonicity(self):
        pred = continuation(np.array([120.,132.]),173.,14.,141.,4.,1.,.5,.013)
        np.testing.assert_allclose(pred,[14.00463706,13.90954669],atol=1e-8)
        self.assertLess(pred[1],pred[0])
