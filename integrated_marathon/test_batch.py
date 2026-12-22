"""No files from the race, GPU, GUI, or remote service are used."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import race_runner as rr


def gate(x):
    return dict(line=[x,.4,.9,.5],direction="down",confirmed=True)


class Batch(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.path=self.root/"settings.json"
        self.cfg={"global":{"tracker_config":"a","person_model":"b","bib_model":"c"},
                  "stations":[dict(id=sid,camera=gate(.1) if i==0 else {},
                                   videos=[dict(path=sid+".mp4",start_time=f"2026-01-01T0{i}:00:00")])
                              for i,sid in enumerate(("P1","P2","SV"))]}
        self.path.write_text(json.dumps(self.cfg))

    def test_interrupt(self):
        with patch.object(rr,"choose_gate",side_effect=[gate(.2),KeyboardInterrupt()]) as choose:
            with self.assertRaises(KeyboardInterrupt):
                rr.prepare(self.path,self.root)
            self.assertEqual([c.args[1] for c in choose.call_args_list],["P2","SV"])
        with patch.object(rr,"choose_gate",return_value=gate(.3)) as choose:
            rr.prepare(self.path,self.root)
            rr.prepare(self.path,self.root)
            choose.assert_called_once_with(self.root/"SV.mp4","SV")
        with patch.object(rr,"choose_gate",return_value=gate(.4)) as choose:
            cfg=rr.prepare(self.path,self.root,"p2")
            self.assertEqual(choose.call_count,1)
            self.assertEqual([s["camera"]["line"][0] for s in cfg["stations"]],[.1,.4,.3])
        with self.assertRaises(ValueError):
            rr.prepare(self.path,self.root,"p4")

    def test_block_invalid(self):
        self.cfg["stations"][-1]["camera"]=gate(.9)
        with patch("cv2.VideoCapture") as cap:
            with self.assertRaises(ValueError):
                rr.run(self.cfg,self.root,self.root/"out",cloud=True)
            cap.assert_not_called()

    def execute_mock(self,fail):
        for i,station in enumerate(self.cfg["stations"]):
            station["camera"]=gate((i+1)/10)
        out=self.root/"out"
        barrier=threading.Barrier(2,timeout=4)
        seen={}
        tries=[]
        def fake(command,env,cwd,check,timeout):
            sid=command[command.index("--station")+1]
            seen[sid]=(cwd,env["MARATHON_CLIP_START"],command[command.index("--timing-line")+1])
            tries.append(sid)
            if sid!="SV" and tries.count(sid)==1:
                barrier.wait()
            if sid=="P1" and tries.count(sid)<=fail:
                raise RuntimeError("simulated failure")
            (cwd/"fake_timing.csv").touch()
            (cwd/"fake_review_panel.mp4").touch()
        with patch("cv2.VideoCapture") as cap,patch.object(rr.subprocess,"run",side_effect=fake),patch("cross_station.reconcile") as merge:
            cap.return_value.get.return_value=100
            def run():
                rr.run(self.cfg,self.root,out,cloud=True,roster_bytes=b"mock")
            if fail>1:
                with self.assertRaises(RuntimeError):
                    run()
                merge.assert_not_called()
            else:
                run()
                merge.assert_called_once()
                for i,sid in enumerate(("P1","P2","SV")):
                    self.assertEqual(seen[sid],(out/sid/sid,f"2026-01-01T0{i}:00:00",f"{10*(i+1)}.0,40.0,90.0,50.0"))
        progress=json.loads((out/"progress.json").read_text())
        self.assertEqual(progress["running"],[])
        self.assertEqual(bool(progress["failed"]),fail>1)
        self.assertEqual(sorted(tries),sorted(["P1"]*min(2,fail+1)+["P2","SV"]))    # the others still ran
        self.assertEqual(progress["gpu_workers"],2)

    def test_bundle_leaves_the_roster_out(self):
        from zipfile import ZipFile
        folder=self.root/"P1"/"clip"
        folder.mkdir(parents=True)
        for name in ("a_timing.csv","crop.jpg","a_reader.jsonl","other.jsonl","video.mp4"):
            (folder/name).write_bytes(name.encode())
        (self.root/"bib_roster.csv").write_text("bib")
        for _ in range(2):          # packing again replaces the old file and never packs itself
            rr.bundle(self.root)
        with ZipFile(self.root/"diagnostics.zip") as package:
            self.assertEqual(sorted(package.namelist()),["P1/clip/a_reader.jsonl","P1/clip/a_timing.csv","P1/clip/crop.jpg","settings.json"])
            self.assertEqual(package.read("P1/clip/crop.jpg"),b"crop.jpg")

    def test_two_workers(self):
        self.execute_mock(0)

    def test_one_failure_is_retried(self):
        self.execute_mock(1)

    def test_failure_no_merge(self):
        self.execute_mock(2)

    def test_commit_error_does_not_stop_the_race(self):
        progress={"completed":[],"running":[],"failed":{}}
        jobs=[({"id":"P1"},{},Path(f"{i}.mp4")) for i in range(5)]
        def broken():
            raise OSError("volume busy")
        rr.dispatch(jobs,2,lambda *job: None,progress,lambda: None,broken)
        self.assertEqual(len(progress["completed"]),5)
