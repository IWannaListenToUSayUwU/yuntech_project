import csv
import tempfile
from datetime import datetime,timedelta
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from cross_station import window, compare, corroborate, recover_station, join_boundaries
from recovery import part_match, sample_parts
from reverse_lookup import anchor, search
from gate import Gate
from simulation import evaluate


def row(i=0,k=0):
    t=datetime(2026,1,1)+timedelta(seconds=600*k+i)
    v=np.eye(12)[i].tolist()
    return dict(station=f"P{k}",event_id=f"{k}_{i}",original_bib=f"#{10000+i}",resolved_bib=f"#{10000+i}",
        candidates=set(),support={},clean_frames={1,2},profiles=[np.array([v]*3)],
        embeddings=[v]*4,measured=True,duplicate_of_event="",identity_source="observed",
        time=t,recording=t,reference_time=t,source_file="a",timing_grade="A",
        recovery=dict(line=[0,100,200,100],bounds=[0,200],direction="down",fps=30,size=[200,200],end=10),
        segment={},first_mat_time_sec="1.00")


def samples(lo,hi):
    return [(1+i/30,30+i,(20,i,80,100+i),True,False,None) for i in range(lo,hi)]


class RecoveryTests(unittest.TestCase):
    def test_window_outlier(self):
        a=row()
        refs=[(row(i),t) for i,t in enumerate([604,602,601,600,603,9000,601])]
        refs[-1][0]["time"]+=timedelta(seconds=370)
        data,minutes=window(refs,a)
        self.assertEqual(minutes,10)
        self.assertEqual(len(data),6)
        self.assertNotIn(9000,data)

    def test_weak_needs_two_independent_stations(self):
        a,b,c=[[row(i,k) for i in range(7)] for k in range(3)]
        x=a[-1]
        x.update(original_bib="",candidates={"#10001"},support={"#10001":{1}})
        def links(groups):
            hits=[p for g in groups for p in compare(a,g,True) if p["a"] is x]
            corroborate(hits)
            return [p for p in hits if p["status"]=="accepted"]
        self.assertFalse(links([b]))
        self.assertFalse(links([b,b]))
        self.assertEqual(len(links([b,c])),2)
        x["support"]["#10001"].add(2)
        self.assertFalse(links([b,c]))

    def test_confirmed_before_other_station(self):
        a=row()
        a.update(measured=False,first_mat_time_sec="",timing_grade="D")
        a["segment"]["nearby"]=samples(-12,-6)+samples(7,13)
        recover_station([a])
        self.assertEqual(a["first_mat_time_sec"],"1.00")
        self.assertEqual(a["timing_grade"],"B")
        a["first_mat_time_sec"]="0.93"
        recover_station([a])
        self.assertEqual(a["first_mat_time_sec"],"0.93")

    def test_adjacent_unique(self):
        a,b=row(),row()
        a.update(original_bib="",resolved_bib="",identity_source="unknown",first_mat_time_sec="9.86")
        b.update(event_id="late",source_file="b",recording=a["recording"]+timedelta(seconds=10),measured=False)
        left=[(t+9,*o) for t,*o in samples(-6,0)]
        right=[(t-1,*o) for t,*o in samples(1,7)]
        a["segment"]=dict(last=left,tail=left)
        b["segment"]=dict(first=right,head=right)
        join_boundaries([a,b,dict(b,event_id="rival")])
        self.assertFalse(a["resolved_bib"])
        join_boundaries([a,b])
        self.assertEqual(a["resolved_bib"],"#10000")
        self.assertEqual(a["first_mat_time_sec"],"9.86")
        self.assertEqual(b["attached_to"],a["event_id"])

    def test_boundary_time(self):
        a,b=row(),row()
        for r in (a,b):
            r.update(measured=False,first_mat_time_sec="",timing_grade="D")
        b.update(event_id="later",source_file="b",recording=a["recording"]+timedelta(seconds=10))
        # The line falls 0.10 s inside the second clip.
        left=[(t+9.1,*o) for t,*o in samples(-10,-4)]
        right=[(t-.9,*o) for t,*o in samples(4,10)]
        a["segment"]=dict(last=left,tail=left)
        b["segment"]=dict(first=right,head=right)
        join_boundaries([a,b])
        self.assertEqual(b["first_mat_time_sec"],"0.10")
        self.assertEqual(b["time"],a["recording"]+timedelta(seconds=10.1))
        self.assertFalse(a["measured"])

    def test_parts(self):
        image=np.zeros((150,120,3),np.uint8)
        pts=np.zeros((17,3))
        pts[[5,6,11,12]]=[[20,20,1],[50,20,1],[20,80,1],[50,80,1]]
        a={}
        for t in (0,.3):
            sample_parts(a,image,dict(landmarks=pts),[],t)
        a["parts"]["torso"]["embeddings"]=[[1,0]]*2
        self.assertAlmostEqual(part_match(a,a)["distance"],0)
        self.assertIsNone(part_match(a,dict(parts={"shin":a["parts"]["torso"]})))

    def test_reverse_reject_drift(self):
        class Fake:
            def set(self,k,v):
                self.f=v
                return True
            def get(self,k):
                import cv2
                return self.f if k==cv2.CAP_PROP_POS_FRAMES else 0
            def read(self):
                self.f+=1
                return True,np.zeros((220,200,3),np.uint8)
        p=row()
        p.update(ever_moving=True,gate=Gate([0,100,200,100],[0,200],"down",30),observations=samples(3,12))
        start=anchor(p)
        with patch("reverse_lookup.detect",return_value=[(.99,(20,-3,80,97))]),patch("reverse_lookup.flow_match",return_value=False):
            self.assertFalse(search(Fake(),p,start,None,None,{},0))
        p["mat_time"]=.5
        self.assertIsNone(anchor(p))

    def test_simulation(self):
        a=row()
        a["segment"]["nearby"]=samples(-45,46)
        with tempfile.TemporaryDirectory() as td:
            evaluate({"race":{}},{"P0":[a]},Path(td))
            with (Path(td)/"simulation_trials.csv").open(encoding="utf-8-sig") as stream:
                data=list(csv.DictReader(stream))
            self.assertEqual(len(data),6)
            self.assertEqual(data[0]["outcome"],"matched")
            self.assertEqual(data[-1]["outcome"],"miss")
        self.assertEqual(a["first_mat_time_sec"],"1.00")
