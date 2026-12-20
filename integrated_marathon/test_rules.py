"""Synthetic regressions only. No media, model initialization or network required."""
import unittest
import tempfile
from pathlib import Path
import csv
import json

import numpy as np
from gate import Gate, update_vote
from evidence import quality, stitch, contrast_due
from cross_station import reconcile, csv_write
from clothing import clothing_descriptor, clothing_distance


def make_gate():
    return Gate((0,100,200,100),(0,200),"down",30)


def feed(x=50,missing=(),crowded=False):
    gate=make_gate()
    for i in range(30):
        if i not in missing:
            gate.observe(i/30,i,(x-10,0,x+10,80+2*i),i>=15,crowded)
    return gate


class Rules(unittest.TestCase):
    def test_delayed(self):
        g=feed()
        self.assertEqual(g.result["timing_grade"],"A")
        self.assertAlmostEqual(g.result["mat_time"],10/30)
        self.assertGreater(g.result["confirmed_at"],10/30)
        self.assertEqual(g.result["mat_frame"],10)
        self.assertTrue(feed(-6).result["edge"])
        self.assertIsNone(feed(-15).result)

    def test_bridge(self):
        self.assertEqual(feed(missing=(9,10,11)).result["timing_grade"],"B")
        self.assertIsNone(feed(missing=(9,10,11),crowded=True).result)
        self.assertIsNone(feed(missing=range(5,21)).result)

    def test_up_slanted(self):
        for direction in ["up","down"]:
            g=Gate((0,100,200,140),(0,200),direction,30)
            for i in range(30):
                g.observe(i/30,i,(40,0,60,130-2*i),True,False)
            self.assertEqual(bool(g.result),direction=="up")

    def test_estimates(self):
        g=make_gate()
        for i in range(12):
            g.observe(1+i/30,i,(40,106+2*i-100,60,106+2*i),True,False)
        self.assertIsNone(g.result)
        self.assertAlmostEqual(g.estimate()["seconds"],.9)
        g=make_gate()
        for i in range(30):
            g.observe(1+i/30,i,(40,2*i-20,60,80+2*i),True,False)
        self.assertAlmostEqual(g.masked_error(),0.)

    def test_votes(self):
        p={}
        for f,t in enumerate([111.901,112.001,112.101]):
            update_vote(p,f,t,"10219",1)
            self.assertEqual(len(p["bib_readings"]),1 if f<2 else 2)
        update_vote(p,2,112.101,"10219",.6)
        self.assertEqual(len(p["bib_readings"]),2)

    def test_image(self):
        crop=np.zeros((100,70,3),dtype=np.uint8)
        q=quality(crop,0)
        p={}
        self.assertTrue(contrast_due(p,q,1.))
        self.assertFalse(contrast_due(p,q,1.1))
        self.assertTrue(contrast_due(p,q,1.6))
        h=clothing_descriptor(crop)
        self.assertEqual(h.shape,(3,15))
        self.assertAlmostEqual(clothing_distance(h,h[:2]),0)

    def test_assignment(self):
        people={}
        for pid,start in [(1,0),(2,12)]:
            obs=[(i/30,i,(30,2*i-20,70,80+2*i),True,False,None) for i in range(start,start+9)]
            people[pid]=dict(observations=obs,raw_id=pid,seen_count=len(obs),start_frame=start,
                last_frame=start+8,trajectory_tail=[(v[1],v[2]) for v in obs],closest=(1,1),
                appearance=np.ones((3,15))/15,ever_moving=True,last_foot=(0,0,0),
                mat_time=None,bib="",box=obs[-1][2])
        self.assertEqual(stitch(people,(0,100,200,100),(0,200),"down",30),{2:1})
        self.assertEqual(people[1]["timing_grade"],"B")

    def test_bounce(self):
        g=make_gate()
        for i,d in enumerate([-20,-15,-10,-4,1,-2,4,6,9,12,15,17,20]):
            g.observe(i/30,i,(40,0,60,100+d),i>=9,True)
        self.assertEqual(g.result["mat_sample_frame"],4)
        self.assertEqual(g.candidates[-1]["reason"],"repeat")

    def test_unsafe_speed(self):
        for x,crowd in [(260,False),(50,True)]:
            g=make_gate()
            for i in range(12):
                g.observe(1+i/30,i,(x-20,6+2*i,x+20,106+2*i),True,crowd)
            self.assertIsNone(g.estimate())

    def test_replay(self):
        from replay import crossing_events
        points=[dict(seconds=i/30,frame=i,track_id="P2",box=(40,0,60,80+2*i),
                     ever_moving=i>=15) for i in range(30)]
        c=next(crossing_events(points,[0,100,200,100],"down",.4))
        self.assertAlmostEqual(c["crossing_sec"],feed().result["mat_time"],places=4)

    def test_stable_recovery(self):
        def samples(x=60):
            return [(i/30,i,(x-20,2*i-20,x+20,80+2*i),True,7<=i<=13,None)
                    for i in range(22)]
        gate=make_gate()
        gate.recover(samples())
        self.assertEqual(gate.result["timing_grade"],"B")
        self.assertAlmostEqual(gate.result["mat_time"],10/30)
        for obs in [samples(240),samples()[11:],samples()[:9],samples()[:4]+samples()[17:]]:
            trial=make_gate()
            trial.recover(obs)
            self.assertIsNone(trial.result)
        first=feed()
        measured=first.result.copy()
        first.recover(samples())
        self.assertEqual(first.result,measured)

    def test_first_crossing_survives_return(self):
        g=feed()
        first=g.result.copy()
        for i in range(30,70):
            g.observe(i/30,i,(30,0,70,80+2*(i-30)),True,False)
        self.assertEqual(g.result,first)

    def test_occluded_recovery_replay(self):
        from replay import crossing_events
        points=[dict(seconds=i/30,frame=i,track_id="P2",box=(40,0,60,80+2*i),
                     crowded=i in (8,12),ever_moving=True) for i in range(22) if i not in (9,10,11)]
        results=list(crossing_events(points,[0,100,200,100],"down",.4))
        self.assertEqual(len(results),1)
        self.assertEqual(results[0]["timing_grade"],"B")
        self.assertAlmostEqual(results[0]["crossing_sec"],10/30,places=4)
        for point in points:
            point["crowded"]=True
        self.assertFalse(list(crossing_events(points,[0,100,200,100],"down",.4)))

    def test_spike(self):
        gate=make_gate()
        for i in range(20):
            gate.observe(i/30,i,(30,0,70,155 if i==8 else 85),True,False)
        self.assertIsNone(gate.result)
        self.assertIn((8,"box_jump"),gate.rejected)

    def test_recheck_independence(self):
        from evidence import verified_reread
        state={}
        update_vote(state,1,0,"10486",.9)
        update_vote(state,2,.1,"10486",.8)
        self.assertFalse(verified_reread(state,"10486",[1,1,2]))
        update_vote(state,10,.3,"10486",.9)
        self.assertTrue(verified_reread(state,"10486",[1,10]))
        update_vote(state,20,.7,"10485",2.)
        self.assertFalse(verified_reread(state,"10486",[1,10]))

    def test_split_same_raw(self):
        def segments():
            people={}
            for pid,start in [(1,0),(2,12)]:
                obs=[(i/30,i,(30,2*i-20,70,80+2*i),True,False,None) for i in range(start,start+9)]
                h=np.ones((3,15))/15
                people[pid]=dict(observations=obs,raw_id=44,seen_count=len(obs),start_frame=start,
                    last_frame=start+8,trajectory_tail=[(v[1],v[2]) for v in obs],closest=(1,1),
                    appearance=h,ever_moving=True,last_foot=(0,0,0),split_retired=pid==1,split_start=pid==2,
                    outfit_samples=[(i/30,i,h,False) for i in [start,start+7]],
                    mat_time=None,bib="",box=obs[-1][2])
            return people
        def join(people):
            return stitch(people,(0,100,200,100),(0,200),"down",30)
        p=segments()
        self.assertEqual(join(p),{2:1})
        self.assertAlmostEqual(p[1]["mat_time"],10/30)
        p=segments()
        p[2]["outfit_samples"]=[]
        self.assertFalse(join(p))
        p=segments()
        p[1]["bib"]="10101"
        p[2]["bib"]="10102"
        self.assertFalse(join(p))

    def test_pose_owner(self):
        from identity import associate_pose
        from unittest.mock import Mock
        people={1:dict(box=(0,0,50,100)),2:dict(box=(100,0,150,130))}
        points=np.zeros((2,17,3))
        points[:,15,:]=[(25,96,.95),(125,125,.95)]
        model=Mock()
        res=Mock()
        res.boxes.xyxy.cpu.return_value.numpy.return_value=np.array([p["box"] for p in people.values()])
        res.keypoints.data.cpu.return_value.numpy.return_value=points
        model.predict.return_value=[res]
        associate_pose(None,people,model)
        self.assertAlmostEqual(people[1]["ankle"],100)
        self.assertAlmostEqual(people[2]["ankle"],130.2)

    def test_rts_bounds(self):
        from recovery import bridge
        def run(start,strong=True):
            gate=make_gate()
            obs=[(i/30,i,(20,i-20,80,i+80),True,False,None)
                 for i in [8,9,10,start,start+1,start+2]]
            bridge(gate,obs,strong)
            return gate.result
        self.assertIsNone(run(30,False))
        self.assertIsNone(run(42))
        self.assertAlmostEqual(run(30)["mat_time"],20/30)

    def test_texture(self):
        from recovery import flow_match
        f=np.zeros((150,180),np.uint8)
        f[22:130,30:92]=np.random.default_rng(1).integers(0,255,(108,62),dtype=np.uint8)
        frames=[np.roll(f,2*i,axis=1) for i in range(8)]
        self.assertTrue(flow_match(frames,(30,22,92,130),(44,22,106,130)))
        self.assertFalse(flow_match(frames,(100,22,162,130),(44,22,106,130)))

    def test_no_number_link(self):
        from cross_station import compare
        from datetime import datetime,timedelta
        def row(i,station):
            v=np.eye(10)[i]
            return dict(event_id=f"{station}_{i}",original_bib=f"#{10000+i}",
                candidates=set(),support={},clean_frames={1,2},profiles=[np.stack([v]*3)],
                embeddings=[v.tolist()]*2,measured=True,duplicate_of_event="",identity_source="observed",
                time=datetime(2026,1,1)+timedelta(seconds=station*900+i),reference_time=datetime(2026,1,1)+timedelta(seconds=station*900+i))
        a,b=[[row(i,k) for i in range(7)] for k in (1,2)]
        a[-1].update(original_bib="",measured=False)
        def accepted():
            return [p for p in compare(a,b,True) if p["a"] is a[-1] and p["status"]=="accepted"]
        self.assertEqual(accepted()[0]["evidence"],"osnet_clothing_clock")
        b.append(dict(b[-1],event_id="rival",original_bib="#12345"))
        self.assertFalse(accepted())

    def test_local_recovery(self):
        from cross_station import recover_station
        h=np.ones((3,15))/15
        def row(start):
            obs=[(i/30,i,(20,i,80,i+100),True,False,None) for i in range(start,start+6)]
            return dict(event_id=str(start),source_file="clip",station="P1",segment=dict(first=obs,last=obs),
                recovery=dict(line=(0,100,200,100),bounds=(0,200),direction="down",fps=30),
                embeddings=[[1.,0.]]*2,profiles=[h],candidates=set(),identity_source="unknown",
                measured=True,resolved_bib="",duplicate_of_event="",linked_events="",first_mat_time_sec="0.01")
        prev=row(1)
        target=row(14)
        target.update(measured=False,resolved_bib="#20111",identity_source="cross_station_backfill",linked_events="P2")
        recover_station([prev,target,row(2)])
        self.assertEqual(prev["resolved_bib"],"")
        recover_station([prev,target])
        self.assertEqual(prev["resolved_bib"],"#20111")
        self.assertEqual(prev["first_mat_time_sec"],"0.01")
        self.assertFalse(target["measured"])

    def test_two_station_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            cfg={"race":{"clock_aligned":True},"stations":[]}
            for station,clock in [("P1","060000"),("P2","061000")]:
                clip=f"sim_{station}_20261025_{clock}.mp4"
                cfg["stations"].append(dict(id=station,videos=[dict(path=clip)]))
                folder=root/station/Path(clip).stem
                folder.mkdir(parents=True)
                rows=[]
                tracks={}
                for k in range(8 if station=="P1" else 7):
                    i=min(k,6)
                    unknown=station=="P1" and i==6
                    measured=k!=7
                    identifier=f"P{k}"
                    vec=np.eye(10)[i].tolist()
                    h=[vec]*3
                    base=7 if k==7 else 6.6
                    obs=[(base+j/30,j,(20,base*30+j-100,80,base*30+j),True,False,None) for j in range(6)]
                    tracks[identifier]=dict(embeddings=[vec,vec],first=obs,last=obs)
                    rows.append(dict(runner_track_id=identifier,source_file=clip,
                        first_mat_time_sec=str(i+.6) if measured else "",nearest_sec=str(base),
                        timing_grade="A" if measured else "D",bib_number="" if unknown else f"#{10000+i}",
                        all_bib_candidates="",outfit_descriptors=json.dumps([{"frame":1,"histogram":h}])))
                archive=dict(line=[0,200,200,200],bounds=[0,200],direction="down",fps=30,tracks=tracks)
                (folder/"recovery.json").write_text(json.dumps(archive))
                csv_write(folder/"sim_passage_events.csv",rows,list(rows[0]))
            reconcile(cfg,root)
            with (root/"race_results.csv").open(encoding="utf-8-sig") as stream:
                results=list(csv.DictReader(stream))
            self.assertEqual(len(results),14)
            # Two indistinguishable P1 sightings compete for a single P2 bib.
            self.assertFalse(results[6]["resolved_bib"])
            path=next((root/"P1").rglob("recovery.json"))
            data=json.loads(path.read_text())
            data["tracks"]["P6"]["embeddings"]=[np.eye(10)[9].tolist()]*2
            path.write_text(json.dumps(data))
            reconcile(cfg,root)
            with (root/"race_results.csv").open(encoding="utf-8-sig") as stream:
                results=list(csv.DictReader(stream))
            self.assertFalse(results[6]["resolved_bib"])
            self.assertEqual(len(results),14)

            # Distinct colour evidence resolves P2 to the later fragment.
            data["tracks"]["P6"]["embeddings"]=data["tracks"]["P7"]["embeddings"]
            path.write_text(json.dumps(data))
            events=next((root/"P1").rglob("*_passage_events.csv"))
            with events.open(encoding="utf-8-sig") as stream:
                rows=list(csv.DictReader(stream))
            vec=(.95*np.eye(10)[6]+.05*np.eye(10)[9]).tolist()
            rows[6]["outfit_descriptors"]=json.dumps([{"frame":1,"histogram":[vec]*3}])
            csv_write(events,rows,list(rows[0]))
            reconcile(cfg,root)
            with (root/"race_results.csv").open(encoding="utf-8-sig") as stream:
                results=list(csv.DictReader(stream))
            self.assertEqual(len(results),14)
            self.assertEqual(results[6]["resolved_bib"],"#10006")
            self.assertTrue(results[6]["recovery_source"].endswith(":P7"))
            self.assertEqual(results[6]["first_mat_time_sec"],"6.6")

    def test_cross_station(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            cfg={"race":{"clock_aligned":True},"stations":[]}
            for station,clock in [("P1","060000"),("P2","061000")]:
                name=f"sample_{station}_20261025_{clock}.mp4"
                cfg["stations"].append(dict(id=station,videos=[dict(path=name)]))
                folder=root/station/Path(name).stem
                folder.mkdir(parents=True)
                rows=[]
                for n in range(7):
                    missing=station=="P1" and n==6
                    bib="#"+str(10000+n)
                    h=np.eye(15)[n].tolist()
                    rows.append(dict(runner_track_id="P"+str(n),source_file=name,
                        first_mat_time_sec="" if missing else str(n+1),nearest_sec=str(n+1),
                        timing_grade="C" if missing else "A",estimate_sec="6.1" if missing else "",
                        bib_number="" if missing else bib,all_bib_candidates=bib,
                        outfit_descriptors=json.dumps([{"frame":f,"histogram":[h,h,h]} for f in (1,9)])))
                csv_write(folder/"sample_passage_events.csv",rows,list(rows[0]))
                (folder/"sample_vote_groups.jsonl").write_text(json.dumps(dict(track_id="P6",groups={"1":["10006",.8]})))
            for enabled in [True,False]:
                cfg["race"]["clock_aligned"]=enabled
                reconcile(cfg,root)
                with (root/"race_results.csv").open(encoding="utf-8-sig") as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))),13)
                with (root/"passage_events.csv").open(encoding="utf-8-sig") as stream:
                    row=next(r for r in csv.DictReader(stream) if r["timing_grade"]=="C")
                    self.assertEqual(row["resolved_bib"],"#10006" if enabled else "")
                    self.assertEqual(row["absolute_time"],"")
                    self.assertEqual(row["result_status"],"unmeasured")


if __name__=="__main__":
    unittest.main()
