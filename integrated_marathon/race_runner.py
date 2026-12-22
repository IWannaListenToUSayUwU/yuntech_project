"""Prepare all camera gates before running a race, locally or on Modal."""
import argparse
from clip_clock import recording_start
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import zipfile
import xml.etree.ElementTree as ET


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def roster_to_csv(source, destination):
    """Extract only the four fields used by the tracker from the original roster."""
    fields = {"號碼布": "bib", "姓名": "name", "賽種名稱": "race", "分組名稱": "division"}
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    rows = []
    if source.suffix.lower() == ".csv":
        with source.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
    else:
        with zipfile.ZipFile(source) as book:
            strings = []
            if "xl/sharedStrings.xml" in book.namelist():
                strings = ["".join(t.text or "" for t in item.findall(".//m:t", ns))
                           for item in ET.fromstring(book.read("xl/sharedStrings.xml")).findall("m:si", ns)]
            for sheet in sorted(name for name in book.namelist() if name.startswith("xl/worksheets/sheet") and name.endswith(".xml")):
                columns = None
                for row in ET.fromstring(book.read(sheet)).findall(".//m:row", ns):
                    values = {}
                    for cell in row.findall("m:c", ns):
                        column = "".join(c for c in cell.attrib["r"] if c.isalpha())
                        value = cell.find("m:v", ns)
                        text = value.text or "" if value is not None else ""
                        if cell.attrib.get("t") == "s" and text:
                            text = strings[int(text)]
                        elif cell.attrib.get("t") == "inlineStr":
                            text = "".join(t.text or "" for t in cell.findall(".//m:t", ns))
                        values[column] = text.strip()
                    if columns is None:
                        if set(fields).issubset(values.values()):
                            columns = {column: fields[value] for column, value in values.items() if value in fields}
                        continue
                    item = {field: values.get(column, "") for column, field in columns.items()}
                    if item.get("bib"):
                        rows.append(item)
    normalized = {}
    for row in rows:
        bib = str(row["bib"]).strip().lstrip("#")
        if bib.endswith(".0"):
            bib = bib[:-2]
        if not bib.isdigit():
            raise ValueError(f"Invalid bib: {bib}")
        result = {key: str(row.get(key, "")).strip() for key in fields.values()}
        result["bib"] = bib
        if bib in normalized and normalized[bib] != result:
            raise ValueError(f"Conflicting roster rows for bib {bib}")
        normalized[bib] = result
    if not normalized:
        raise ValueError("Roster has no entries or recognized headings")
    with destination.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(fields.values()))
        writer.writeheader()
        writer.writerows(normalized.values())
    return len(normalized)


def choose_gate(video, station_id=""):
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_index = 0
    points = []
    name = f"{station_id} Gate - select two endpoints, then SAVE"
    import numpy as np
    action = []
    try:
        cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
        def click(event, x, y, *_):
            if event != cv2.EVENT_LBUTTONDOWN:
                return
            if y < 48:
                if x < 150:
                    action.append(13)
                elif x < 300:
                    action.append(ord("r"))
                return
            if len(points) == 3:
                points.pop()
            points.append((x,y-48))
        cv2.setMouseCallback(name, click)
        loaded = None
        while True:
            if loaded != frame_index:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, original = cap.read()
                if not ok:
                    raise ValueError("Unable to read calibration frame")
                h,w = original.shape[:2]
                scale = min(1., 1080/w, 545/h)
                base = cv2.resize(original, (round(w*scale),round(h*scale)))
                loaded = frame_index
            frame = base.copy()
            fh,fw = frame.shape[:2]
            valid = False
            status = f"Click endpoint {len(points)+1} of 2"
            for pt in points:
                cv2.circle(frame,pt,5,(0,0,255),-1)
            if len(points)>=2:
                a,b = points[:2]
                cv2.line(frame,a,b,(0,0,255),2)
                status = "Line too vertical or short - RESET"
                if abs(b[0]-a[0]) >= .02*fw:
                    x,y = points[2] if len(points)==3 else ((a[0]+b[0])/2,(a[1]+b[1])/2-.1*fh)
                    side = y-a[1]-(b[1]-a[1])*(x-a[0])/(b[0]-a[0])
                    valid = abs(side)>=.015*fh
                    direction = "down" if side < 0 else "up"
                    status = ("Direction "+direction.upper()+" | SAVE or click approach side") if valid else "Click farther from line on approach side"
                    if valid:
                        mx,my = (a[0]+b[0])//2,(a[1]+b[1])//2
                        d = 30 if side<0 else -30
                        cv2.arrowedLine(frame,(mx,my-d),(mx,my+d),(0,255,255),3)
            bar = np.full((48,fw,3),32,dtype=np.uint8)
            cv2.rectangle(bar,(0,0),(148,47),(40,140,30) if valid else (70,70,70),-1)
            for x0,label in [(8,"SAVE / Enter"),(165,"RESET / R"),(300,status)]:
                cv2.putText(bar,label,(x0,31),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
            cv2.imshow(name,np.vstack((bar,frame)))
            key=cv2.waitKeyEx(35)
            if action:
                key=action.pop(0)
            if key in (ord("q"),27) or cv2.getWindowProperty(name,cv2.WND_PROP_VISIBLE)<1:
                raise KeyboardInterrupt("Calibration canceled")
            if key in (ord("r"),ord("R")):
                points.clear()
            if key in (ord("n"),ord("b")):
                points.clear()
                frame_index=min(total-1,max(0,frame_index+round(fps)*(1 if key==ord("n") else -1)))
            if key in (10,13,32) and valid:
                camera={"line":[a[0]/fw,a[1]/fh,b[0]/fw,b[1]/fh],"direction":direction,
                        "confirmed":True,"reference_frame":frame_index}
                if len(points)==3:
                    camera["upstream"]=[points[2][0]/fw,points[2][1]/fh]
                print("Saved gate",camera,flush=True)
                return camera
    finally:
        cap.release()
        cv2.destroyAllWindows()


def load_config(path):
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    if not config.get("stations") or len({s["id"].upper() for s in config["stations"]}) != len(config["stations"]):
        raise ValueError("Unique station ids required")
    for station in config["stations"]:
        if not re.fullmatch(r"[A-Za-z0-9_-]+",station["id"]):
            raise ValueError("Station ID must contain only letters, digits, underscores or hyphens")
        if not station["videos"]:
            raise ValueError(f"Station {station['id']} has no videos")
        for v in station["videos"]:
            if v.get("start_time") and datetime.fromisoformat(v["start_time"]).tzinfo:
                raise ValueError(f"start_time must be local time without a time zone: {v['path']}")
        if len({Path(v["path"]).stem for v in station["videos"]})!=len(station["videos"]):
            raise ValueError(f"Duplicate video names at {station['id']}")
    return config


def resolve(path, root):
    path = Path(path)
    return path if path.is_absolute() else root / path


def calibrated(station):
    """A station is ready when its gate and every per-video gate override are confirmed."""
    if any("camera" in v and not calibrated({"camera":v["camera"]}) for v in station.get("videos",[])):
        return False
    cam=station.get("camera") or {}
    if not isinstance(cam,dict) or not (cam.get("confirmed") is True or cam.get("upstream")):
        return False
    line=cam.get("line")
    return (cam.get("direction") in ("up","down") and isinstance(line,(list,tuple))
            and len(line)==4 and all(type(v) in (float,int) and 0<=v<=1 for v in line)
            and abs(line[2]-line[0])>=.02)


def prepare(config_path,root,redraw=""):
    config=load_config(config_path)
    ids={s["id"].upper() for s in config["stations"]}
    requested={v.strip().upper() for v in redraw.split(",") if v.strip()}
    if requested=={"ALL"}:
        requested=ids
    if requested-ids:
        raise ValueError(f"Unknown station(s): {sorted(requested-ids)}")
    for station in config["stations"]:
        sid=station["id"]
        if calibrated(station) and sid.upper() not in requested:
            print("Using saved gate",sid,flush=True)
            continue
        print("Calibrating",sid,flush=True)
        station["camera"]=choose_gate(resolve(station["videos"][0]["path"],root),sid)
        if not calibrated(station):
            raise ValueError(f"Gate not confirmed for {sid}")
        temp=config_path.with_suffix(".json.tmp")
        temp.write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf-8")
        temp.replace(config_path)
    return config


def parallelism(config,cloud):
    workers=config["global"].get("gpu_workers",2) if cloud else 1
    if type(workers) is not int or workers<1:
        raise ValueError("gpu_workers must be a positive integer")
    return workers


def dispatch(jobs,workers,process,progress,save_progress,on_clip_complete,retry=True):
    """Run every clip; one that fails does not stop the others and is tried once more at the end."""
    # Only the coordinator writes progress and commits the shared volume.
    from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
    queue=iter(jobs)
    active={}
    again=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            while len(active)<workers:
                job=next(queue,None)
                if job is None:
                    break
                label=job[0]["id"]+"/"+job[2].name
                active[pool.submit(process,*job)]=(label,job)
                progress["running"].append(label)
                print("Started",label,flush=True)
            save_progress()
            if not active:
                break
            done,_=wait(active,return_when=FIRST_COMPLETED)
            for future in done:
                label,job=active.pop(future)
                progress["running"].remove(label)
                try:
                    future.result()
                except Exception as exc:
                    progress["failed"][label]=str(exc)
                    again.append(job)
                    print("Failed",label,exc,flush=True)
                else:
                    progress["completed"].append(label)
                    print("Completed",label,len(progress["completed"]),"/",len(jobs),flush=True)
            save_progress()
            if on_clip_complete is not None:
                try:
                    on_clip_complete()
                except Exception as exc:        # the next clip commits again; losing the whole race over one commit is worse
                    print("Could not save progress to the volume yet:",exc,flush=True)
    if progress["failed"] and retry:
        print("Trying again:",list(progress["failed"]),flush=True)
        progress["failed"]={}
        return dispatch(again,min(workers,len(again)),process,progress,save_progress,on_clip_complete,retry=False)
    if progress["failed"]:
        raise RuntimeError(f"Batch stopped before reconciliation: {progress['failed']}")


def finish(config, output):
    """CPU-only post-processing after every clip: reader fusion, then cross-station reconciliation."""
    from reader_fusion import fuse
    fuse(config, output, output/"bib_roster.csv")
    from cross_station import reconcile
    reconcile(config, output)


def bundle(output, readers=32):
    """Pack tables and evidence pictures into diagnostics.zip, without the roster.

    A race leaves tens of thousands of small pictures; on a network volume each one costs a round trip, so many are
    read at once. Pictures are already compressed and are stored as they are."""
    from concurrent.futures import ThreadPoolExecutor
    from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
    target=output/"diagnostics.zip"
    items=[p for p in sorted(output.rglob("*")) if p.name not in ("bib_roster.csv",target.name) and (
           p.suffix in {".csv",".jpg",".json"} or p.name in ("gate_final.jsonl","profile.out")
           or p.name.endswith(("_vote_groups.jsonl","_reader.jsonl","_reads.jsonl"))) and p.is_file()]
    target.unlink(missing_ok=True)
    with ZipFile(target,"x") as package,ThreadPoolExecutor(readers) as pool:
        for first in range(0,len(items),256):          # a few hundred files in memory at a time
            group=items[first:first+256]
            for item,data in zip(group,pool.map(Path.read_bytes,group)):
                package.writestr(item.relative_to(output).as_posix(),data,ZIP_STORED if item.suffix==".jpg" else ZIP_DEFLATED)
    return len(items)


def run(config, root, output, start=0., duration=0., cloud=False, roster_bytes=None, on_clip_complete=None, resume=False,
        post=True):
    import cv2

    root=root.resolve()
    output=output.resolve()
    if start<0 or duration<0:
        raise ValueError("Start and duration must be nonnegative")
    # Validate every station before any model is loaded or video is processed.
    if not config.get("stations") or not all(calibrated(st) for st in config["stations"]):
        raise ValueError("Complete calibration for all stations first")
    workers=parallelism(config,cloud)
    jobs = []
    for station in config["stations"]:
        for clip in station["videos"]:
            # A camera that moved mid-race keeps its station id but uses its own gate.
            camera = clip.get("camera") or station.get("camera")
            if not camera or len(camera.get("line", [])) != 4 or camera.get("direction") not in ("up", "down"):
                raise ValueError(f"Station {station['id']} requires calibration first")
            x1,y1,x2,y2 = camera["line"]
            if not all(0<=v<=1 for v in (x1,y1,x2,y2)) or abs(x2-x1)<.02:
                raise ValueError(f"Invalid normalized gate for {station['id']}")
            path = (root/"videos"/Path(clip["path"]).name) if cloud else resolve(clip["path"],root)
            started = recording_start(path,clip.get("start_time"))
            if started:
                clip["start_time"] = started.isoformat()
            cap = cv2.VideoCapture(str(path))
            w,h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            if w<=0 or h<=0:
                raise ValueError(f"Cannot read video {path}")
            jobs.append((station,clip,path,(x1*w,y1*h,x2*w,y2*h),camera["direction"]))
    limits={"start":start,"duration":duration}
    if resume:
        # A mistyped name must not start the whole race again, and a short trial is not a finished race.
        if not (output/"race_settings.json").is_file():
            raise ValueError(f"Nothing to resume at {output}")
        before=json.loads((output/"race_settings.json").read_text(encoding="utf-8")).get("run_limits",limits)
        if before!=limits:
            raise ValueError(f"The earlier run used {before}, not {limits}")
    config["run_limits"]=limits
    def finished(job):
        folder=output/job[0]["id"]/job[2].stem
        return resume and any(folder.glob("*_timing.csv")) and any(folder.glob("*_meta.json"))
    if resume:
        # Re-run only clips without complete output; a failed clip's partial folder is cleared first.
        import shutil
        for job in jobs:
            folder=output/job[0]["id"]/job[2].stem
            if folder.exists() and not finished(job):
                shutil.rmtree(folder)
        done=[j for j in jobs if finished(j)]
        jobs=[j for j in jobs if not finished(j)]
        print("Resuming:",len(done),"clips already finished,",len(jobs),"to run",flush=True)
    output.mkdir(parents=True,exist_ok=resume)
    (output/"race_settings.json").write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding="utf-8")
    progress={"total":len(jobs),"completed":[],"running":[],"failed":{},"gpu_workers":workers}
    if resume and (output/"progress.json").is_file():
        progress["completed"]=[j[0]["id"]+"/"+j[2].name for j in done]
        progress["total"]+=len(done)
    def save_progress():
        target=output/"progress.json"
        temporary=target.with_suffix(".tmp")
        temporary.write_text(json.dumps(progress,ensure_ascii=False,indent=2),encoding="utf-8")
        temporary.replace(target)
    save_progress()
    roster = output/"bib_roster.csv"
    if roster_bytes is not None:
        roster.write_bytes(roster_bytes)
    else:
        roster_to_csv(resolve(config["race"]["roster"],root),roster)
    settings = config["global"]
    env = os.environ.copy()
    env["MARATHON_ROSTER"] = str(roster)
    if cloud:
        env["OMP_NUM_THREADS"]=str(max(1,4//workers))
        env["OPENBLAS_NUM_THREADS"]="1"
    def process(station,clip,path,line,direction):
        folder = output/station["id"]/path.stem
        if folder.exists():          # left by a failed first try
            import shutil
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        child_env=env.copy()
        child_env["YOLO_CONFIG_DIR"]=str(folder/".yolo")
        child_env["MPLCONFIGDIR"]=str(folder/".mpl")
        model_dir = root/"models" if cloud else root
        for variable,filename in (("MARATHON_RESCUE_MODEL","yolo11m.pt"),("MARATHON_OSNET","osnet_x0_25_msmt17.onnx")):
            if (model_dir/filename).is_file():
                child_env.setdefault(variable,str((model_dir/filename).resolve()))
        child_env["MARATHON_BATCH_ROI"]=str(settings.get("batch_roi",0))
        child_env["MARATHON_HALF"]="1" if settings.get("half") else "0"
        if settings.get("reader"):
            child_env["MARATHON_READER"]=str(model_dir/settings["reader"])
        models = [model_dir/settings[k] for k in ("bib_model","person_model","tracker_config")]
        pose = str(model_dir/settings.get("pose_model","yolo11n-pose.pt"))
        if settings.get("profile"):
            child_env["MARATHON_PROFILE"]=str(folder/"profile.out")
        command = [sys.executable,str(HERE/"tracker.py"),"--input",str(path),"--station",station["id"],
                   "--model",str(models[0]),"--person-model",str(models[1]),"--tracker-config",str(models[2]),
                   "--pose-model",pose,"--timing-line",",".join(map(str,line)),"--timing-x-bounds",f"{min(line[0],line[2])},{max(line[0],line[2])}",
                   "--crossing-direction",direction,"--start",str(start),"--duration",str(duration),
                   "--step",str(settings.get("step",3)),"--imgsz",str(settings.get("imgsz",960)),"--output-dir",str(folder)]
        command.extend(["--person-step",str(settings.get("person_step",1)),
                        "--person-imgsz",str(settings.get("person_imgsz",1280))])
        save_video=settings.get("save_video",True)
        if not save_video:
            command.append("--no-video")
        child_env["MARATHON_CLIP_START"] = clip.get("start_time") or ""
        # A hung clip would otherwise keep the GPU billing until the function limit.
        subprocess.run(command,env=child_env,cwd=folder,check=True,timeout=settings.get("clip_timeout_sec",3600) if cloud else None)
        if not list(folder.glob("*_timing.csv")) or (save_video and not list(folder.glob("*_review_panel.mp4"))):
            raise RuntimeError(f"Missing output for {path}")
    if jobs:
        dispatch(jobs,min(workers,len(jobs)),process,progress,save_progress,on_clip_complete)
    if post:
        finish(config,output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","run","reconcile","roster"))
    parser.add_argument("--config",type=Path,default=HERE/"race_config.json")
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--output",type=Path,required=False)
    parser.add_argument("--start",type=float,default=0.)
    parser.add_argument("--duration",type=float,default=0.)
    parser.add_argument("--redraw",default="",help="Comma-separated stations or all")
    args=parser.parse_args()
    if args.action=="prepare":
        prepare(args.config,args.root,args.redraw)
        return
    if args.output is None:
        parser.error("--output required")
    config=load_config(args.config)
    if args.action=="roster":
        print(roster_to_csv(resolve(config["race"]["roster"],args.root),args.output))
    elif args.action=="run":
        config=prepare(args.config,args.root,args.redraw)
        run(config,args.root,args.output,args.start,args.duration)
    else:
        roster=args.output/"bib_roster.csv"
        if not roster.is_file():       # downloaded diagnostics leave the roster out
            roster_to_csv(resolve(config["race"]["roster"],args.root),roster)
        finish(config,args.output)


if __name__=="__main__":
    main()
