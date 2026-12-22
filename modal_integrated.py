"""Run a fully calibrated race on the tested Modal Blackwell environment."""
from pathlib import Path
import modal


ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/"integrated_marathon"
app=modal.App("marathon-integrated-blackwell")
volume=modal.Volume.from_name("marathon-data",create_if_missing=True)
# Official Ultralytics weights fetched by "--action setup" (only the ones the config names).
# Checksums match the Ultralytics/YOLO11 copies on Hugging Face.
WEIGHTS_URL="https://github.com/ultralytics/assets/releases/download/v8.3.0/"
WEIGHTS={"yolo11n.pt":"0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
         "yolo11s.pt":"85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5",
         "yolo11m.pt":"d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95",
         "yolo11l.pt":"9ebd0e09d59811db4b1d61e2bc6730649608b1ac47f8dd01e2da6bca7c20023f",
         "yolo11x.pt":"7bc158aa95c0ebfdd87f70f01653c1131b93e92522dbe15c228bcd742e773a24",
         "yolo11n-pose.pt":"869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0"}
image=(
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0", "ffmpeg", "fonts-noto-cjk")
    .pip_install("torch==2.8.0", "torchvision==0.23.0",index_url="https://download.pytorch.org/whl/cu129")
    .pip_install("paddlepaddle-gpu==3.2.1",index_url="https://www.paddlepaddle.org.cn/packages/stable/cu129/",extra_index_url="https://pypi.org/simple")
    .pip_install_from_requirements(str(ROOT/"requirements-cloud.txt"))
    .run_commands("python -c \"import urllib.request as u,hashlib,pathlib; "
                  "b=u.urlopen('https://huggingface.co/anriha/osnet_x0_25_msmt17/resolve/main/osnet_x0_25_msmt17.onnx',timeout=90).read(); "
                  "assert hashlib.sha256(b).hexdigest()=='e78604f4ccda49b8f41cd0f8f7303800ce75d2361895ebb0729513c1bf53d277'; "
                  "pathlib.Path('/opt/osnet.onnx').write_bytes(b)\"")
    .run_commands('python -c "from urllib.request import urlretrieve; '
                  "urlretrieve('https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt',"
                  "'/opt/yolo11m.pt')\"")
    .env({"MARATHON_OSNET":"/opt/osnet.onnx","MARATHON_RESCUE_MODEL":"/opt/yolo11m.pt"})
    .add_local_dir(SOURCE,"/integrated",ignore=["__pycache__","*.pyc","race_config.json"])
)


@app.function(image=image,gpu="RTX-PRO-6000",max_containers=1,volumes={"/data":volume},cpu=4,memory=16384,timeout=4*60*60,
              scaledown_window=2)
def execute(config,start,duration,roster_bytes,name):
    """Process every clip on one GPU. Called again with the same name (restart or --resume), it continues where it stopped."""
    import os
    import subprocess
    import sys
    import resource

    os.environ["PADDLE_PDX_CACHE_HOME"]="/data/paddlex-cache"
    os.environ["PYTHONUNBUFFERED"]="1"
    os.environ["OMP_NUM_THREADS"]="1"
    sys.path.insert(0,"/integrated")
    from race_runner import run
    subprocess.run([sys.executable,"-c","import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"],check=True)
    subprocess.run([sys.executable,"-c","import paddle; assert paddle.device.is_compiled_with_cuda(); paddle.set_device('gpu:0'); print(paddle.device.get_device())"],check=True)
    volume.reload()
    output=Path("/data/results")/name
    # Sample GPU load every 2 s so each run reports how busy the card really was.
    usage=Path("/tmp/gpu_usage.csv")
    monitor=subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,utilization.gpu,memory.used,power.draw",
                              "--format=csv,noheader","-l","2"],stdout=usage.open("w"))
    try:
        # Clips only: the CPU-bound fusion and reconciliation run in postprocess, so the GPU is released first.
        run(config,Path("/data"),output,start,duration,cloud=True,roster_bytes=roster_bytes,on_clip_complete=volume.commit,
            resume=(output/"progress.json").is_file(),post=False)
        monitor.terminate()
        import shutil
        shutil.copy(usage,output/"gpu_usage.csv")
    finally:
        monitor.terminate()
        volume.commit()
    used=resource.getrusage(resource.RUSAGE_CHILDREN)
    print("CPU seconds used by the clips:",round(used.ru_utime+used.ru_stime),"| largest process MB:",used.ru_maxrss//1024)
    print("Clips done:",output.relative_to("/data"))
    return output.name


@app.function(image=image,volumes={"/data":volume},cpu=2,memory=8192,timeout=6*60*60)
def postprocess(config,name):
    """Reader fusion, cross-station reconciliation and the diagnostics bundle on CPU only (no GPU billed)."""
    import sys
    from zipfile import ZipFile, ZIP_DEFLATED
    sys.path.insert(0,"/integrated")
    from race_runner import finish
    volume.reload()
    output=Path("/data/results")/name
    import json
    # The GPU run filled in each clip's recording start; use the settings it saved, not the local copy.
    saved=output/"race_settings.json"
    if saved.is_file():
        config=json.loads(saved.read_text(encoding="utf-8"))
    try:
        finish(config,output)
        # A single download keeps the CSV-relative paths intact without copying video.
        (output/"diagnostics.zip").unlink(missing_ok=True)
        with ZipFile(output/"diagnostics.zip","x",ZIP_DEFLATED) as bundle:
            for item in output.rglob("*"):
                if item.is_file() and item.name!="bib_roster.csv" and (
                        item.suffix in {".csv",".jpg",".json"} or item.name in ("gate_final.jsonl","profile.out")
                        or item.name.endswith(("_vote_groups.jsonl","_reader.jsonl","_reads.jsonl"))):
                    bundle.write(item,item.relative_to(output).as_posix())
    finally:
        volume.commit()
    print("Results:",output.relative_to("/data"))
    return name


@app.function(image=modal.Image.debian_slim(python_version="3.12"),cpu=.125,memory=256,timeout=12*60*60)
def race(config,start,duration,roster_bytes,name,cpu,memory):
    """Run both stages from the cloud, so --detach survives a lost connection and the GPU is released in between."""
    execute.with_options(cpu=cpu,memory=memory).remote(config,start,duration,roster_bytes,name)
    return postprocess.remote(config,name)


@app.function(image=image,volumes={"/data":volume},timeout=600)
def fetch_weights(names=("yolo11n.pt","yolo11n-pose.pt")):
    """Download the named official person and pose weights into the volume (no GPU)."""
    import hashlib
    from urllib.request import urlopen
    folder=Path("/data/models")
    folder.mkdir(parents=True,exist_ok=True)
    for name in names:
        digest=WEIGHTS[name]
        target=folder/name
        if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest()!=digest:
            data=urlopen(WEIGHTS_URL+name,timeout=90).read()
            if hashlib.sha256(data).hexdigest()!=digest:
                raise RuntimeError("Unexpected checksum: "+name)
            target.write_bytes(data)
        print("Ready",name,flush=True)
    volume.commit()


TORCH_CHECK="""
import sys
sys.path.insert(0,"/integrated")
import cv2,numpy as np,torch
print("cv2",cv2.__version__,"torch",torch.__version__,torch.cuda.get_device_name(0))
print("conv",torch.nn.Conv2d(3,8,3).cuda()(torch.zeros(1,3,64,64).cuda()).shape)
from ultralytics import YOLO
for path in sys.argv[1:]:
    YOLO(path).predict(np.zeros((720,1280,3),np.uint8),device=0,verbose=False)
    print("model",path)
from recovery import Encoder
encoder=Encoder()
assert "CUDAExecutionProvider" in encoder.model.get_providers(),"OSNet is not on the GPU"
encoder.model.run(None,{encoder.input.name:np.zeros((encoder.batch,3,256,128),np.float32)})
from PIL import ImageFont
ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",16)
"""
OCR_CHECK="""
import sys
sys.path.insert(0,"/integrated")
sys.modules["torch"]=None
import cv2,numpy as np,paddle
from paddleocr import PaddleOCR
paddle.set_device("gpu:0")
image=np.full((120,360,3),255,np.uint8)
cv2.putText(image,"12345",(20,85),cv2.FONT_HERSHEY_SIMPLEX,2.5,(0,0,0),6)
engine=PaddleOCR(device="gpu:0",use_doc_orientation_classify=False,use_doc_unwarping=False,use_textline_orientation=False,lang="en")
texts=[t for r in engine.predict(image) for t in r["rec_texts"]]
print("paddle",paddle.__version__,paddle.device.get_device(),"OCR",texts)
assert "12345" in texts,"PaddleOCR could not read the test image"
"""


@app.function(image=image,gpu="RTX-PRO-6000",max_containers=1,volumes={"/data":volume},cpu=4,memory=16384,timeout=20*60,scaledown_window=2)
def check_environment(models,videos):
    """Exercise every GPU library once; also caches the OCR models before parallel clips."""
    import os
    import subprocess
    import sys
    import cv2
    os.environ["PADDLE_PDX_CACHE_HOME"]="/data/paddlex-cache"
    os.environ["PYTHONUNBUFFERED"]="1"
    paths=["/data/models/"+m for m in models]+[os.environ["MARATHON_RESCUE_MODEL"]]
    failed=[]
    try:
        for name,code,args in (("torch/ultralytics/onnxruntime",TORCH_CHECK,paths),("paddleocr",OCR_CHECK,[])):
            if subprocess.run([sys.executable,"-c",code,*args]).returncode:
                failed.append(name)
        for video in videos:
            cap=cv2.VideoCapture("/data/videos/"+video)
            ok,_=cap.read()
            print("video",video,"OK" if ok else "UNREADABLE",flush=True)
            cap.release()
            if not ok:
                failed.append(video)
    finally:
        volume.commit()
    if failed:
        raise RuntimeError(f"Environment check failed: {failed}")
    print("Environment check passed")


def volume_sizes(folder):
    try:
        return {Path(e.path).name:e.size for e in volume.listdir(folder)}
    except (modal.exception.NotFoundError,FileNotFoundError):
        return {}


def cloud_files(settings):
    """Model and video file names the race needs inside the volume."""
    g=settings["global"]
    models=[g["bib_model"],g["person_model"],g.get("pose_model","yolo11n-pose.pt")]
    names=[Path(v["path"]).name for s in settings["stations"] for v in s["videos"]]
    if len(set(names))!=len(names):
        raise ValueError("Video file names must be unique across stations on Modal")
    return models,g["tracker_config"],names


def setup_volume(settings,bib_model,resolve,reader_dir=""):
    """Upload private files missing from the volume; never overwrite a different file."""
    models,tracker,_=cloud_files(settings)
    uploads=[(ROOT/tracker,"/models",tracker)]
    if bib_model:
        uploads.append((Path(bib_model),"/models",models[0]))
    reader=settings["global"].get("reader")
    if reader_dir and not reader:
        raise ValueError("--reader-dir needs global.reader in the config")
    if reader and reader_dir:
        import json
        needed=json.loads((Path(reader_dir)/"reader.json").read_text(encoding="utf-8")).get("files",{})
        absent=[n for n in needed if not (Path(reader_dir)/n).is_file()]
        if absent:
            raise FileNotFoundError(f"Reader weights missing in {reader_dir}: {absent}")
        uploads.extend((f,f"/models/{reader}",f.name) for f in sorted(Path(reader_dir).iterdir())
                       if f.suffix in (".pt",".json"))
    uploads.extend((resolve(v["path"],ROOT),"/videos",Path(v["path"]).name)
                   for s in settings["stations"] for v in s["videos"])
    sizes={folder:volume_sizes(folder) for folder in {u[1] for u in uploads}}
    pending=[]
    for source,folder,name in uploads:
        existing=sizes[folder].get(name)
        if not source.is_file():
            if existing is None:
                raise FileNotFoundError(source)
        elif existing is None:
            pending.append((source,f"{folder}/{name}"))
        elif existing!=source.stat().st_size:
            raise ValueError(f"{folder}/{name} on the volume differs from {source}")
    if pending:
        with volume.batch_upload() as batch:
            for source,target in pending:
                print("Uploading",target)
                batch.put_file(str(source),target)
    fetch_weights.remote([n for n in models[1:] if n in WEIGHTS])


def require_files(settings):
    """Stop before a GPU is started when the volume is incomplete."""
    models,tracker,videos=cloud_files(settings)
    available={folder:volume_sizes(folder) for folder in ("/models","/videos")}
    missing=[f"/models/{n}" for n in (*models,tracker) if n not in available["/models"]]
    reader=settings["global"].get("reader")
    if reader and "reader.json" not in volume_sizes(f"/models/{reader}"):
        missing.append(f"/models/{reader}/reader.json")
    missing+=[f"/videos/{n}" for n in videos if n not in available["/videos"]]
    if missing:
        raise FileNotFoundError(f"Missing on volume marathon-data (run --action setup; "
                                "add --bib-model <file> for the bib model and --reader-dir <folder> for the reader): {missing}")
    return models,videos


@app.local_entrypoint()
def main(config: str=str(SOURCE/"race_config.json"),start:float=0.,duration:float=0.,redraw:str="",workers:int=0,
         action:str="run",bib_model:str="",reader_dir:str="",resume:str=""):
    import sys
    import tempfile
    import subprocess
    sys.path.insert(0,str(SOURCE))
    from race_runner import resolve,roster_to_csv,load_config,calibrated,parallelism
    if start<0 or duration<0 or workers<0:
        raise ValueError("Start, duration and workers must be nonnegative")
    if action not in ("run","setup","check","finish"):
        raise ValueError("Action must be run, setup, check or finish")
    if action=="finish" and not resume:
        raise ValueError("Action finish needs --resume NAME: it repeats the CPU stage of a finished run, without a GPU")
    config_path=Path(config).resolve()
    settings=load_config(config_path)
    if action=="setup":
        setup_volume(settings,bib_model,resolve,reader_dir)
        require_files(settings)
        print("Volume ready")
        return
    models,videos=require_files(settings)
    if action=="check":
        check_environment.remote(models,videos)
        return
    if redraw or not all(calibrated(s) for s in settings["stations"]):
        local_python=ROOT/".venv_gpu"/"Scripts"/"python.exe"
        subprocess.run([str(local_python) if local_python.is_file() else sys.executable,
                        str(SOURCE/"race_runner.py"),"prepare","--config",str(config_path),
                        "--redraw",redraw],check=True)
        settings=load_config(config_path)
    if not all(calibrated(s) for s in settings["stations"]):
        raise ValueError("All gates must be confirmed before GPU launch")
    if resume and not volume_sizes(f"/results/{resume}"):
        raise ValueError(f"No earlier run named {resume} on the volume")      # before any GPU is started
    if action=="finish":
        download(postprocess.remote(settings,resume))
        return
    if workers:
        settings["global"]["gpu_workers"]=workers
    clips=parallelism(settings,True)
    # Each concurrent clip needs its own decoder, Python loop and OCR process: size CPU and RAM to the clip count.
    cpu=float(settings["global"].get("cpu_per_clip",3)*clips+2)
    memory=int(settings["global"].get("memory_mb_per_clip",6144)*clips+4096)
    print("One GPU, concurrent clips:",clips,"| CPU",cpu,"| RAM MB",memory)
    # Send only the fields actually used by the tracker, regardless of Excel extras.
    with tempfile.TemporaryDirectory() as temp:
        roster=Path(temp)/"bib_roster.csv"
        print("Roster entries:",roster_to_csv(resolve(settings["race"]["roster"],ROOT),roster))
        from datetime import datetime,timezone
        name=resume or datetime.now(timezone.utc).strftime("INTEGRATED_%Y%m%d_%H%M%S_%f")
        print("Run name (use with --resume):",name)
        download(race.remote(settings,start,duration,roster.read_bytes(),name,cpu,memory))


def download(result):
    """Fetch diagnostics and evidence in the same layout as the local CSV paths."""
    import subprocess
    import sys
    import tempfile
    from zipfile import ZipFile
    destination=ROOT.parent/"outputs"/result/"diagnostics"
    with tempfile.TemporaryDirectory() as temp:
        package=Path(temp)/"diagnostics.zip"
        subprocess.run([sys.executable,"-m","modal","volume","get","marathon-data",
                        f"/results/{result}/diagnostics.zip",str(package)],check=True)
        with ZipFile(package) as bundle:
            if any(not (destination/name).resolve().is_relative_to(destination.resolve())
                   for name in bundle.namelist()):
                raise ValueError("Invalid diagnostics path")
            destination.mkdir(parents=True,exist_ok=True)
            bundle.extractall(destination)
    print("Downloaded diagnostics:",destination)
