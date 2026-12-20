"""Run a fully calibrated race on the tested Modal Blackwell environment."""
from pathlib import Path
import modal


ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/"integrated_marathon"
app=modal.App("marathon-integrated-blackwell")
volume=modal.Volume.from_name("marathon-data")
image=(
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0", "ffmpeg", "fonts-noto-cjk")
    .pip_install("torch==2.8.0", "torchvision==0.23.0",index_url="https://download.pytorch.org/whl/cu129")
    .pip_install("paddlepaddle-gpu==3.2.1",index_url="https://www.paddlepaddle.org.cn/packages/stable/cu129/",extra_index_url="https://pypi.org/simple")
    .pip_install("ultralytics==8.4.203", "paddleocr==3.7.0", "paddlex==3.7.2", "lap==0.5.14", "numpy==2.3.5", "pillow", "opencv-python")
    .pip_install("onnxruntime-gpu==1.23.2")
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


@app.function(image=image,gpu="RTX-PRO-6000",max_containers=1,volumes={"/data":volume},cpu=4,memory=16384,timeout=24*60*60)
def execute(config,start,duration,roster_bytes):
    import os
    import subprocess
    import sys
    from datetime import datetime,timezone

    os.environ["PADDLE_PDX_CACHE_HOME"]="/data/paddlex-cache"
    os.environ["PYTHONUNBUFFERED"]="1"
    os.environ["OMP_NUM_THREADS"]="1"
    sys.path.insert(0,"/integrated")
    from race_runner import run
    subprocess.run([sys.executable,"-c","import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"],check=True)
    subprocess.run([sys.executable,"-c","import paddle; assert paddle.device.is_compiled_with_cuda(); paddle.set_device('gpu:0'); print(paddle.device.get_device())"],check=True)
    output=Path("/data/results")/datetime.now(timezone.utc).strftime("INTEGRATED_%Y%m%d_%H%M%S_%f")
    try:
        run(config,Path("/data"),output,start,duration,cloud=True,roster_bytes=roster_bytes,on_clip_complete=volume.commit)
        # A single download keeps the CSV-relative paths intact without copying video.
        from zipfile import ZipFile, ZIP_DEFLATED
        with ZipFile(output/"diagnostics.zip","x",ZIP_DEFLATED) as bundle:
            for item in output.rglob("*"):
                if item.is_file() and item.name!="bib_roster.csv" and (
                        item.suffix in {".csv",".jpg",".json"} or item.name=="gate_final.jsonl"
                        or item.name.endswith("_vote_groups.jsonl")):
                    bundle.write(item,item.relative_to(output).as_posix())
    finally:
        volume.commit()
    print("Results:",output.relative_to("/data"))
    return output.name


@app.local_entrypoint()
def main(config: str=str(SOURCE/"race_config.json"),start:float=0.,duration:float=0.,redraw:str="",workers:int=0):
    import sys
    import tempfile
    import subprocess
    sys.path.insert(0,str(SOURCE))
    from race_runner import resolve,roster_to_csv,load_config,calibrated,parallelism
    if start<0 or duration<0 or workers<0:
        raise ValueError("Start, duration and workers must be nonnegative")
    config_path=Path(config).resolve()
    settings=load_config(config_path)
    if redraw or not all(calibrated(s) for s in settings["stations"]):
        local_python=ROOT/".venv_gpu"/"Scripts"/"python.exe"
        subprocess.run([str(local_python) if local_python.is_file() else sys.executable,
                        str(SOURCE/"race_runner.py"),"prepare","--config",str(config_path),
                        "--redraw",redraw],check=True)
        settings=load_config(config_path)
    if not all(calibrated(s) for s in settings["stations"]):
        raise ValueError("All gates must be confirmed before GPU launch")
    if workers:
        settings["global"]["gpu_workers"]=workers
    print("One GPU, concurrent clips:",parallelism(settings,True))
    # Send only the fields actually used by the tracker, regardless of Excel extras.
    with tempfile.TemporaryDirectory() as temp:
        roster=Path(temp)/"bib_roster.csv"
        print("Roster entries:",roster_to_csv(resolve(settings["race"]["roster"],ROOT),roster))
        result=execute.remote(settings,start,duration,roster.read_bytes())
    # Fetch diagnostics and evidence in the same layout as the local CSV paths.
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
            destination.mkdir(parents=True,exist_ok=False)
            bundle.extractall(destination)
    print("Downloaded diagnostics:",destination)
