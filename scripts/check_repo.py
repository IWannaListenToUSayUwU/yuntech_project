"""檢查 repo 裡有沒有不該上傳的檔案，以及 Python 語法。

用法：python scripts/check_repo.py
只檢查 git 已追蹤（含已 git add）的檔案；有問題就列出來並以 1 結束。
"""
import re
import subprocess
import sys
from pathlib import Path

MAX_MB = 10
BAD_EXT = {
    ".mp4", ".mov", ".avi", ".mkv",
    ".pt", ".pth", ".onnx", ".safetensors",
    ".xlsx", ".xls", ".key", ".pem",
}
BAD_NAME = ("官方成績", "報名名單")
SECRET = re.compile(
    rb"-----BEGIN [A-Z ]*PRIVATE KEY-----"
    rb"|\bgh[pousr]_[A-Za-z0-9]{36}"
    rb"|\bgithub_pat_[A-Za-z0-9_]{50}"
    rb"|\bsk-[A-Za-z0-9_-]{32}"
    rb"|\bAKIA[0-9A-Z]{16}\b"
)


def problems(root: Path, name: str) -> list[str]:
    path = root / name
    if not path.is_file():  # 已刪除但還沒 commit
        return []
    found = []
    if path.suffix.lower() in BAD_EXT:
        found.append(f"不能上傳 {path.suffix} 檔")
    if any(word in name for word in BAD_NAME):
        found.append("檔名或資料夾像是個資")
    if path.name.startswith(".env") and path.name != ".env.example":
        found.append("不能上傳 .env")
    size = path.stat().st_size / 1024 / 1024
    if size > MAX_MB:
        return found + [f"檔案 {size:.1f} MB，超過 {MAX_MB} MB"]
    data = path.read_bytes()
    if SECRET.search(data):
        found.append("內容像是金鑰")
    if path.suffix == ".py":
        try:
            compile(data, name, "exec")
        except (SyntaxError, ValueError) as error:
            found.append(f"Python 語法錯誤：{error}")
    return found


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    root = Path(__file__).resolve().parent.parent
    output = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, check=True, capture_output=True
    ).stdout
    names = [n for n in output.decode("utf-8").split("\0") if n]
    bad = [(n, p) for n in names for p in problems(root, n)]
    for name, problem in bad:
        print(f"[不通過] {name}：{problem}")
    print(f"檢查 {len(names)} 個檔案，{len(bad)} 個問題")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
