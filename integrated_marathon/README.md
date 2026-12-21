# 馬拉松整合辨識與計時

這個資料夾是辨識程式本體：從影片追蹤跑者、讀號碼布、算過線時間，再把多個檢查點的紀錄比對與回補。
雲端入口是 repo 根目錄的 `modal_integrated.py`。

- 流程每一步、輸出檔案、寫死的值：[../docs/辨識流程.md](../docs/辨識流程.md)
- 準備資料、設定檔欄位、Modal 執行、本機測試：[../docs/環境與執行.md](../docs/環境與執行.md)

## 常用指令

~~~powershell
# 雲端（在 repo 根目錄，用裝了 modal 的 Python）
python -m modal run modal_integrated.py --config <私人設定檔> --action setup --bib-model <bib-detector-nano.pt 路徑>
python -m modal run modal_integrated.py --config <私人設定檔> --action check
python -m modal run modal_integrated.py --config <私人設定檔> --duration 30
python -m modal run modal_integrated.py --config <私人設定檔>

# 本機（有 NVIDIA GPU 並裝好雲端同款套件時才能跑影片）
python integrated_marathon/race_runner.py prepare --config <私人設定檔>
python integrated_marathon/race_runner.py run --config <私人設定檔> --output <私人輸出目錄>

# 單元測試與 repo 檢查（不需要 GPU）
python -B -m unittest discover -s integrated_marathon -p "test*.py"
python scripts/check_repo.py
~~~

角括號是路徑占位符，執行時換成實際路徑。

## 注意

- 模型權重、影片、名單、設定檔、輸出都放在 repo 外或 Modal 私人 Volume，不進 Git。
- 輸出有人臉截圖和名單欄位，只能放私人空間。
- `simulation_summary.csv` 是模擬遮擋的結果，不能當真實辨識準確率。
- 缺乏可靠過線前後觀測的事件維持待確認；估算時間另行標記，不當成正式成績。
