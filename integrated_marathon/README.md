# 馬拉松整合辨識與計時

本模組從影片進行人體追蹤、號碼布辨識、過線計時，並將多站紀錄比對及回補。雲端入口為根目錄的 `modal_integrated.py`。

## 準備環境與資料

- Python 3.12。雲端 GPU 套件版本與模型初始化設定見 `modal_integrated.py`。
- 模型權重、原始影片、參賽名單與輸出資料應存放於 repo 外，或 Modal 私有 Volume，不加入 Git。
- 複製 `race_config.example.json` 到 repo 外的設定檔，填入自己的影片與名單路徑。範例中的名稱是虛構資料。相對路徑以 repo 根目錄為基準，也可使用絕對路徑。確認各攝影機時鐘一致才將 `clock_aligned` 設成 true。
- 本機畫線使用 OpenCV，先指定線段兩端，再點選跑者來向的一側，按 SAVE 儲存。每站的固定鏡位沿用各自設定，可用 `--redraw P2,SV` 重畫指定站點。
- 雲端使用名為 `marathon-data` 的私有 Volume。將影片放於 `/videos/`，模型與 YAML 放於 `/models/`。名單由本機讀取後傳送必要欄位。OSNet 和 YOLO11m 預訓練模型在建置雲端環境時下載。

## 執行

使用自己的已安裝 GPU 環境 Python 執行：

~~~powershell
python integrated_marathon/race_runner.py prepare --config <私人設定檔>
python integrated_marathon/race_runner.py run --config <私人設定檔> --output <私人輸出目錄>
python -m modal run modal_integrated.py --config <私人設定檔> --workers 4
~~~

上述角括號為路徑占位符，執行時替換成實際路徑。Modal 預設配置單張 RTX PRO 6000、四支影片並行，全部影片完成後進行同站及跨站比對。雲端標註影片留在 Volume，診斷壓縮檔會下載至本機 outputs 目錄。這些輸出與名單均可能含個資，請留在私人儲存空間。

## 結果

- 單片過線與逐影格辨識紀錄、候選號碼、標註影片。
- `passage_events.csv` 保存整合後的事件及回補來源。
- `cross_station_links.csv` 保存跨站比對依據與狀態。
- `simulation_summary.csv` 保存模擬遮擋等情境的結果；模擬僅使用系統原先的量測作為參考，不能視為真實辨識準確率。
- 缺乏可靠過線前後觀測的事件維持待確認；估算時間另行標記。

## 自動化測試

~~~powershell
python -B -m unittest discover -s integrated_marathon -p "test*.py"
python scripts/check_repo.py
~~~

測試使用合成資料與模擬物件，不需要實際參賽者資料、模型下載或啟動雲端。
