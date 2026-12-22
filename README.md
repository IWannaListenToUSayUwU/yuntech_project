# yuntech_project

雲科大專題：馬拉松號碼布辨識與過線計時。這裡是全組共用的 repo。

## 這個專案在做什麼

從馬拉松檢查點的錄影，自動找出每個跑者、讀出號碼布、算出過線時間，再把不同檢查點的同一個人接起來，產生成績表。
影片在 Modal 雲端 GPU 上辨識，屬於賽後批次處理，不是即時系統。

## 文件

| 想知道 | 看哪裡 |
|---|---|
| 辨識流程每一步怎麼做、輸出檔案是什麼 | [docs/辨識流程.md](docs/辨識流程.md) |
| 怎麼準備資料、在 Modal 執行、本機開發測試 | [docs/環境與執行.md](docs/環境與執行.md) |
| 怎麼開分支、發 PR | [CONTRIBUTING.md](CONTRIBUTING.md) |
| AI 助手要遵守的規則 | [AGENTS.md](AGENTS.md) |

## 資料夾

```
yuntech_project/
├── modal_integrated.py         Modal 雲端入口（setup／check／run／finish）
├── requirements-cloud.txt      雲端 GPU 環境套件版本
├── requirements-dev.txt        本機跑單元測試用的套件
├── botsort_runner_reid.yaml    追蹤器設定
├── integrated_marathon/        辨識程式本體
│   ├── race_runner.py          排程：檢查設定、分派影片、最後整合
│   ├── tracker.py              單支影片：找人、追蹤、讀號碼、過線
│   ├── gate.py                 過線判定與時間等級
│   ├── evidence.py             畫質評分、斷軌接回、重讀確認
│   ├── recovery.py             OSNet 外觀特徵、光流、補接時間
│   ├── reverse_lookup.py       用大模型往回找漏掉的過線
│   ├── identity.py             斷軌重連、骨架歸屬
│   ├── clothing.py             衣服顏色特徵
│   ├── bib_reader.py           讀號模型：看上半身照片直接讀 5 碼
│   ├── reader_fusion.py        合併 OCR 和讀號模型的號碼
│   ├── cross_station.py        整場整合：同站整理、跨站比對、回填號碼
│   ├── near_line.py            補救：號碼讀對但沒確認過線的人，補上時間
│   ├── appearance_fill.py      補救：沒號碼的過線，用別站的外觀找回號碼
│   ├── mat_time.py             補救：過線時間換算到晶片地墊
│   ├── simulation.py           模擬遮擋測試補救邏輯
│   ├── clip_clock.py           從影片檔名算錄影時間
│   ├── replay.py               用已存的軌跡重算過線或投票（調參用）
│   ├── race_config.example.json  設定檔範例
│   └── test_*.py               單元測試（合成資料）
├── docs/                       說明文件
└── scripts/check_repo.py       檢查不能上傳的檔案與語法
```

## 快速開始

```powershell
git clone https://github.com/IWannaListenToUSayUwU/yuntech_project.git
cd yuntech_project
git switch dev
python -m pip install -r requirements-dev.txt
python -B -m unittest discover -s integrated_marathon -p "test*.py"
```

要在雲端跑影片，照 [docs/環境與執行.md](docs/環境與執行.md) 準備模型、名單和設定檔。

## 分支

| 分支 | 用途 | 怎麼進來 |
|---|---|---|
| `main` | 穩定版，可以拿去展示或交報告 | 只能從 `test` 發 PR |
| `test` | 測試版，給全組一起驗收 | 只能從 `dev` 發 PR |
| `dev` | 開發版，大家的成果先合在這裡 | 從自己的工作分支發 PR |
| `feature/…`、`fix/…` 等 | 每個人做一件事用的工作分支 | 從 `dev` 開出來 |

第一次使用請先看 [CONTRIBUTING.md](CONTRIBUTING.md)。用 AI 助手開發時，它要遵守的規則在 [AGENTS.md](AGENTS.md)。

## 絕對不能上傳

影片、跑者照片、官方成績、報名名單、模型權重、金鑰。檔案請另外傳，不要放進 repo。
