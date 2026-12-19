# 協作方式

## 第一次設定

```
git clone https://github.com/IWannaListenToUSayUwU/yuntech_project.git
cd yuntech_project
git switch dev
```

## 每次做一件事

1. 從最新的 `dev` 開自己的分支：

   ```
   git switch dev
   git pull
   git switch -c feature/crossing-time
   ```

2. 修改、存檔。一個 commit 只做一件事：

   ```
   git add 檔名
   git commit -m "feat: 加上過線時間計算"
   ```

3. 推上去之前先檢查：

   ```
   python scripts/check_repo.py
   git push -u origin feature/crossing-time
   ```

4. 到 GitHub 發 PR，**目標選 `dev`**，合併方式用 Squash。合併後刪掉工作分支。

## 分支名稱

用英文小寫和 `-`，開頭說明類型：

| 開頭 | 用途 |
|---|---|
| `feature/` | 新功能 |
| `fix/` | 修錯誤 |
| `exp/` | 實驗，不一定會合併 |
| `docs/` | 文件 |
| `chore/` | 設定、雜項 |

## Commit 訊息

`類型: 做了什麼`，類型用 `feat`、`fix`、`exp`、`docs`、`chore`。例：`fix: 修正 5 碼號碼被截斷`。

## 發布流程

1. `dev` 累積到可以驗收 → 發 PR `dev` → `test`，用 **Merge commit**。
2. 全組在 `test` 上實際跑過。有錯就從 `dev` 開 `fix/` 分支修，再走一次。
3. 沒問題 → 發 PR `test` → `main`，用 **Merge commit**。
4. 在 `main` 打版本標籤，例如 `v0.1.0`。

`dev` → `test` → `main` 不要用 Squash，否則三個分支的歷史會對不起來，之後一直衝突。

## 用 AI 助手

規則寫在 `AGENTS.md`，Claude Code 和 Gemini CLI 會分別透過 `CLAUDE.md`、`GEMINI.md` 讀到它。要在 repo 資料夾裡開啟 AI 助手才會讀到。
如果你用的工具沒有自動讀，第一句先跟它說：「先讀 AGENTS.md，照裡面的規則做」。

AI 推送的內容由叫它推的人負責，同意之前先看過改了什麼。

## PR 規則

- 進 `test`、`main` 要至少 1 位組員同意；進 `dev` 不強制，但建議找人看。
- 自動檢查（`check`）要通過。
- 不直接推 `main`、`test`、`dev`，不 force push。
- 改到演算法或參數時，PR 要寫：用哪些片段測、改之前和之後的分數。

## 不能上傳的東西

| 類型 | 原因 |
|---|---|
| 影片、跑者照片 | 有人臉，檔案也太大 |
| 官方成績、報名名單 | 個資 |
| 模型權重（`.pt`、`.onnx` 等） | 檔案太大，部分用跑者畫面訓練 |
| 金鑰、`.env` | 外洩會被盜用 |

**不小心推上去了**：只刪檔案不夠，舊紀錄裡還在。馬上告訴全組；如果是金鑰，先去撤銷再處理紀錄。
