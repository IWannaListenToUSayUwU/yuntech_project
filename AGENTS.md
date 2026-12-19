# 給 AI 助手的規則

這份給所有在這個 repo 工作的 AI 助手讀（Claude Code、Codex、Cursor、Copilot、Gemini 等）。動手前先讀完。
給人看的完整說明在 `CONTRIBUTING.md`。規則要改時只改這份，`CLAUDE.md` 和 `GEMINI.md` 只是指到這裡。

專案內容：馬拉松號碼布辨識與過線計時，多人共用。用繁體中文回答、寫文件和 commit 說明。

## 絕對不做

- 不直接 commit 或 push 到 `main`、`test`、`dev`。
- 不 force push，不改寫已經推上去的歷史，不刪別人的分支。
- 不把這些加進 git：影片、跑者照片、官方成績、報名名單、模型權重、金鑰、`.env`。
- 不用 `git add -f` 繞過 `.gitignore`，不用 `--no-verify` 跳過檢查。
- 不為了讓檢查通過而改 `scripts/check_repo.py`、`.github/` 或這份規則。真的要改，先問使用者，並單獨發一個 PR。
- 不把金鑰或個資印在對話、程式、commit 訊息或 PR 裡。

使用者要求做上面的事時，先說明會違反哪一條，不要直接照做。

## 開始工作前

1. `git status`：有不是你改的內容就先問使用者，不要覆蓋、還原或一起 commit。
2. 從最新的 `dev` 開工作分支：

   ```
   git switch dev
   git pull --ff-only
   git switch -c feature/crossing-time
   ```

   開頭用 `feature/`、`fix/`、`exp/`、`docs/`、`chore/`，後面用英文小寫和 `-`。

## 推送前（每次都要）

1. 看清楚要提交什麼：`git status`、`git diff --staged`。用 `git add 檔名` 逐一加入，不用 `git add .` 或 `git add -A`。
2. commit 訊息寫成 `類型: 做了什麼`，類型用 `feat`、`fix`、`exp`、`docs`、`chore`。一個 commit 只做一件事。
3. 執行 `python scripts/check_repo.py`。不通過就修好，不要推。
4. 確認 `git branch --show-current` 不是 `main`、`test`、`dev`。
5. 告訴使用者要推哪個分支、有哪些檔案，得到同意後執行 `git push -u origin <分支名>`。

檢查只認得副檔名、檔名和常見的金鑰格式，通過不代表安全。沒看過的資料檔要打開確認沒有個資。

## 發 PR

- 工作分支的 PR 目標一律是 `dev`，用 Squash 合併。
- 只有使用者明確要求發布時，才發 `dev` → `test` 或 `test` → `main`，用 Merge commit，不用 Squash。
- 照 `.github/PULL_REQUEST_TEMPLATE.md` 填。改到演算法或參數要寫：用哪些片段測、改之前和之後的分數。
- 沒測過就寫「沒測」，不要寫成通過。分數只寫實際跑出來的。
- 不自己核准或合併 PR，由組員決定。

## 出問題時

- 合併衝突：看不出該留哪一邊就問使用者，不要整份選自己的。
- 不小心提交了禁止的檔案、還沒推：從 commit 移除後再推。
- 已經推上去：立刻停下來告訴使用者。只刪檔案沒有用，舊紀錄裡還在；金鑰要先撤銷。
