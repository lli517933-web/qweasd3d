# 🎲 福彩 3D 预测（Streamlit Cloud 版）

- 基于最近 30 期官方开奖结果的 XGBoost 概率模型  
- 第一次打开页面会自动下载历史数据并训练模型（约 10‑15 秒）  
- 之后点击 “🔮 预测下一期” 即可得到 **红球 Top‑5**、**蓝球 Top‑3**（带概率）  

> **仅作参考**，请理性投注。  

## 部署方式（仅 2 步）

1. **Fork** 本仓库（或使用模板链接直接创建自己的仓库）。  
2. 在 **Streamlit Cloud**（https://share.streamlit.io）点击 **New app**，选定你的 GitHub 仓库，保持默认 `app.py`，点 **Deploy**。  

几分钟后会得到类似 `https://your‑repo‑name‑xxxxx.streamlit.app` 的公开链接，直接打开即可使用。  

---  

**作者**：AI‑lab‑demo  
**数据来源**：公开的福彩 3D 历史 CSV（https://github.com/ljc2413/3D-data）  
