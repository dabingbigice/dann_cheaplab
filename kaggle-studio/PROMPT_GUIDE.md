# 短剧提示词规范与自动质检闭环指南

本规范提炼自以下官方资料与开源 AI 短剧项目，并与本机真实 Kaggle 双 T4（`Wan2.2-TI2V-5B`）第 1–3 集出片质检结果对齐：

## 参考来源
1. **官方 Wan2.2（`Wan-Video/Wan2.2` / Hugging Face `Wan-AI/Wan2.2-TI2V-5B-Diffusers`）**
   - 推荐长度：T2V **80–120 词**；写太短会乱编，堆太多形容词会丢主体与运镜。
   - **官方语序**：`[光影/景别/机位（前 4 个核心标签）] + [主体与锁定外貌] + [连续动作/微表情] + [环境动态细节] + [单个运镜与速度]`。
   - **速度铁律**：Wan 非常字面化；`fast` / `whip pan` 在低分辨率/20 步下极易撕裂边缘、切头；对白近景优先用 `slowly` / `steadily` / `smoothly` / `static locked-off camera`。
   - **CFG 与反向提示词**：`Wan2.2-TI2V-5B` 官方默认 `guidance_scale = 5.0`（与 `video_notebook.py` 一致）；CFG > 1 时反向提示词有效且关键。
   - **坑点**：官方默认反向词含 `Bright tones, overexposed`，如果正向词同时写 `dim / dark shadows / high contrast`，又叠加后期压暗与重暗角，就会把暗部压成纯黑剪影（第 1–3 集实测 `luma` 均值跌到 14–43）。
2. **`jnMetaCode/ai-shortfilm-prompts`（`templates/micro-drama.md` & `negative-prompts.md`）**
   - 9:16 竖屏优先**面部特写与正反打**，留足头顶余量（headroom），浅景深剥离背景。
   - 克制的自然表演（下颌微紧、眉梢轻动、呼吸起伏），避免狗血夸张演技。
   - 拒绝纯黑或平光：即使是夜景/室内，也必须指定**实用光源（台灯、吊灯反射、窗光）正面或 3/4 面柔和补亮面部肤色**。
3. **`chatfire-AI/huobao-drama` & `Forget-C/Jellyfish`**
   - **资产锁**：角色（`character_ids`）、场景（`scene_id`）、道具（`prop_ids`）跨镜复用完全一致的外貌/服装锚点。
   - 视觉提示词与台词/音频彻底分离，Wan2.2 正向提示词内禁出现引号台词与中文字符（防止烧出乱码字幕）。
4. **`lixiaoxiao9888-create/forest-laoli-h3`（漫剧老李）& `zenstory-ai/drama-skills`**
   - **黄金 3 秒钩子**：首镜 ≤3.0s 直接切动作冲突/关键证物，禁止慢建立空镜。
   - **七段式工业结构 + P0 机检门禁**：零中文泄露、标签成对、单镜单一运镜、台词字数 ≤ 时长上限、角色必须有英文外貌锚点。

## 第 1–3 集实测质检 → 规则修正映射

| 实测问题 | 根因 | 已落地的修正 |
|---|---|---|
| 画面整体偏暗发黑、第 3 集尾镜近全黑 | 正向写 `dim / dark shadows` + 反向含 `bright flat daylight` + 后期 `brightness=-0.015` + 重暗角 | 删去 `bright flat daylight`；正向首部强制挂柔和主光/清晰面部照明；反向加入 `pitch black, underexposed, crushed shadows, dark silhouette`；`video_render.py` 增加单段自适应曝光提亮（低亮度片段自动拉 gamma，高光不爆） |
| 第 2 集第 2 镜、第 3 集第 2 镜人脸被裁到边缘 | `camera/framing` 写在句尾 80 词后被忽略 + `whip_pan / fast` 导致剧烈偏移 | 按 Wan2.2 官方语序把景别/机位/光影前置；对白镜禁用 `whip_pan / fast`；反向补 `cropped head, cut off face, half face at edge, back of head only` |
| 对白镜人物背对/错位 | 未声明说话人朝向与站位 | 有台词镜头强制注入 `centered speaking character facing three-quarter toward camera, full head and eyes in upper third` |
| 多集剧本雷同、标题截断 | 离线模板只有一套台词与人物、`idea[:16]` 硬截断 | 扩展为 6 套差异化题材模板（不同人物/年龄/服化/场景/道具/亮光布景），按标点干净截取标题 |

## 自动质检闭环（`drama_qa.py` → `prompt_tuning.json` → `drama_prompts.py`）
每集出片完成后自动执行：
1. 核验音视频流、分辨率、时长误差、响度/削波。
2. 逐镜抽帧计算亮度（`luma_mean`）、暗部死黑占比（`crush_pct`）、高光溢出、色偏（偏绿/青）、帧间运动量（防静帧）、清晰度，并生成拼图 `kaggle-studio/state/qa/<job_id>_strip.jpg` 与报告 `kaggle-studio/state/qa/<job_id>.json`。
3. 发现缺陷时自动写入 `kaggle-studio/state/prompt_tuning.json`（可逆、有上限），下一集编译提示词与负向词时自动生效；连续 2 集指标恢复正常后自动收敛，避免过度修正。
