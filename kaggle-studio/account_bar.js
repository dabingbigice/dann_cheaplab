/* AI 短剧工坊 · Kaggle 通用账号管理组件
 *
 * 功能：
 *   1) 在 #kgAccountBar 渲染当前唯一激活账号、生图/视频 Kernel 状态、冲突/锁定提示、
 *      一键切换下拉、快捷验证按钮，以及「管理账号」入口。
 *   2) 点击「管理账号」直接在当前页面弹出完整通用账号管理弹窗（无需跳回首页）：
 *      添加账号、编辑账号（含生图 Kernel / 视频 Kernel 分离配置）、本机文件/JSON/Token 导入、
 *      API+Kernel 验证、重新同步凭证、退出当前账号、删除备用账号、一键切换使用。
 */
(function () {
  var css = [
    ".kg-abar{display:flex;align-items:center;gap:9px;flex-wrap:wrap;padding:10px 14px;margin-bottom:18px;",
    "border-radius:11px;border:1px solid #1f5a60;background:linear-gradient(135deg,rgba(15,59,64,.42),rgba(15,25,39,.92));font-size:12.5px;color:#dbeaf0}",
    ".kg-abar.is-busy{border-color:rgba(227,179,65,.55);background:linear-gradient(135deg,rgba(110,82,20,.28),rgba(15,25,39,.92))}",
    ".kg-abar.is-empty{border-color:rgba(248,81,73,.5);background:linear-gradient(135deg,rgba(110,30,30,.28),rgba(15,25,39,.92))}",
    ".kg-abar .dot{width:8px;height:8px;border-radius:50%;background:#5a6a80;flex:none}",
    ".kg-abar .dot.on{background:#38d9a9;box-shadow:0 0 0 3px rgba(56,217,169,.18)}",
    ".kg-abar .dot.busy{background:#e3b341;box-shadow:0 0 0 3px rgba(227,179,65,.18)}",
    ".kg-abar .dot.err{background:#f85149}",
    ".kg-abar .lbl{color:#7fb9c0;font-weight:600;white-space:nowrap}",
    ".kg-abar .who{font-weight:700;color:#eef9fb}",
    ".kg-abar .kchip{font-size:11px;color:#a8dce2;background:rgba(15,59,64,.55);border:1px solid #205860;padding:2px 8px;border-radius:999px;font-family:ui-monospace,Consolas,monospace}",
    ".kg-abar .kchip.focus{border-color:#38d9a9;color:#b8f7dc;background:rgba(26,92,74,.45)}",
    ".kg-abar .kchip.warn{color:#f6c85f;background:rgba(227,179,65,.12);border-color:rgba(227,179,65,.38);font-family:inherit}",
    ".kg-abar .spacer{flex:1}",
    ".kg-abar select{width:auto;min-width:190px;max-width:270px;background:#0c1722;border:1px solid #2b7d86;color:#d8f4f6;",
    "border-radius:7px;padding:5px 9px;font-size:12px;font-family:inherit;outline:none;cursor:pointer}",
    ".kg-abar select:disabled{opacity:.5;cursor:not-allowed}",
    ".kg-abar button{display:inline-flex;align-items:center;gap:5px;padding:5px 11px;border-radius:7px;",
    "border:1px solid #2b7d86;background:#0f3b40;color:#9fe8ee;font-size:12px;font-weight:650;cursor:pointer;font-family:inherit;white-space:nowrap}",
    ".kg-abar button.ghost{background:transparent}",
    ".kg-abar button:hover:not(:disabled){filter:brightness(1.18)}",
    ".kg-abar button:disabled{opacity:.45;cursor:not-allowed}",
    ".kg-abar .msg{font-size:11.5px;color:#38d9a9}",
    ".kg-abar .msg.fail{color:#f85149}",

    /* Modal */
    ".kgm-mask{position:fixed;inset:0;z-index:13000;background:rgba(3,6,12,.72);backdrop-filter:blur(3px);display:flex;align-items:center;justify-content:center;padding:18px}",
    ".kgm-mask[hidden]{display:none!important}",
    ".kgm-box{width:min(960px,100%);max-height:90vh;display:flex;flex-direction:column;background:#111927;border:1px solid #25364e;border-radius:14px;box-shadow:0 28px 80px rgba(0,0,0,.65);color:#e6edf6;overflow:hidden;font-family:'Segoe UI','Microsoft YaHei',system-ui,sans-serif}",
    ".kgm-head{display:flex;align-items:center;gap:12px;padding:15px 20px;border-bottom:1px solid #1d2b3f;background:#0e1623}",
    ".kgm-head h3{margin:0;font-size:16px;font-weight:700;color:#eef9fb}",
    ".kgm-head .sub{font-size:12px;color:#7fb9c0}",
    ".kgm-head .close{margin-left:auto;background:transparent;border:0;color:#8595ab;font-size:24px;line-height:1;padding:0 6px;cursor:pointer}",
    ".kgm-head .close:hover{color:#fff}",
    ".kgm-body{padding:16px 20px;overflow:auto;display:flex;flex-direction:column;gap:12px}",
    ".kgm-banner{padding:11px 14px;border:1px solid rgba(56,217,169,.38);border-radius:9px;background:rgba(56,217,169,.08);color:#a8f3d6;font-size:12.5px;line-height:1.6}",
    ".kgm-banner.busy{border-color:rgba(227,179,65,.5);color:#ffe2a3;background:rgba(227,179,65,.09)}",
    ".kgm-banner.empty{border-color:rgba(248,81,73,.48);color:#ffb3ad;background:rgba(248,81,73,.09)}",
    ".kgm-bar{display:flex;align-items:center;gap:8px;flex-wrap:wrap}",
    ".kgm-btn{display:inline-flex;align-items:center;justify-content:center;gap:5px;padding:6px 12px;border-radius:8px;border:1px solid #2b7d86;background:#0f3b40;color:#9fe8ee;font-size:12px;font-weight:650;cursor:pointer;font-family:inherit;white-space:nowrap}",
    ".kgm-btn:hover:not(:disabled){filter:brightness(1.18)}",
    ".kgm-btn:disabled{opacity:.45;cursor:not-allowed}",
    ".kgm-btn.primary{background:linear-gradient(135deg,#1a6f59,#1c8d72);border-color:#38d9a9;color:#eafff7}",
    ".kgm-btn.ghost{background:transparent;border-color:#2c3d54;color:#b8c7d8}",
    ".kgm-btn.danger{background:rgba(248,81,73,.1);border-color:rgba(248,81,73,.48);color:#ff9d97}",
    ".kgm-flash{font-size:12px;color:#5ee0b0}",
    ".kgm-flash.fail{color:#ff9d97}",
    ".kgm-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(275px,1fr));gap:10px}",
    ".kgm-card{background:linear-gradient(135deg,rgba(15,59,64,.3),rgba(12,20,32,.6));border:1px solid #1f5a60;border-radius:10px;padding:12px 13px;display:flex;flex-direction:column;gap:5px}",
    ".kgm-card.active{border-color:#38d9a9;box-shadow:inset 0 0 0 1px rgba(56,217,169,.32)}",
    ".kgm-card .top{display:flex;align-items:center;gap:8px}",
    ".kgm-card .av{width:28px;height:28px;border-radius:7px;background:#12363a;color:#7fe3ec;display:flex;align-items:center;justify-content:center;font-weight:700;flex:none}",
    ".kgm-card.active .av{background:#1a5c4a;color:#8ff0c4}",
    ".kgm-card .nm{font-size:13px;font-weight:700;color:#eef9fb;word-break:break-all}",
    ".kgm-card .sm{font-size:10.5px;color:#7fb9c0}",
    ".kgm-tag{font-size:10px;font-weight:700;padding:1px 7px;border-radius:999px;white-space:nowrap;border:1px solid transparent}",
    ".kgm-tag.on{background:rgba(56,217,169,.15);color:#5ee0b0;border-color:rgba(56,217,169,.45)}",
    ".kgm-tag.off{background:rgba(255,255,255,.05);color:#8595ab;border-color:#263244}",
    ".kgm-tag.ok{background:rgba(63,185,80,.14);color:#3fb950;border-color:rgba(63,185,80,.4)}",
    ".kgm-tag.fail{background:rgba(248,81,73,.14);color:#f85149;border-color:rgba(248,81,73,.4)}",
    ".kgm-tag.warn{background:rgba(227,179,65,.14);color:#e3b341;border-color:rgba(227,179,65,.4)}",
    ".kgm-row{display:flex;gap:6px;font-size:11px;color:#9fd6dc;align-items:flex-start}",
    ".kgm-row .k{color:#6f9ea5;flex:none;width:30px}",
    ".kgm-row .v{color:#d8f4f6;font-family:ui-monospace,Consolas,monospace;word-break:break-all}",
    ".kgm-acts{display:flex;gap:6px;flex-wrap:wrap;margin-top:6px}",
    ".kgm-acts .kgm-btn{padding:4px 9px;font-size:11px}",
    ".kgm-form{display:flex;flex-direction:column;gap:11px;max-width:600px}",
    ".kgm-form label{display:flex;flex-direction:column;gap:5px;font-size:12px;color:#8eb7bf}",
    ".kgm-form input,.kgm-form textarea{width:100%;background:#0b121c;border:1px solid #26384f;border-radius:8px;color:#e6edf6;padding:8px 11px;font-size:13px;font-family:inherit;outline:none}",
    ".kgm-form input:focus,.kgm-form textarea:focus{border-color:#39c5cf}",
    ".kgm-form .inline{display:flex;gap:8px;align-items:center}",
    ".kgm-form .inline input{flex:1}",
    ".kgm-form label.chk{flex-direction:row;align-items:center;gap:8px;color:#d8e6f3;cursor:pointer}",
    ".kgm-form label.chk input{width:auto}",
    ".kgm-err{padding:8px 11px;border-radius:8px;background:rgba(248,81,73,.12);border:1px solid rgba(248,81,73,.38);color:#ff9d97;font-size:12px}",
    ".kgm-cand{display:flex;align-items:center;gap:10px;padding:9px 11px;border:1px solid #22314a;border-radius:9px;background:#0c1420;font-size:12px}",
    ".kgm-cand .info{flex:1;min-width:0;word-break:break-all}",
    ".kgm-cand .path{font-size:10.5px;color:#6f849c;font-family:ui-monospace,Consolas,monospace}",
    ".kgm-foot{display:flex;align-items:center;justify-content:flex-end;gap:10px;padding:12px 20px;border-top:1px solid #1d2b3f;background:#0e1623}"
  ].join("");

  var st = document.createElement("style");
  st.textContent = css;
  document.head.appendChild(st);

  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c];
    });
  }
  function normOwner(raw) {
    return String(raw || "").trim().toLowerCase().replace(/[-_]+/g, "");
  }
  function pageMode() {
    var p = (window.location && window.location.pathname) || "";
    if (p.indexOf("/video") === 0) return "video";
    if (p.indexOf("/studio") === 0) return "studio";
    return "home";
  }

  var state = {
    revision: -1,
    active: null,
    data: null,
    msg: "",
    msgFail: false,
    modalOpen: false,
    view: "list", // list | form | import
    editAcc: null,
    formErr: "",
    candidates: [],
    candLoading: false
  };

  async function api(path, opt) {
    var r = await fetch(path, opt);
    return r.json().catch(function () { return { ok: false, err: "响应解析失败" }; });
  }

  function setMsg(txt, fail) {
    state.msg = txt || "";
    state.msgFail = !!fail;
    renderBar();
    renderModalMsg();
  }

  function renderBar() {
    var root = document.getElementById("kgAccountBar");
    if (!root) return;
    var d = state.data;
    if (!d || !d.ok) {
      root.className = "kg-abar is-empty";
      root.innerHTML = '<span class="dot err"></span><span class="who">Kaggle 通用账号状态读取失败</span><span class="spacer"></span><button onclick="KG_ACCOUNT_BAR.openManager()">⚙ 管理账号</button>';
      return;
    }
    var a = d.active_account;
    var busy = !!d.busy;
    var mode = pageMode();
    root.className = "kg-abar" + (busy ? " is-busy" : (!a ? " is-empty" : ""));

    var dotCls = busy ? "busy" : (a ? "on" : "err");
    var whoHtml = a
      ? '<span class="who">' + esc(a.label || a.username) + ' <span style="font-weight:500;color:#9fd6dc">@' + esc(a.username) + '</span></span>'
      : '<span class="who" style="color:#ff9d97">未登录 Kaggle 账号</span>';

    var chips = "";
    if (busy) {
      chips += '<span class="kchip warn">🔒 已锁定：' + esc((d.busy_reasons || []).join("、")) + '</span>';
    } else if (a) {
      chips += '<span class="kchip' + (mode === "studio" ? " focus" : "") + '" title="生图 Kernel">生图 ' + esc(a.kernel_slug || "未配置") + '</span>';
      chips += '<span class="kchip' + (mode === "video" ? " focus" : "") + '" title="视频 Kernel">视频 ' + esc(a.video_kernel_resolved || "未配置") + '</span>';
    }
    if (a && a.kernel_collision) {
      chips += '<span class="kchip warn" title="生图与视频同名，建议在「管理账号 → 编辑」中分开">⚠ 同名冲突</span>';
    } else if (a && d.cred_synced === false) {
      chips += '<span class="kchip warn" title="' + esc(d.drift_note || "") + '">⚠ 待同步</span>';
    }

    var opts = ['<option value="">' + (a ? "一键切换账号…" : "选择账号登录…") + '</option>'];
    (d.accounts || []).forEach(function (acc) {
      var sel = acc.active ? " selected" : "";
      var tag = acc.active ? " (当前)" : "";
      opts.push('<option value="' + esc(acc.id) + '"' + sel + '>' + esc((acc.label || acc.username) + " · @" + acc.username + tag) + '</option>');
    });

    var msgHtml = state.msg ? '<span class="msg' + (state.msgFail ? " fail" : "") + '">' + esc(state.msg) + '</span>' : "";
    var titleDis = busy ? ' title="任务运行中禁止切换账号：' + esc((d.busy_reasons || []).join("、")) + '"' : "";

    root.innerHTML =
      '<span class="dot ' + dotCls + '"></span>' +
      '<span class="lbl">共用账号</span>' +
      whoHtml +
      chips +
      msgHtml +
      '<span class="spacer"></span>' +
      '<select id="kgBarSelect"' + (busy ? " disabled" : "") + titleDis + '>' + opts.join("") + '</select>' +
      (a ? '<button class="ghost" id="kgBarVerify" title="验证当前账号凭证与 Kernel 状态">验证</button>' : "") +
      '<button id="kgBarManage">⚙ 管理账号</button>';

    var selEl = document.getElementById("kgBarSelect");
    if (selEl) {
      selEl.onchange = function () {
        var id = selEl.value;
        if (!id || id === (d.active || "")) return;
        doSwitch(id);
      };
    }
    var vfBtn = document.getElementById("kgBarVerify");
    if (vfBtn && a) {
      vfBtn.onclick = function () { doVerify(a.id); };
    }
    var mgBtn = document.getElementById("kgBarManage");
    if (mgBtn) {
      mgBtn.onclick = function () { openManager("list"); };
    }
  }

  function ensureModal() {
    var mask = document.getElementById("kgUniversalModal");
    if (!mask) {
      mask = document.createElement("div");
      mask.id = "kgUniversalModal";
      mask.className = "kgm-mask";
      mask.hidden = true;
      mask.addEventListener("click", function (ev) {
        if (ev.target === mask) closeManager();
      });
      document.body.appendChild(mask);
      document.addEventListener("keydown", function (ev) {
        if (ev.key === "Escape" && state.modalOpen) closeManager();
      });
    }
    return mask;
  }

  function renderModalMsg() {
    var el = document.getElementById("kgmFlash");
    if (!el) return;
    el.className = "kgm-flash" + (state.msgFail ? " fail" : "");
    el.textContent = state.msg || "";
  }

  function renderModal() {
    var mask = ensureModal();
    if (!state.modalOpen) {
      mask.hidden = true;
      return;
    }
    mask.hidden = false;
    var d = state.data || { accounts: [], busy: false, busy_reasons: [], busy_jobs: [] };
    var a = d.active_account;
    var busy = !!d.busy;

    var title = state.view === "form"
      ? (state.editAcc ? ("编辑账号 · @" + state.editAcc.username) : "添加 Kaggle 账号")
      : (state.view === "import" ? "导入 Kaggle 凭证" : "Kaggle 通用账号管理");

    var body = "";
    if (state.view === "list") {
      var bannerCls = "kgm-banner" + (busy ? " busy" : (!a ? " empty" : ""));
      var bannerTxt = "";
      if (a) {
        bannerTxt = '<b>当前唯一激活账号：</b>' + esc(a.label || a.username) + '（@' + esc(a.username)
          + (a.api_owner && a.api_owner !== a.username ? (" · API: " + esc(a.api_owner)) : "") + '）'
          + ' · 生图 <code>' + esc(a.kernel_slug || "未配置") + '</code>'
          + ' · 视频 <code>' + esc(a.video_kernel_resolved || "未配置") + '</code>'
          + (busy
            ? ('<br><b style="color:#ffe2a3">🔒 任务运行中，已锁定切换/退出/修改凭证：</b>' + esc((d.busy_reasons || []).join("、")))
            : '<br>切换后，<b>AI 短剧工坊（/video）</b>自动使用此账号。')
          + (a.kernel_collision ? '<br><b style="color:#ffd43b">⚠ 提示：</b>生图与视频 Kernel 同名，建议点击「编辑」分开配置（避免互相覆盖）。' : '')
          + (d.cred_synced === false ? ('<br><b style="color:#ff9d97">⚠ 凭证待同步：</b>' + esc(d.drift_note || "")) : "");
      } else {
        bannerTxt = '<b>当前未激活任何账号</b> · 激活后生图系统与视频工坊将共用该账号；未登录时无法提交 Kaggle 任务。';
      }

      var cards = (d.accounts || []).map(function (acc) {
        var initial = (acc.username || "?").slice(0, 1).toUpperCase();
        var activeTag = acc.active ? '<span class="kgm-tag on">● 当前使用</span>' : '<span class="kgm-tag off">备用</span>';
        var vtag = acc.last_verify_ok === true
          ? '<span class="kgm-tag ok">✓ 有效</span>'
          : (acc.last_verify_ok === false ? '<span class="kgm-tag fail">✗ 失败</span>' : '<span class="kgm-tag off">未验证</span>');
        var creds = [];
        if (acc.has_token) creds.push("Token " + (acc.token_mask || ""));
        if (acc.has_key) creds.push("Key " + (acc.key_mask || ""));
        var col = acc.kernel_collision ? ' <span class="kgm-tag warn">同名冲突</span>' : "";
        var miss = !acc.kernel_slug ? ' <span class="kgm-tag warn">待填(生图)</span>' : "";
        return '<div class="kgm-card' + (acc.active ? " active" : "") + '">'
          + '<div class="top"><div class="av">' + esc(initial) + '</div>'
          + '<div style="min-width:0;flex:1"><div class="nm">' + esc(acc.label || acc.username) + '</div>'
          + '<div class="sm">@' + esc(acc.username) + (acc.api_owner && acc.api_owner !== acc.username ? (" · API: " + esc(acc.api_owner)) : "") + '</div></div>'
          + vtag + activeTag + '</div>'
          + '<div class="kgm-row"><span class="k">凭证</span><span class="v">' + esc(creds.join(" / ") || "无") + '</span></div>'
          + '<div class="kgm-row"><span class="k">生图</span><span class="v">' + esc(acc.kernel_slug || "未配置") + '</span>' + miss + col + '</div>'
          + '<div class="kgm-row"><span class="k">视频</span><span class="v">' + esc(acc.video_kernel_resolved || "未配置") + '</span></div>'
          + (acc.last_verified_at ? '<div class="kgm-row"><span class="k">验证</span><span class="v" style="font-size:10px;color:' + (acc.last_verify_ok ? "#7ee2a8" : "#ff9d97") + '">' + esc(acc.last_verified_at + " · " + (acc.last_verify_msg || "")) + '</span></div>' : "")
          + (acc.last_verify_kernel_msg ? '<div class="kgm-row"><span class="k">探测</span><span class="v" style="font-size:10px;color:#8eb7bf">' + esc(acc.last_verify_kernel_msg) + '</span></div>' : "")
          + '<div class="kgm-acts">'
          + (acc.active ? '<button class="kgm-btn" disabled>✓ 当前使用中</button>' : '<button class="kgm-btn primary" data-act="switch" data-id="' + esc(acc.id) + '"' + (busy ? " disabled" : "") + '>✓ 切换使用</button>')
          + '<button class="kgm-btn ghost" data-act="verify" data-id="' + esc(acc.id) + '">验证</button>'
          + '<button class="kgm-btn ghost" data-act="edit" data-id="' + esc(acc.id) + '"' + (acc.active && busy ? " disabled" : "") + '>编辑</button>'
          + '<button class="kgm-btn danger" data-act="remove" data-id="' + esc(acc.id) + '"' + (acc.active || busy ? " disabled" : "") + '>删除</button>'
          + '</div></div>';
      }).join("");

      body = '<div class="' + bannerCls + '">' + bannerTxt + '</div>'
        + '<div class="kgm-bar">'
        + '<button class="kgm-btn primary" id="kgmGoAdd">＋ 添加账号</button>'
        + '<button class="kgm-btn" id="kgmGoImport">📥 导入凭证</button>'
        + '<button class="kgm-btn ghost" id="kgmSync"' + (busy || !a ? " disabled" : "") + '>↻ 同步凭证</button>'
        + '<button class="kgm-btn danger" id="kgmLogout"' + (busy || !a ? " disabled" : "") + '>退出当前账号</button>'
        + '<span id="kgmFlash" class="kgm-flash' + (state.msgFail ? " fail" : "") + '">' + esc(state.msg) + '</span>'
        + '</div>'
        + '<div class="kgm-grid">' + (cards || '<div style="color:#8595ab;padding:12px">暂无账号，请添加或导入</div>') + '</div>';
    } else if (state.view === "form") {
      var ea = state.editAcc;
      body = '<div class="kgm-form">'
        + (state.formErr ? '<div class="kgm-err">' + esc(state.formErr) + '</div>' : "")
        + '<label>备注名<input id="kgmF_label" value="' + esc(ea ? (ea.label || "") : "") + '" placeholder="如：主力账号 / 视频专用"></label>'
        + '<label>Kaggle 用户名<input id="kgmF_user" value="' + esc(ea ? (ea.username || "") : "") + '"' + (ea ? " disabled" : "") + ' placeholder="如：liaobing-273 或 labkust"></label>'
        + '<label>新版 API Token（KGAT_ 开头，推荐）<input type="password" id="kgmF_token" autocomplete="new-password" placeholder="' + esc(ea ? (ea.has_token ? ("已保存 " + ea.token_mask + "，留空保留") : "填入 KGAT_ 开头的 Token") : "添加时与旧版 Key 至少填一项") + '"></label>'
        + '<label>旧版 API Key（32 位 hex，可选）<input type="password" id="kgmF_key" autocomplete="new-password" placeholder="' + esc(ea ? (ea.has_key ? ("已保存 " + ea.key_mask + "，留空保留") : "可选") : "可选") + '"></label>'
        + '<label>生图 Kernel（可选，仅生图任务需要；格式：api_owner/kernel名）'
        + '<div class="inline"><input id="kgmF_slug" value="' + esc(ea ? (ea.kernel_slug || "") : "") + '" placeholder="如：owner/nce-flux2-klein-image-gen"><button type="button" class="kgm-btn" id="kgmFillImg">自动填入</button></div></label>'
        + '<label>视频 Kernel（可选，留空默认 api_owner/nce-video-gen；勿与生图同名）'
        + '<div class="inline"><input id="kgmF_vslug" value="' + esc(ea ? (ea.video_kernel_slug || "") : "") + '" placeholder="如：owner/nce-video-gen"><button type="button" class="kgm-btn" id="kgmFillVid">自动填入</button></div></label>'
        + (!ea ? '<label class="chk"><input type="checkbox" id="kgmF_act"' + (busy ? "" : " checked") + '> 保存后立即切换为当前使用账号（生图与视频共用）</label>' : "")
        + '</div>';
    } else if (state.view === "import") {
      var candHtml = state.candLoading
        ? '<div style="color:#8595ab;font-size:12px">正在扫描本机凭证…</div>'
        : ((state.candidates || []).length
          ? state.candidates.map(function (c, i) {
              var desc = (c.username ? ("@" + c.username + " · ") : "") + (c.has_token ? ("Token " + c.token_mask) : ("Key " + c.key_mask)) + " · " + (c.mtime || "");
              return '<div class="kgm-cand"><div class="info"><b>' + esc(c.name) + '</b> · ' + esc(desc) + '<div class="path">' + esc(c.path) + '</div></div>'
                + '<button class="kgm-btn primary" data-imp="' + i + '">导入</button></div>';
            }).join("")
          : '<div style="color:#8595ab;font-size:12px">未扫描到本机凭证文件，请使用下方粘贴导入</div>');

      var loginSt = state.loginSt || { state: "idle" };
      var loginBusy = (loginSt.state === "logging_in" || loginSt.state === "finalizing");
      var needCode = (loginSt.state === "need_code");
      var loginBoxHtml = '<div style="padding:10px 12px;border-radius:10px;border:1px solid rgba(57,197,207,.45);background:rgba(57,197,207,.06);display:grid;gap:8px">'
        + '<div style="font-size:12px;color:#9fd6dc;font-weight:700">方式一：账号密码自动登录（支持邮箱验证码 · 自动建 Token · 持续保活）</div>'
        + (!needCode
          ? ('<div class="inline"><input id="kgmL_email" type="email" placeholder="Kaggle 邮箱" value="' + esc(state.loginEmail || "") + '"' + (loginBusy ? " disabled" : "") + '>'
            + '<input id="kgmL_pwd" type="password" autocomplete="new-password" placeholder="登录密码"' + (loginBusy ? " disabled" : "") + '></div>'
            + '<div class="inline"><input id="kgmL_label" placeholder="备注名（可选）" value="' + esc(state.loginLabel || "") + '"' + (loginBusy ? " disabled" : "") + '>'
            + '<button type="button" class="kgm-btn primary" id="kgmLoginStart"' + (loginBusy ? " disabled" : "") + '>' + (loginBusy ? "登录中…" : "自动登录并录入") + '</button>'
            + (loginBusy ? '<button type="button" class="kgm-btn ghost" id="kgmLoginCancel">取消</button>' : '')
            + '</div>')
          : ('<div style="font-size:12px;color:#ffe2a3">📩 ' + esc(loginSt.msg || "请输入收到的验证码") + '</div>'
            + '<div class="inline"><input id="kgmL_code" type="text" placeholder="输入邮箱/2FA 验证码" inputmode="numeric">'
            + '<button type="button" class="kgm-btn primary" id="kgmLoginCodeBtn">提交验证码</button>'
            + '<button type="button" class="kgm-btn ghost" id="kgmLoginCancel">取消</button></div>'))
        + (loginSt.state !== "idle" && !needCode
          ? ('<div style="font-size:11.5px;color:' + (loginSt.state === "done" ? "#7ee2a8" : (loginSt.state === "failed" || loginSt.state === "captcha_required" ? "#ff9d97" : "#9fd6dc")) + '">' + esc(loginSt.msg || loginSt.state) + '</div>')
          : '')
        + '</div>';

      body = '<div class="kgm-form" style="max-width:100%">'
        + (state.formErr ? '<div class="kgm-err">' + esc(state.formErr) + '</div>' : "")
        + loginBoxHtml
        + '<div style="font-size:12px;color:#9fd6dc;font-weight:700;margin-top:6px">方式二：本机文件一键导入</div>'
        + candHtml
        + '<div style="font-size:12px;color:#9fd6dc;font-weight:700;margin-top:6px">方式三：粘贴 kaggle.json 原文或 KGAT_ Token</div>'
        + '<textarea id="kgmI_raw" rows="3" placeholder=\'{"username":"yourname","key":"..."}  或  KGAT_xxxxxxxx...\'></textarea>'
        + '<div class="inline"><input id="kgmI_user" placeholder="用户名（JSON 中已有可留空）"><input id="kgmI_label" placeholder="备注名（可选）"></div>'
        + '<div class="inline"><input id="kgmI_slug" placeholder="生图 Kernel（可选）"><input id="kgmI_vslug" placeholder="视频 Kernel（可选，默认 owner/nce-video-gen）"></div>'
        + '<label class="chk"><input type="checkbox" id="kgmI_ow" checked> 同名账号已存在时更新凭证</label>'
        + '<label class="chk"><input type="checkbox" id="kgmI_act"> 导入后立即切换为当前使用账号</label>'
        + '</div>';
    }

    var foot = state.view === "list"
      ? '<span style="margin-right:auto;font-size:11.5px;color:#6f9ea5">单账号独占 · 生图与视频工坊共用同一份凭证库</span><button class="kgm-btn ghost" id="kgmCloseFoot">完成</button>'
      : (state.view === "form"
        ? '<button class="kgm-btn ghost" id="kgmBack">← 返回列表</button><button class="kgm-btn primary" id="kgmSave">' + (state.editAcc ? "保存修改" : "保存账号") + '</button>'
        : '<button class="kgm-btn ghost" id="kgmBack">← 返回列表</button><button class="kgm-btn primary" id="kgmImpSubmit">解析并导入</button>');

    mask.innerHTML =
      '<div class="kgm-box">'
      + '<div class="kgm-head"><h3>' + esc(title) + '</h3><span class="sub">AI 短剧工坊 · Kaggle 账号管理</span><button class="close" id="kgmClose">×</button></div>'
      + '<div class="kgm-body">' + body + '</div>'
      + '<div class="kgm-foot">' + foot + '</div>'
      + '</div>';

    var bind = function (id, fn) { var el = document.getElementById(id); if (el) el.onclick = fn; };
    bind("kgmClose", closeManager);
    bind("kgmCloseFoot", closeManager);
    bind("kgmBack", function () { state.view = "list"; state.formErr = ""; state.editAcc = null; renderModal(); });
    bind("kgmGoAdd", function () { state.view = "form"; state.editAcc = null; state.formErr = ""; renderModal(); });
    bind("kgmGoImport", function () { openImport(); });
    bind("kgmSync", doSync);
    bind("kgmLogout", doLogout);
    bind("kgmSave", saveForm);
    bind("kgmImpSubmit", submitImportText);
    bind("kgmLoginStart", startLoginImport);
    bind("kgmLoginCodeBtn", submitLoginCode);
    bind("kgmLoginCancel", cancelLoginImport);
    bind("kgmFillImg", function () {
      var u = normOwner((document.getElementById("kgmF_user") || {}).value);
      if (!u) { state.formErr = "请先填写用户名"; renderModal(); return; }
      document.getElementById("kgmF_slug").value = u + "/nce-flux2-klein-image-gen";
    });
    bind("kgmFillVid", function () {
      var u = normOwner((document.getElementById("kgmF_user") || {}).value);
      if (!u) { state.formErr = "请先填写用户名"; renderModal(); return; }
      document.getElementById("kgmF_vslug").value = u + "/nce-video-gen";
    });

    mask.querySelectorAll("button[data-act]").forEach(function (btn) {
      btn.onclick = function () {
        var id = btn.dataset.id;
        var act = btn.dataset.act;
        var acc = (d.accounts || []).find(function (x) { return x.id === id; });
        if (act === "switch") doSwitch(id);
        else if (act === "verify") doVerify(id);
        else if (act === "edit") { state.view = "form"; state.editAcc = acc || null; state.formErr = ""; renderModal(); }
        else if (act === "remove") doRemove(id, (acc && acc.label) || id);
      };
    });
    mask.querySelectorAll("button[data-imp]").forEach(function (btn) {
      btn.onclick = function () {
        var idx = parseInt(btn.dataset.imp, 10);
        submitImportFile(state.candidates[idx]);
      };
    });
  }

  async function openManager(view) {
    state.modalOpen = true;
    state.view = view || "list";
    state.formErr = "";
    state.editAcc = null;
    await refresh(false);
    renderModal();
  }
  function closeManager() {
    state.modalOpen = false;
    renderModal();
  }
  async function openImport() {
    state.view = "import";
    state.formErr = "";
    state.candLoading = true;
    renderModal();
    var r = await api("/api/studio/accounts/detect?t=" + Date.now());
    state.candidates = (r && r.candidates) || [];
    state.candLoading = false;
    renderModal();
  }

  async function saveForm() {
    var val = function (id) { var e = document.getElementById(id); return e ? e.value.trim() : ""; };
    var payload = {
      label: val("kgmF_label"),
      username: val("kgmF_user"),
      token: val("kgmF_token"),
      key: val("kgmF_key"),
      kernel_slug: val("kgmF_slug"),
      video_kernel_slug: val("kgmF_vslug")
    };
    var url = "/api/studio/account/add";
    if (state.editAcc) { url = "/api/studio/account/update"; payload.id = state.editAcc.id; }
    else { payload.activate = !!(document.getElementById("kgmF_act") || {}).checked; }
    var r = await api(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
    if (!r || !r.ok) {
      state.formErr = (r && r.err) || "保存失败";
      renderModal();
      return;
    }
    state.view = "list";
    state.editAcc = null;
    state.formErr = "";
    setMsg("✓ " + (r.msg || "已保存") + (r.warning ? ("（" + r.warning + "）") : ""), false);
    await refresh(true);
    renderModal();
  }

  async function submitImportFile(c) {
    if (!c) return;
    var val = function (id) { var e = document.getElementById(id); return e ? e.value.trim() : ""; };
    var u = val("kgmI_user") || c.username || "";
    if (!u) { state.formErr = "access_token 不含用户名，请先在下方的「用户名」框填入后再导入"; renderModal(); return; }
    var r = await api("/api/studio/account/import", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        path: c.path, username: u, label: val("kgmI_label"),
        kernel_slug: val("kgmI_slug"), video_kernel_slug: val("kgmI_vslug"),
        overwrite: !!(document.getElementById("kgmI_ow") || {}).checked,
        activate: !!(document.getElementById("kgmI_act") || {}).checked
      })
    });
    if (!r || !r.ok) { state.formErr = (r && r.err) || "导入失败"; renderModal(); return; }
    state.view = "list";
    state.formErr = "";
    setMsg("✓ " + (r.msg || "导入成功"), false);
    await refresh(true);
    renderModal();
  }

  async function startLoginImport() {
    var val = function (id) { var e = document.getElementById(id); return e ? e.value.trim() : ""; };
    var email = val("kgmL_email"), pwd = (document.getElementById("kgmL_pwd") || {}).value || "", label = val("kgmL_label");
    state.loginEmail = email;
    state.loginLabel = label;
    if (!email || !pwd) { state.formErr = "请填写 Kaggle 邮箱和密码"; renderModal(); return; }
    state.formErr = "";
    var r = await api("/api/studio/account/login-start", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email: email, password: pwd, label: label })
    });
    if (!r || !r.ok) { state.formErr = (r && r.err) || "启动自动登录失败"; renderModal(); return; }
    state.loginSt = r.status || { state: "logging_in", session_id: r.session_id, msg: "正在自动登录…" };
    renderModal();
    pollLoginImport();
  }
  async function submitLoginCode() {
    var code = ((document.getElementById("kgmL_code") || {}).value || "").trim();
    if (!code) { state.formErr = "请输入验证码"; renderModal(); return; }
    state.formErr = "";
    var r = await api("/api/studio/account/login-code", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: (state.loginSt && state.loginSt.session_id) || "", code: code })
    });
    if (!r || !r.ok) { state.formErr = (r && r.err) || "提交验证码失败"; renderModal(); return; }
    state.loginSt = r.status || { state: "logging_in", msg: "正在校验验证码…" };
    renderModal();
    pollLoginImport();
  }
  async function cancelLoginImport() {
    if (state.loginTimer) { clearInterval(state.loginTimer); state.loginTimer = null; }
    await api("/api/studio/account/login-cancel", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    state.loginSt = { state: "cancelled", msg: "已取消" };
    renderModal();
  }
  function pollLoginImport() {
    if (state.loginTimer) clearInterval(state.loginTimer);
    state.loginTimer = setInterval(async function () {
      var st = await api("/api/studio/account/login-status?t=" + Date.now());
      if (!st || !st.ok) return;
      var prev = (state.loginSt || {}).state;
      state.loginSt = st;
      if (st.state === "done" || st.state === "failed" || st.state === "captcha_required" || st.state === "cancelled" || st.state === "idle") {
        clearInterval(state.loginTimer);
        state.loginTimer = null;
        if (st.state === "done") {
          setMsg("✓ " + (st.msg || "账号已录入"), false);
          await refresh(true);
        }
        if (state.modalOpen) renderModal();
      } else if (prev !== st.state && state.modalOpen) {
        renderModal();
      }
    }, 1800);
  }

  async function submitImportText() {
    var val = function (id) { var e = document.getElementById(id); return e ? e.value.trim() : ""; };
    var raw = val("kgmI_raw");
    if (!raw) { state.formErr = "请粘贴 kaggle.json 原文或 KGAT_ API Token"; renderModal(); return; }
    var r = await api("/api/studio/account/import", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        raw_text: raw, username: val("kgmI_user"), label: val("kgmI_label"),
        kernel_slug: val("kgmI_slug"), video_kernel_slug: val("kgmI_vslug"),
        overwrite: !!(document.getElementById("kgmI_ow") || {}).checked,
        activate: !!(document.getElementById("kgmI_act") || {}).checked
      })
    });
    if (!r || !r.ok) { state.formErr = (r && r.err) || "导入失败"; renderModal(); return; }
    state.view = "list";
    state.formErr = "";
    setMsg("✓ " + (r.msg || "导入成功"), false);
    await refresh(true);
    renderModal();
  }

  async function doSwitch(id) {
    setMsg("切换中…", false);
    var r = await api("/api/studio/account/switch", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: id })
    });
    if (r && r.ok) setMsg("✓ " + (r.msg || "已切换") + (r.warning ? ("（" + r.warning + "）") : ""), false);
    else setMsg("✗ " + ((r && r.err) || "切换失败"), true);
    await refresh(true);
    if (state.modalOpen) renderModal();
    setTimeout(function () { if (!state.modalOpen) setMsg("", false); }, 5000);
  }

  async function doVerify(id) {
    setMsg("正在验证 " + id + " …", false);
    var r = await api("/api/studio/account/verify", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: id })
    });
    if (r && r.ok) setMsg("✓ " + id + "：" + (r.msg || "凭证有效") + (r.kernel_msg ? (" · " + r.kernel_msg) : ""), false);
    else setMsg("✗ " + id + "：" + ((r && r.err) || "验证失败"), true);
    await refresh(true);
    if (state.modalOpen) renderModal();
  }

  async function doSync() {
    setMsg("同步凭证中…", false);
    var r = await api("/api/studio/account/sync", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ force: true })
    });
    setMsg((r && r.ok ? "✓ " : "✗ ") + ((r && (r.msg || r.err)) || "操作失败"), !(r && r.ok));
    await refresh(true);
    if (state.modalOpen) renderModal();
  }

  async function doLogout() {
    if (!window.confirm("确定退出当前 Kaggle 账号吗？\n\n退出后生图系统与视频工坊都将处于未登录状态，活跃凭证会被清空（账号记录保留，可随时一键切换登录）。")) return;
    var r = await api("/api/studio/account/logout", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    setMsg((r && r.ok ? "✓ " : "✗ ") + ((r && (r.msg || r.err)) || "退出失败"), !(r && r.ok));
    await refresh(true);
    if (state.modalOpen) renderModal();
  }

  async function doRemove(id, label) {
    if (!window.confirm("确定删除账号「" + label + "」？此操作不可撤销。")) return;
    var r = await api("/api/studio/account/remove", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: id })
    });
    setMsg((r && r.ok ? "✓ " : "✗ ") + ((r && (r.msg || r.err)) || "删除失败"), !(r && r.ok));
    await refresh(true);
    if (state.modalOpen) renderModal();
  }

  async function refresh(forceNotify) {
    try {
      var r = await fetch("/api/studio/accounts?t=" + Date.now());
      var d = await r.json();
      var changed = forceNotify || state.revision !== d.revision || state.active !== d.active;
      state.data = d;
      state.revision = d.revision;
      state.active = d.active;
      renderBar();
      if (state.modalOpen && state.view === "list") renderModal();
      if (changed && typeof window.onKgAccountChanged === "function") {
        window.onKgAccountChanged(d);
      }
    } catch (e) {
      state.data = null;
      renderBar();
    }
  }

  window.KG_ACCOUNT_BAR = {
    refresh: refresh,
    openManager: openManager,
    closeManager: closeManager,
    get: function () { return state.data; }
  };
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", function () { refresh(true); });
  } else {
    refresh(true);
  }
  setInterval(function () { refresh(false); }, 5000);
})();
