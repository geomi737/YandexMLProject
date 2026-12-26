(function () {
  const DATA = window.RESEARCH_DATA;
  const ACT = window.ACTIVATION_DATA;
  if (!DATA) return;

  const SVG_NS = "http://www.w3.org/2000/svg";
  const fmt = (n, d = 2) => Number(n).toFixed(d).replace(".", ",");
  const fmtSign = (n, d = 2) => (n >= 0 ? "+" : "−") + Math.abs(n).toFixed(d).replace(".", ",");

  const COLORS = {
    accent: "#28627b",
    accentMid: "#8baeb9",
    navy: "#274765",
    orange: "#ac6538",
    ochre: "#b88a32",
    line: "#dce1e4",
    grid: "#eef2f4",
    ink: "#222629",
    muted: "#717a80",
    hub: "#f5ecd6",
    hubBorder: "#d8b878",
  };

  function el(tag, attrs = {}, parent = null) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      node.setAttribute(k, v);
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  function accuracyColor(val) {
    if (val >= 80) return "#28627b";
    if (val >= 70) return "#5b899c";
    if (val >= 55) return "#b88a32";
    return "#ac6538";
  }

  // ===== Shared Tooltip =====
  const tooltip = document.getElementById("chart-tooltip");
  function showTip(evt, title, html) {
    tooltip.innerHTML = `<div class="tt-title">${title}</div><div>${html}</div>`;
    tooltip.classList.add("is-visible");
    moveTip(evt);
  }
  function moveTip(evt) {
    const pad = 14;
    const rect = tooltip.getBoundingClientRect();
    let x = evt.clientX + pad;
    let y = evt.clientY - rect.height - 10;
    if (x + rect.width > window.innerWidth - 12) x = evt.clientX - rect.width - pad;
    if (y < 10) y = evt.clientY + pad;
    tooltip.style.left = `${x}px`;
    tooltip.style.top = `${y}px`;
  }
  function hideTip() {
    tooltip.classList.remove("is-visible");
  }
  window.addEventListener("scroll", hideTip, { passive: true });
  document.addEventListener("click", (e) => {
    if (!e.target.closest("svg")) hideTip();
  });

  // ===== Reading Progress Bar =====
  const progressBar = document.getElementById("reading-progress");
  function updateProgress() {
    const doc = document.documentElement;
    const max = doc.scrollHeight - doc.clientHeight;
    const pct = max > 0 ? Math.min(100, Math.max(0, (window.scrollY / max) * 100)) : 0;
    progressBar.style.width = `${pct}%`;
  }
  window.addEventListener("scroll", updateProgress, { passive: true });
  updateProgress();

  // ===== Hero Pause/Play =====
  const heroFrame = document.getElementById("hero-frame");
  const heroToggle = document.getElementById("hero-toggle");
  if (heroToggle && heroFrame) {
    heroToggle.addEventListener("click", () => {
      const paused = heroFrame.classList.toggle("is-paused");
      heroToggle.setAttribute("aria-pressed", String(paused));
      heroToggle.textContent = paused ? "Возобновить" : "Пауза";
    });
  }

  // ===== Distill-style Footnotes =====
  const FOOTNOTES = {
    "fn-order": {
      title: "Примечание 1 · Разбиение по группам",
      body: "Все 3 431 вырезки сгруппированы по 1 331 букету: ни один букет не попадает одновременно в обучающую и валидационную части фолда."
    },
    "fn-pad": {
      title: "Примечание 2 · Цвет полей",
      body: "В трёхфолдовой схеме поля заполняются RGB <code>(124, 116, 104)</code>, а в пятифолдовой схеме использован нейтральный серый <code>(128, 128, 128)</code>."
    },
    "fn-bootstrap": {
      title: "Примечание 3 · Групповой бутстреп",
      body: "В каждой из 10 000 выборок пересемплируются целиком 1 331 букет с возвращением (а не отдельные вырезки). Это честно учитывает корреляцию между двумя кропами одного букета."
    }
  };
  const fnPop = document.getElementById("fn-pop");
  let activeFnBtn = null;

  function openFn(btn) {
    const item = FOOTNOTES[btn.dataset.fn];
    if (!item) return;
    fnPop.innerHTML = `<div class="fn-head">${item.title}</div><div>${item.body}</div>`;
    fnPop.classList.add("is-open");
    const r = btn.getBoundingClientRect();
    const pr = fnPop.getBoundingClientRect();
    let left = Math.max(12, Math.min(window.innerWidth - pr.width - 12, r.left - pr.width / 2));
    let top = r.bottom + 8;
    if (top + pr.height > window.innerHeight - 12) top = r.top - pr.height - 8;
    fnPop.style.left = `${left}px`;
    fnPop.style.top = `${top}px`;
    if (activeFnBtn) activeFnBtn.setAttribute("aria-expanded", "false");
    btn.setAttribute("aria-expanded", "true");
    activeFnBtn = btn;
  }
  function closeFn() {
    fnPop.classList.remove("is-open");
    if (activeFnBtn) activeFnBtn.setAttribute("aria-expanded", "false");
    activeFnBtn = null;
  }
  document.querySelectorAll(".fn-mark").forEach((btn) => {
    btn.addEventListener("mouseenter", () => openFn(btn));
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (activeFnBtn === btn) closeFn();
      else openFn(btn);
    });
  });
  document.addEventListener("click", (e) => {
    if (!fnPop.contains(e.target) && !e.target.classList.contains("fn-mark")) closeFn();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeFn();
  });

  // ===== Copy Buttons =====
  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = document.getElementById(btn.dataset.copy);
      if (!target) return;
      try {
        await navigator.clipboard.writeText(target.textContent.trim());
        btn.textContent = "Скопировано";
        setTimeout(() => (btn.textContent = "Копировать"), 1500);
      } catch {
        btn.textContent = "Выделите вручную";
      }
    });
  });

  // ===== 1. Class Distribution & Recall Delta Chart =====
  const classSvg = document.getElementById("chart-classes");
  const classTitle = document.getElementById("class-chart-title");
  function renderClassChart(mode = "count") {
    classSvg.innerHTML = "";
    const W = 560, H = 610, ml = 128, mr = 46, mt = 10, mb = 32;
    const pw = W - ml - mr, ph = H - mt - mb;
    const rows = [...DATA.classes].sort((a, b) =>
      mode === "count" ? b.count - a.count : b.priorDelta - a.priorDelta
    );
    classTitle.textContent =
      mode === "count"
        ? "Распределение классов в train (n = 3 431)"
        : "Изменение полноты от поправки частот (τ = 0,875), п.п.";

    const step = ph / rows.length;
    const bh = step * 0.68;

    if (mode === "count") {
      const maxV = 500;
      [0, 100, 200, 300, 400, 500].forEach((t) => {
        const x = ml + (t / maxV) * pw;
        el("line", { x1: x, y1: mt, x2: x, y2: mt + ph, stroke: COLORS.grid, "stroke-width": 1 }, classSvg);
        const lbl = el("text", { x, y: H - 10, "text-anchor": "middle", "font-size": 10.5, fill: COLORS.muted }, classSvg);
        lbl.textContent = t;
      });
      rows.forEach((r, i) => {
        const y = mt + i * step + (step - bh) / 2;
        const w = (r.count / maxV) * pw;
        const barColor = i === 0 ? COLORS.navy : i === rows.length - 1 ? COLORS.orange : COLORS.accent;
        const rect = el("rect", { x: ml, y, width: w, height: bh, rx: 1.5, fill: barColor, opacity: 0.9, style: "cursor:pointer" }, classSvg);
        const lbl = el("text", {
          x: ml - 8, y: y + bh / 2 + 3.5, "text-anchor": "end", "font-size": 11,
          fill: i === 0 || i === rows.length - 1 ? COLORS.ink : "#475157",
          "font-weight": i === 0 || i === rows.length - 1 ? 600 : 400
        }, classSvg);
        lbl.textContent = r.name;
        const val = el("text", { x: ml + w + 5, y: y + bh / 2 + 3.5, "font-size": 10, fill: COLORS.muted }, classSvg);
        val.textContent = r.count;
        rect.addEventListener("mousemove", (e) => {
          showTip(e, `${r.name} (${r.slug})`, `Вырезок: <b>${r.count}</b> (${r.stdCount} std · ${r.newCount} new)<br/>Финал BA: <b>${fmt(r.recFinal, 1)}%</b><br/>Дельта от поправки частот: <b>${fmtSign(r.priorDelta, 1)} п.п.</b>`);
        });
        rect.addEventListener("mouseleave", hideTip);
      });
    } else {
      const minV = -10, maxV = 10;
      const sx = (v) => ml + ((v - minV) / (maxV - minV)) * pw;
      [-10, -5, 0, 5, 10].forEach((t) => {
        const x = sx(t);
        el("line", { x1: x, y1: mt, x2: x, y2: mt + ph, stroke: t === 0 ? COLORS.navy : COLORS.grid, "stroke-width": t === 0 ? 1.2 : 1 }, classSvg);
        const lbl = el("text", { x, y: H - 10, "text-anchor": "middle", "font-size": 10.5, fill: COLORS.muted }, classSvg);
        lbl.textContent = t === 0 ? "0" : (t > 0 ? `+${t}` : `−${Math.abs(t)}`);
      });
      rows.forEach((r, i) => {
        const y = mt + i * step + (step - bh) / 2;
        const x0 = sx(0), x1 = sx(r.priorDelta);
        const rect = el("rect", {
          x: Math.min(x0, x1), y, width: Math.max(1.5, Math.abs(x1 - x0)), height: bh, rx: 1.5,
          fill: r.priorDelta > 0 ? COLORS.accent : r.priorDelta < 0 ? COLORS.orange : "#c3d1d9", style: "cursor:pointer"
        }, classSvg);
        const lbl = el("text", { x: ml - 8, y: y + bh / 2 + 3.5, "text-anchor": "end", "font-size": 11, fill: "#475157" }, classSvg);
        lbl.textContent = r.name;
        if (Math.abs(r.priorDelta) >= 1.4) {
          const val = el("text", {
            x: r.priorDelta >= 0 ? x1 + 5 : x1 - 5, y: y + bh / 2 + 3.5,
            "text-anchor": r.priorDelta >= 0 ? "start" : "end", "font-size": 9.8,
            fill: r.priorDelta >= 0 ? COLORS.accent : COLORS.orange
          }, classSvg);
          val.textContent = fmtSign(r.priorDelta, 1);
        }
        rect.addEventListener("mousemove", (e) => {
          showTip(e, `${r.name} (n = ${r.count})`, `Без поправки: <b>${fmt(r.recNoPrior, 1)}%</b><br/>С поправкой: <b>${fmt(r.recFinal, 1)}%</b><br/>Дельта: <b>${fmtSign(r.priorDelta, 1)} п.п.</b>`);
        });
        rect.addEventListener("mouseleave", hideTip);
      });
    }
  }
  renderClassChart("count");
  document.querySelectorAll("[data-class-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-class-mode]").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      renderClassChart(btn.dataset.classMode);
    });
  });

  // ===== 2. Interactive 5-Fold / 3-Fold Split Chart =====
  const foldSvg = document.getElementById("chart-folds");
  const foldTitle = document.getElementById("fold-chart-title");
  const foldDetailCard = document.getElementById("fold-detail-card");
  let activeFoldScheme = "5";
  let activeFoldIdx = 0;

  function renderFoldDetail(scheme, fIdx) {
    const arr = DATA.foldSplits[scheme];
    const f = arr.find((x) => x.fold === fIdx) || arr[0];
    const trainCrops = DATA.meta.totalCrops - f.totalCount;
    const trainBqts = DATA.meta.totalBouquets - f.bouquets;
    foldDetailCard.innerHTML = `
      <strong>${scheme}-фолдовая схема · Фолд ${f.fold}</strong><br/>
      Валидация: <b>${f.totalCount}</b> вырезок (<b>${f.bouquets}</b> букетов: ${f.stdCount} std · ${f.newCount} new)<br/>
      Обучение: <b>${trainCrops}</b> вырезок (<b>${trainBqts}</b> букетов) · Пересечение букетов: <b>0</b>
    `;
  }

  function renderFoldSplit(scheme = "5") {
    activeFoldScheme = String(scheme);
    const arr = DATA.foldSplits[activeFoldScheme];
    foldTitle.textContent = `${scheme}-фолдовый сплит по источникам`;
    foldSvg.innerHTML = "";
    const W = 380, H = 280, ml = 44, mr = 14, mt = 18, mb = 34;
    const pw = W - ml - mr, ph = H - mt - mb;
    const maxV = scheme === "5" ? 820 : 1320;
    const ticks = scheme === "5" ? [0, 200, 400, 600, 800] : [0, 300, 600, 900, 1200];
    ticks.forEach((t) => {
      const y = mt + ph - (t / maxV) * ph;
      el("line", { x1: ml, y1: y, x2: W - mr, y2: y, stroke: COLORS.grid }, foldSvg);
      const tx = el("text", { x: ml - 7, y: y + 3.5, "text-anchor": "end", "font-size": 10.5, fill: COLORS.muted }, foldSvg);
      tx.textContent = t;
    });
    const slot = pw / arr.length;
    const bw = Math.min(72, slot * 0.56);
    if (!arr.some((x) => x.fold === activeFoldIdx)) activeFoldIdx = 0;

    arr.forEach((f, i) => {
      const x = ml + i * slot + (slot - bw) / 2;
      const hStd = (f.stdCount / maxV) * ph;
      const hNew = (f.newCount / maxV) * ph;
      const yStd = mt + ph - hStd;
      const yNew = yStd - hNew;
      const isSel = f.fold === activeFoldIdx;
      const g = el("g", { style: "cursor:pointer" }, foldSvg);
      if (isSel) {
        el("rect", { x: x - 4, y: yNew - 4, width: bw + 8, height: hStd + hNew + 8, rx: 4, fill: "none", stroke: COLORS.orange, "stroke-width": 1.6, "stroke-dasharray": "3 2" }, g);
      }
      el("rect", { x, y: yStd, width: bw, height: hStd, fill: COLORS.navy, opacity: isSel ? 1 : 0.85 }, g);
      el("rect", { x, y: yNew, width: bw, height: hNew, fill: COLORS.accentMid, rx: 1.5, opacity: isSel ? 1 : 0.85 }, g);
      const topLbl = el("text", { x: x + bw / 2, y: yNew - 7, "text-anchor": "middle", "font-size": 10.5, fill: COLORS.ink, "font-weight": 600 }, foldSvg);
      topLbl.textContent = f.totalCount;
      const xl = el("text", { x: x + bw / 2, y: H - 12, "text-anchor": "middle", "font-size": 11, fill: isSel ? COLORS.orange : COLORS.muted, "font-weight": isSel ? 600 : 400 }, foldSvg);
      xl.textContent = `Фолд ${f.fold}`;
      g.addEventListener("click", () => {
        activeFoldIdx = f.fold;
        renderFoldSplit(activeFoldScheme);
      });
      g.addEventListener("mousemove", (e) => {
        showTip(e, `${scheme} фолдов · Фолд ${f.fold}`, `Вырезок: <b>${f.totalCount}</b> · Букетов: <b>${f.bouquets}</b><br/>Standard: <b>${f.stdCount}</b> · New: <b>${f.newCount}</b>`);
      });
      g.addEventListener("mouseleave", hideTip);
    });
    renderFoldDetail(activeFoldScheme, activeFoldIdx);
  }
  renderFoldSplit("5");
  document.querySelectorAll("[data-fold-scheme]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-fold-scheme]").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      renderFoldSplit(btn.dataset.foldScheme);
    });
  });

  // ===== 3. Interactive Sensitivity Lab (Split Curtain + 0–100% Colored Bars) =====
  const VIEW_LABELS = {
    base: "База",
    gray: "Без цвета",
    center: "Только центр",
    edge: "Только края",
    halfcolor: "½ насыщенности",
    dark: "Темнее ×0,8",
    light: "Светлее ×1,2",
  };
  const VIEW_NOTES = {
    base: "Эталонная вырезка: 73,59% BA на standard и 87,91% на new_bouquet. Переключайте возмущения или двигайте шторку на фото.",
    gray: "Обесцвечивание по яркости RGB обрушивает BA с 82,81% до 47,46% (−35,35 п.п.) и меняет половину предсказаний на тесте. Цвет лепестков — ключевой признак.",
    center: "Маскирование периферии (оставлено ~36% центральной площади) роняет BA до 52,69%. Края лепестков и переход к фону несут форму цветка.",
    edge: "Если закрыть центр и оставить только края (~36% площади), BA падает лишь на 2,0 п.п. (до 80,82%)! Периферия информативнее центра.",
    halfcolor: "Снижение насыщенности вдвое снижает BA на 3,34 п.п. (до 79,47%). Модель чувствительна к оттенку, а не только к геометрии.",
    dark: "Уменьшение яркости (×0,8) почти не влияет: 82,85% против 82,81% — аугментация ColorJitter сработала отлично.",
    light: "Увеличение яркости (×1,2) даёт умеренное снижение −0,93 п.п. (до 81,88%) из-за засветки светлых лепестков."
  };

  const viewViewport = document.getElementById("view-viewport");
  const splitSlider = document.getElementById("split-slider");
  const splitBadgeRight = document.getElementById("split-badge-right");
  const viewRanking = document.getElementById("view-ranking");
  let activeView = "base";

  function setMeter(fillId, val) {
    const node = document.getElementById(fillId);
    if (!node) return;
    node.style.width = `${Math.max(0, Math.min(100, val))}%`;
    if (fillId !== "m-flip-val" && fillId !== "m-flip-test") {
      node.style.backgroundColor = accuracyColor(val);
    }
  }

  function selectView(v) {
    activeView = v;
    document.querySelectorAll("#view-pills .view-pill").forEach((p) => {
      p.classList.toggle("is-active", p.dataset.view === v);
    });
    document.querySelectorAll("#view-ranking .vr-row").forEach((r) => {
      r.classList.toggle("is-active", r.dataset.view === v);
    });
    viewViewport.setAttribute("data-view", v);
    splitBadgeRight.textContent = VIEW_LABELS[v] || v;

    const item = DATA.diagViews.find((d) => d.view === v);
    if (!item) return;
    document.getElementById("m-all-val").textContent = `${fmt(item.allBa, 2)}%`;
    document.getElementById("m-std-val").textContent = `${fmt(item.stdBa, 2)}%`;
    document.getElementById("m-new-val").textContent = `${fmt(item.newBa, 2)}%`;
    setMeter("m-all-fill", item.allBa);
    setMeter("m-std-fill", item.stdBa);
    setMeter("m-new-fill", item.newBa);

    document.getElementById("view-flip").textContent = `${fmt(item.allFlip, 1)}%`;
    document.getElementById("view-test-flip").textContent = `${fmt(item.testFlip, 1)}%`;
    setMeter("m-flip-val", item.allFlip);
    setMeter("m-flip-test", item.testFlip);
    document.getElementById("view-fixed").textContent = `Исправлено: ${item.fixed}`;
    document.getElementById("view-broken").textContent = `Сломано: ${item.broken}`;
    document.getElementById("view-note").textContent = VIEW_NOTES[v] || "";
  }

  // Render mini ranking bars
  const sortedViews = [...DATA.diagViews].sort((a, b) => b.allBa - a.allBa);
  viewRanking.innerHTML = sortedViews.map((d) => `
    <button type="button" class="vr-row ${d.view === "base" ? "is-active" : ""}" data-view="${d.view}">
      <span>${VIEW_LABELS[d.view] || d.view}</span>
      <span class="meter-track thin"><span class="meter-fill" style="width:${d.allBa}%;background:${accuracyColor(d.allBa)};display:block;"></span></span>
      <span class="vr-val">${fmt(d.allBa, 1)}%</span>
    </button>
  `).join("");
  viewRanking.querySelectorAll(".vr-row").forEach((r) => {
    r.addEventListener("click", () => selectView(r.dataset.view));
  });
  document.querySelectorAll("#view-pills .view-pill").forEach((pill) => {
    pill.addEventListener("click", () => selectView(pill.dataset.view));
  });
  splitSlider.addEventListener("input", () => {
    viewViewport.style.setProperty("--split", `${splitSlider.value}%`);
  });
  document.querySelectorAll("#view-flower-picker .flower-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.querySelectorAll("#view-flower-picker .flower-chip").forEach((c) => c.classList.remove("is-active"));
      chip.classList.add("is-active");
      document.getElementById("view-img-orig").src = chip.dataset.img;
      document.getElementById("view-img-pert").src = chip.dataset.img;
    });
  });
  selectView("base");

  // ===== 4. Pancake-Style Real Activation Maps (v4: CAM + stage notes + default s4) =====
  if (ACT) {
    let actArch = "r18";
    let actFlower = "dahlia";
    let actMode = "cam";
    let actStageIdx = 5;

    function actColor(v) {
      const t = v / 255;
      if (t < 0.35) {
        const k = t / 0.35;
        return [Math.round(18 + k * 22), Math.round(32 + k * 66), Math.round(44 + k * 79)];
      } else if (t < 0.7) {
        const k = (t - 0.35) / 0.35;
        return [Math.round(40 + k * 155), Math.round(98 + k * 78), Math.round(123 + k * 16)];
      } else {
        const k = (t - 0.7) / 0.3;
        return [Math.round(195 + k * 57), Math.round(176 + k * 68), Math.round(139 + k * 90)];
      }
    }

    function drawGridToCanvas(canvas, grid) {
      const { gh, gw, v } = grid;
      canvas.width = gw;
      canvas.height = gh;
      const ctx = canvas.getContext("2d");
      const img = ctx.createImageData(gw, gh);
      for (let i = 0; i < v.length; i++) {
        const [r, g, b] = actColor(v[i]);
        const o = i * 4;
        img.data[o] = r;
        img.data[o + 1] = g;
        img.data[o + 2] = b;
        img.data[o + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
    }

    function buildCellGridSvg(h, w) {
      if (h > 14 || w > 14) return "";
      let lines = "";
      for (let i = 1; i < w; i++) {
        const x = (i / w) * 100;
        lines += `<line x1="${x}" y1="0" x2="${x}" y2="100" stroke="rgba(255,255,255,0.38)" stroke-width="0.6"/>`;
      }
      for (let j = 1; j < h; j++) {
        const y = (j / h) * 100;
        lines += `<line x1="0" y1="${y}" x2="100" y2="${y}" stroke="rgba(255,255,255,0.38)" stroke-width="0.6"/>`;
      }
      return `<svg class="li-cell-grid" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">${lines}</svg>`;
    }

    const flowerBtns = document.getElementById("act-flower-btns");
    flowerBtns.innerHTML = ACT.specimens.map((s, i) => `
      <button type="button" class="${i === 0 ? "is-active" : ""}" data-act-flower="${s.slug}">${s.name}</button>
    `).join("");
    flowerBtns.querySelectorAll("button").forEach((b) => {
      b.addEventListener("click", () => {
        flowerBtns.querySelectorAll("button").forEach((x) => x.classList.remove("is-active"));
        b.classList.add("is-active");
        actFlower = b.dataset.actFlower;
        renderActivations();
      });
    });

    function slabSize(h) {
      if (h >= 112) return 76;
      if (h >= 56) return 68;
      if (h >= 28) return 58;
      if (h >= 14) return 48;
      if (h >= 7) return 38;
      return 28;
    }

    function renderStack(containerId, sideKey, archSpec) {
      const wrap = document.getElementById(containerId);
      const dataMap = archSpec[sideKey][actFlower];
      wrap.innerHTML = "";
      archSpec.stages.forEach((st, idx) => {
        const item = dataMap[st.id];
        const sz = slabSize(item.h);
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "pancake-layer" + (idx === actStageIdx ? " is-active" : "");
        btn.innerHTML = `
          <div class="pancake-slab-wrap">
            <div class="pancake-slab" style="width:${sz}px;height:${sz}px;">
              <canvas></canvas>
            </div>
          </div>
          <div class="pancake-meta">
            <div class="pancake-op">${sideKey === "std" ? st.stdOp : st.oursOp}</div>
            <div class="pancake-dim ${item.h <= 4 ? "is-small" : ""}">${item.h}×${item.w} · ${item.c} кан.</div>
          </div>
        `;
        const grid = (actMode === "cam" && item.cam) ? item.cam : (actMode === "ch" ? item.topCh[0] : item.l2);
        drawGridToCanvas(btn.querySelector("canvas"), grid);
        btn.addEventListener("click", () => {
          actStageIdx = idx;
          document.getElementById("layer-slider").value = idx;
          renderActivations();
        });
        wrap.appendChild(btn);
      });
    }

    function renderInspector(archSpec) {
      const st = archSpec.stages[actStageIdx];
      const stdItem = archSpec.std[actFlower][st.id];
      const oursItem = archSpec.ours[actFlower][st.id];
      const specObj = ACT.specimens.find((s) => s.slug === actFlower);
      const showOverlay = document.getElementById("li-overlay-check").checked;

      document.getElementById("li-std-title").textContent = `До: ${st.stdOp}`;
      document.getElementById("li-std-meta").textContent = `${stdItem.h}×${stdItem.w} · ${stdItem.c} кан.`;
      document.getElementById("li-ours-title").textContent = `После: ${st.oursOp}`;
      document.getElementById("li-ours-meta").textContent = `${oursItem.h}×${oursItem.w} · ${oursItem.c} кан.`;

      const ratio = (oursItem.h * oursItem.w) / (stdItem.h * stdItem.w);
      document.getElementById("li-gain-val").textContent = `${fmt(ratio, ratio === Math.round(ratio) ? 0 : 1)}×`;
      document.getElementById("li-gain-sub").textContent = `${oursItem.h * oursItem.w} против ${stdItem.h * stdItem.w} клеток`;
      document.getElementById("li-stage-note").textContent = st.note || "";
      document.getElementById("layer-readout").textContent = `${st.label} · ${stdItem.h}×${stdItem.w} против ${oursItem.h}×${oursItem.w}`;

      const stdProbEl = document.getElementById("li-std-prob");
      const oursProbEl = document.getElementById("li-ours-prob");
      if (stdItem.probTrue !== undefined && oursItem.probTrue !== undefined) {
        stdProbEl.innerHTML = `Уверенность в «${specObj.name}»: <strong>${fmt(stdItem.probTrue, 1)}%</strong>`;
        oursProbEl.innerHTML = `Уверенность в «${specObj.name}»: <strong>${fmt(oursItem.probTrue, 1)}%</strong>`;
      } else {
        stdProbEl.textContent = (actMode === "cam" && !stdItem.cam) ? "На промежуточном слое показана энергия L2" : "";
        oursProbEl.textContent = "";
      }

      const fillBox = (boxId, item) => {
        const box = document.getElementById(boxId);
        if (actMode === "ch") {
          box.className = "li-canvas-box grid4";
          box.innerHTML = item.topCh.map((chObj) => `
            <div class="li-canvas-cell">
              <canvas></canvas>
              <span>ch ${chObj.ch}</span>
            </div>
          `).join("");
          box.querySelectorAll("canvas").forEach((cv, ci) => drawGridToCanvas(cv, item.topCh[ci]));
        } else {
          const grid = (actMode === "cam" && item.cam) ? item.cam : item.l2;
          box.className = "li-canvas-box";
          box.innerHTML = `<canvas></canvas>${buildCellGridSvg(item.h, item.w)}<img class="li-photo-overlay ${showOverlay ? "" : "is-hidden"}" src="${specObj.img}" alt="" />`;
          drawGridToCanvas(box.querySelector("canvas"), grid);
        }
      };
      fillBox("li-std-canvas-box", stdItem);
      fillBox("li-ours-canvas-box", oursItem);
    }

    function renderActivations() {
      const archSpec = ACT.archs[actArch];
      document.getElementById("act-arch-summary").textContent = archSpec.subtitle;
      document.getElementById("act-std-badge").textContent = archSpec.stdBaNote;
      document.getElementById("act-ours-badge").textContent = archSpec.oursBaNote;
      renderStack("pancake-std", "std", archSpec);
      renderStack("pancake-ours", "ours", archSpec);
      renderInspector(archSpec);
    }

    document.querySelectorAll("[data-arch]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-arch]").forEach((b) => b.classList.remove("is-active"));
        btn.classList.add("is-active");
        actArch = btn.dataset.arch;
        renderActivations();
      });
    });
    document.querySelectorAll("[data-act-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-act-mode]").forEach((b) => b.classList.remove("is-active"));
        btn.classList.add("is-active");
        actMode = btn.dataset.actMode;
        renderActivations();
      });
    });
    document.getElementById("layer-slider").addEventListener("input", (e) => {
      actStageIdx = Number(e.target.value);
      renderActivations();
    });
    document.getElementById("li-overlay-check").addEventListener("change", () => renderActivations());
    renderActivations();
  }

  // ===== 5. Interactive Training Recipe (LR Timeline & Clean Batch 24+4) =====
  const lrSvg = document.getElementById("chart-lr-timeline");
  const PHASE_INFO = {
    warmup: {
      text: "Плавный разогрев шага обучения. Сеть без предобученных весов безопасно выстраивает базовые фильтры цвета и контуров без резких скачков градиента.",
      specs: [
        { lbl: "Шаг обучения", val: "1e-4 → 1e-3" },
        { lbl: "Смешивание", val: "Mixup + CutMix" },
        { lbl: "Эпохи", val: "1–80 (10%)" },
      ],
    },
    mix: {
      text: "Длинное косинусное затухание с сильной регуляризацией (weight decay 0,2, label smoothing 0,1). Смешивание картинок не даёт сети запомнить 3 431 вырезку наизусть.",
      specs: [
        { lbl: "Шаг обучения", val: "1e-3 → 2,7e-5" },
        { lbl: "Смешивание", val: "50 / 50 (β = 0,4)" },
        { lbl: "Эпохи", val: "81–740 (82,5%)" },
      ],
    },
    clean: {
      text: "Финишная калибровка на чистых фотографиях. Оба смешивания полностью выключены — именно здесь модели уточняют границы решений и выходят на пик BA.",
      specs: [
        { lbl: "Шаг обучения", val: "2,7e-5 → 1e-5" },
        { lbl: "Смешивание", val: "Выключено" },
        { lbl: "Эпохи", val: "741–800 (7,5%)" },
      ],
    },
  };

  function renderLrTimeline(phase = "warmup") {
    lrSvg.innerHTML = "";
    const W = 470, H = 175, ml = 42, mr = 14, mt = 14, mb = 28;
    const pw = W - ml - mr, ph = H - mt - mb;
    const sx = (ep) => ml + ((ep - 1) / 799) * pw;
    const sy = (lr) => mt + ph - (lr / 0.00108) * ph;

    [
      { key: "warmup", x1: 1, x2: 80, fill: "#edf5f8" },
      { key: "mix", x1: 80, x2: 740, fill: "#f4f7f8" },
      { key: "clean", x1: 740, x2: 800, fill: "#f5ecd6" },
    ].forEach((b) => {
      el("rect", {
        x: sx(b.x1), y: mt, width: sx(b.x2) - sx(b.x1), height: ph,
        fill: b.fill, opacity: phase === b.key ? 1 : 0.38,
        stroke: phase === b.key ? COLORS.accent : "none", "stroke-width": phase === b.key ? 1.2 : 0,
        style: "cursor:pointer"
      }, lrSvg).addEventListener("click", () => selectPhase(b.key));
    });

    const pts = [];
    for (let ep = 1; ep <= 800; ep += 8) {
      let lr;
      if (ep <= 80) {
        const t = ep / 80;
        lr = 0.0001 + (0.001 - 0.0001) * (0.5 - 0.5 * Math.cos(Math.PI * t));
      } else {
        const t = (ep - 80) / 720;
        lr = 0.00001 + (0.001 - 0.00001) * (0.5 + 0.5 * Math.cos(Math.PI * t));
      }
      pts.push(`${ep === 1 ? "M" : "L"}${sx(ep).toFixed(1)},${sy(lr).toFixed(1)}`);
    }
    el("path", { d: pts.join(" "), fill: "none", stroke: COLORS.navy, "stroke-width": 2.4 }, lrSvg);
    [0, 0.0005, 0.001].forEach((t) => {
      const y = sy(t);
      el("text", { x: ml - 6, y: y + 3.5, "text-anchor": "end", "font-size": 9.5, fill: COLORS.muted }, lrSvg).textContent = t === 0 ? "0" : t.toFixed(4);
    });
    [1, 80, 400, 740, 800].forEach((ep) => {
      el("text", { x: sx(ep), y: H - 8, "text-anchor": "middle", "font-size": 9.5, fill: COLORS.muted }, lrSvg).textContent = ep;
    });
  }

  function selectPhase(p) {
    document.querySelectorAll("#phase-pills .view-pill").forEach((b) => b.classList.toggle("is-active", b.dataset.phase === p));
    const info = PHASE_INFO[p];
    document.getElementById("phase-note").textContent = info.text;
    document.getElementById("phase-specs").innerHTML = info.specs.map((s) => `
      <div class="phase-spec-cell">
        <div class="phase-spec-lbl">${s.lbl}</div>
        <div class="phase-spec-val">${s.val}</div>
      </div>
    `).join("");
    renderLrTimeline(p);
  }
  document.querySelectorAll("#phase-pills .view-pill").forEach((b) => {
    b.addEventListener("click", () => selectPhase(b.dataset.phase));
  });
  selectPhase("warmup");

  // Clean letter-free Batch 24+4 visualizer
  const batchGrid = document.getElementById("batch-grid");
  const batchNote = document.getElementById("batch-note");
  function renderBatch(mode = "balanced") {
    const slots = mode === "uniform"
      ? [
          ...Array(11).fill({ cls: "freq", tip: "Частые виды" }),
          ...Array(11).fill({ cls: "mid", tip: "Средние виды" }),
          ...Array(2).fill({ cls: "rare", tip: "Редкие виды" }),
          ...Array(4).fill({ cls: "empty", tip: "Слот не используется" }),
        ]
      : [
          ...Array(5).fill({ cls: "freq", tip: "Частые виды" }),
          ...Array(11).fill({ cls: "mid", tip: "Средние виды" }),
          ...Array(8).fill({ cls: "rare", tip: "Редкие виды" }),
          ...Array(4).fill({ cls: "pseudo", tip: "Псевдовырезка" }),
        ];
    batchGrid.innerHTML = slots.map((s) => `<div class="batch-slot ${s.cls}" title="${s.tip}"></div>`).join("");
    batchNote.textContent = mode === "uniform"
      ? "При обычной выборке редкие виды теряются: около 2 примеров в батче против 11 у частых видов."
      : "Балансировщик поднимает долю редких видов в 4 раза, а 4 псевдовырезки добавляют новые ракурсы из обучающих букетов.";
  }
  renderBatch("balanced");
  document.querySelectorAll("[data-batch-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-batch-mode]").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      renderBatch(btn.dataset.batchMode);
    });
  });

  // ===== 6. Real Interactive 4-Filter Pseudo-Label Explorer =====
  const pseudoSvg = document.getElementById("chart-pseudo");
  const bqtOverlay = document.getElementById("bqt-overlay");
  const bqtImg = document.getElementById("bqt-img");
  const bqtCaption = document.getElementById("bqt-comp-caption");
  const filterState = { comp: true, votes: true, conf: true, nms: true };
  let activeBouquet = 0;
  let activeBoxId = 0;
  let showRejected = true;

  function calcIou(a, b) {
    const ix1 = Math.max(a.x, b.x), iy1 = Math.max(a.y, b.y);
    const ix2 = Math.min(a.x + a.w, b.x + b.w), iy2 = Math.min(a.y + a.h, b.y + b.h);
    const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
    if (inter === 0) return 0;
    return inter / Math.max(1e-6, a.w * a.h + b.w * b.h - inter);
  }

  function evaluateBoxes(boxes) {
    const drops = { comp: 0, votes: 0, conf: 0, nms: 0 };
    const statusMap = new Map();
    const survivors = [];

    boxes.forEach((b) => {
      const reasons = [];
      if (filterState.comp && !b.inComp) reasons.push("нет в составе букета");
      if (filterState.votes && b.votes < 4) reasons.push(`согласны ${b.votes}/4 учителей`);
      if (filterState.conf && (b.rawConf < 0.55 || b.allowedConf < 0.85)) {
        reasons.push(b.rawConf < 0.55 ? `p=${fmt(b.rawConf, 2)} < 0,55` : `доля ${fmt(b.allowedConf, 2)} < 0,85`);
      }
      if (reasons.length === 0) {
        survivors.push(b);
      } else {
        if (filterState.comp && !b.inComp) drops.comp++;
        else if (filterState.votes && b.votes < 4) drops.votes++;
        else if (filterState.conf) drops.conf++;
        statusMap.set(b.id, { ok: false, reasons });
      }
    });

    // Live greedy NMS on survivors sorted by rawConf
    survivors.sort((a, b) => b.rawConf - a.rawConf);
    const kept = [];
    survivors.forEach((b) => {
      if (filterState.nms) {
        const hit = kept.find((k) => calcIou(b, k) > 0.6);
        if (hit) {
          drops.nms++;
          statusMap.set(b.id, { ok: false, reasons: [`дубль (IoU ${fmt(calcIou(b, hit), 2)} > 0,60)`] });
          return;
        }
      }
      kept.push(b);
      statusMap.set(b.id, { ok: true, reasons: [] });
    });

    return { statusMap, keptCount: kept.length, drops };
  }

  function renderBoxInspector(scene, box, status) {
    const wrap = document.getElementById("box-inspector");
    if (!box) return;
    // Zoom CSS crop inside 96x96 preview from 280x280 coords
    const scale = 96 / Math.max(box.w, box.h);
    const imgSize = 280 * scale;
    const cx = (box.x + box.w / 2) * scale;
    const cy = (box.y + box.h / 2) * scale;
    const left = Math.round(48 - cx);
    const top = Math.round(48 - cy);

    const statusBadge = status.ok
      ? `<span class="bi-status">Допущена в обучение</span>`
      : `<span class="bi-status is-rej">Отсеяна: ${status.reasons[0]}</span>`;

    wrap.innerHTML = `
      <div class="bi-crop-wrap ${status.ok ? "" : "is-rej"}">
        <img src="${scene.img}?v=4" alt="${box.predName}" style="width:${imgSize.toFixed(1)}px;height:${imgSize.toFixed(1)}px;left:${left}px;top:${top}px;" />
      </div>
      <div style="min-width:0;">
        <div class="bi-head">
          <strong>${box.predName} · ${Math.round(box.rawConf * 100)}%</strong>
          ${statusBadge}
        </div>
        <div class="bi-probs">
          ${box.top3.map((t, idx) => `
            <div class="bi-prob-row">
              <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${t.name}</span>
              <span class="meter-track thin"><span class="meter-fill" style="width:${Math.round(t.p * 100)}%;background:${idx === 0 ? (status.ok ? "#28627b" : "#ac6538") : "#9bb0ba"};display:block;"></span></span>
              <span class="tnum" style="text-align:right;font-weight:${idx === 0 ? 700 : 400};">${Math.round(t.p * 100)}%</span>
            </div>
          `).join("")}
        </div>
        <div class="bi-teachers">
          ${box.teacherVotes.map((tv) => `
            <span class="teacher-chip ${tv.agree ? "ok" : "bad"}" title="${tv.teacher}: ${tv.predName} (${Math.round(tv.p * 100)}%)">${tv.teacher}: ${tv.agree ? "✓" : "✗"} ${tv.predName}</span>
          `).join("")}
        </div>
      </div>
    `;
  }

  function renderBouquetExplorer() {
    if (!DATA.bouquetDemo || !DATA.bouquetDemo.length) return;
    const scene = DATA.bouquetDemo[activeBouquet];
    bqtImg.src = `${scene.img}?v=4`;
    bqtCaption.textContent = `Состав букета: ${scene.allowedNames.join(", ")} (выборка из ${scene.boxes.length} реальных кандидатов)`;

    const { statusMap, keptCount, drops } = evaluateBoxes(scene.boxes);
    const total = scene.boxes.length;
    const pct = Math.round((keptCount / total) * 100);
    document.getElementById("funnel-kept-label").textContent = `${keptCount} из ${total} (${pct}%)`;
    setMeter("funnel-bar", pct);

    document.getElementById("drop-comp").textContent = filterState.comp ? `−${drops.comp}` : "выкл";
    document.getElementById("drop-votes").textContent = filterState.votes ? `−${drops.votes}` : "выкл";
    document.getElementById("drop-conf").textContent = filterState.conf ? `−${drops.conf}` : "выкл";
    document.getElementById("drop-nms").textContent = filterState.nms ? `−${drops.nms}` : "выкл";

    document.getElementById("filter-drop-summary").innerHTML = [
      { k: "comp", lbl: "Состав", n: drops.comp },
      { k: "votes", lbl: "Голоса", n: drops.votes },
      { k: "conf", lbl: "Порог", n: drops.conf },
      { k: "nms", lbl: "IoU", n: drops.nms },
    ].map((d) => `<span class="drop-chip ${filterState[d.k] && d.n > 0 ? "is-active" : ""}">${d.lbl}: ${filterState[d.k] ? `−${d.n}` : "выкл"}</span>`).join("");

    if (!scene.boxes.some((b) => b.id === activeBoxId)) activeBoxId = scene.boxes[0].id;

    // Render accepted boxes on top so labels stay crisp
    const ordered = [...scene.boxes].sort((a, b) => {
      const aSel = a.id === activeBoxId ? 2 : (statusMap.get(a.id).ok ? 1 : 0);
      const bSel = b.id === activeBoxId ? 2 : (statusMap.get(b.id).ok ? 1 : 0);
      return aSel - bSel;
    });

    bqtOverlay.innerHTML = ordered.map((b) => {
      const st = statusMap.get(b.id);
      if (!st.ok && !showRejected && b.id !== activeBoxId) return "";
      const isSel = b.id === activeBoxId;
      const color = st.ok ? "#28627b" : "#ac6538";
      const fill = st.ok ? (isSel ? "rgba(40,98,123,0.24)" : "rgba(40,98,123,0.12)") : (isSel ? "rgba(172,101,56,0.18)" : "rgba(172,101,56,0.06)");
      const dash = st.ok ? "" : 'stroke-dasharray="4 3"';
      const sw = isSel ? 2.8 : (st.ok ? 2.0 : 1.3);
      const op = isSel ? "1" : (st.ok ? "0.95" : "0.45");
      const showLbl = isSel || st.ok;
      const ly = b.y < 14 ? b.y + 11 : b.y - 3;
      return `
        <g class="bqt-box-btn" data-box-id="${b.id}" opacity="${op}">
          <rect x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}" rx="3" fill="${fill}" stroke="${color}" stroke-width="${sw}" ${dash}/>
          ${showLbl ? `<text x="${b.x + 2}" y="${ly}" font-family="Inter, sans-serif" font-size="9" font-weight="700" fill="${color}" style="paint-order:stroke;stroke:#fff;stroke-width:3px;">${b.predName} · ${Math.round(b.rawConf * 100)}%</text>` : ""}
        </g>`;
    }).join("");

    bqtOverlay.querySelectorAll(".bqt-box-btn").forEach((g) => {
      g.addEventListener("click", () => {
        activeBoxId = Number(g.dataset.boxId);
        renderBouquetExplorer();
      });
    });

    const curBox = scene.boxes.find((b) => b.id === activeBoxId);
    renderBoxInspector(scene, curBox, statusMap.get(curBox.id));
  }

  function renderPseudo(scheme) {
    const is5 = Number(scheme) === 5;
    document.getElementById("pseudo-chart-title").textContent = is5
      ? "Отобрано псевдовырезок по фолдам · схема 5 фолдов"
      : "Отобрано псевдовырезок по фолдам · схема 3 фолда";

    const rows = DATA.pseudoStats.filter((r) => r.scheme === Number(scheme));
    pseudoSvg.innerHTML = "";
    const W = 920, H = 175, ml = 50, mr = 20, mt = 22, mb = 30;
    const pw = W - ml - mr, ph = H - mt - mb, maxV = 5200;
    [0, 1500, 3000, 4500].forEach((t) => {
      const y = mt + ph - (t / maxV) * ph;
      el("line", { x1: ml, y1: y, x2: W - mr, y2: y, stroke: COLORS.grid }, pseudoSvg);
      el("text", { x: ml - 8, y: y + 3.5, "text-anchor": "end", "font-size": 10.5, fill: COLORS.muted }, pseudoSvg).textContent = t;
    });
    const slot = pw / rows.length;
    const bw = Math.min(86, slot * 0.48);
    rows.forEach((r, i) => {
      const x = ml + i * slot + (slot - bw) / 2;
      const h = (r.crops / maxV) * ph;
      const y = mt + ph - h;
      const rect = el("rect", { x, y, width: bw, height: h, rx: 2, fill: is5 ? COLORS.accent : COLORS.navy, style: "cursor:pointer" }, pseudoSvg);
      el("text", { x: x + bw / 2, y: y - 6, "text-anchor": "middle", "font-size": 11.5, "font-weight": 600, fill: COLORS.ink }, pseudoSvg).textContent = r.crops;
      el("text", { x: x + bw / 2, y: H - 10, "text-anchor": "middle", "font-size": 11.5, fill: COLORS.muted }, pseudoSvg).textContent = `Фолд ${r.fold}`;
      rect.addEventListener("mousemove", (e) => {
        showTip(e, `${scheme} фолдов · Фолд ${r.fold}`, `Вырезок: <b>${r.crops}</b><br/>Из букетов: <b>${r.bouquets}</b><br/>Ср. уверенность: <b>${fmt(r.conf, 3)}</b>`);
      });
      rect.addEventListener("mouseleave", hideTip);
    });
  }

  document.querySelectorAll("[data-bouquet]").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll("[data-bouquet]").forEach((x) => x.classList.remove("is-active"));
      b.classList.add("is-active");
      activeBouquet = Number(b.dataset.bouquet);
      activeBoxId = 0;
      renderBouquetExplorer();
    });
  });
  document.querySelectorAll("#gate-toggles input[data-filter]").forEach((inp) => {
    inp.addEventListener("change", () => {
      filterState[inp.dataset.filter] = inp.checked;
      renderBouquetExplorer();
    });
  });
  document.getElementById("filters-all-on").addEventListener("click", () => {
    Object.keys(filterState).forEach((k) => (filterState[k] = true));
    document.querySelectorAll("#gate-toggles input[data-filter]").forEach((i) => (i.checked = true));
    renderBouquetExplorer();
  });
  document.getElementById("filters-all-off").addEventListener("click", () => {
    Object.keys(filterState).forEach((k) => (filterState[k] = false));
    document.querySelectorAll("#gate-toggles input[data-filter]").forEach((i) => (i.checked = false));
    renderBouquetExplorer();
  });
  document.getElementById("show-rejected-check").addEventListener("change", (e) => {
    showRejected = e.target.checked;
    renderBouquetExplorer();
  });
  document.querySelectorAll("[data-pseudo-scheme]").forEach((b) => {
    b.addEventListener("click", () => {
      document.querySelectorAll("[data-pseudo-scheme]").forEach((x) => x.classList.remove("is-active"));
      b.classList.add("is-active");
      renderPseudo(b.dataset.pseudoScheme);
    });
  });
  renderBouquetExplorer();
  renderPseudo(5);

  // ===== 7. Redesigned Training Logs (Zoomed 500–800 BA + Gain Ribbon + 3 Insights) =====
  const logsSvg = document.getElementById("chart-logs-main");
  const logSlider = document.getElementById("epoch-slider");
  const logTitle = document.getElementById("log-chart-title");
  let logMode = "ba";
  let logFocus = "ribbon";

  function smoothPoints(arr, win = 7) {
    return arr.map((_, i) => {
      const s = Math.max(0, i - Math.floor(win / 2));
      const e = Math.min(arr.length, i + Math.ceil(win / 2));
      const slice = arr.slice(s, e);
      return [arr[i][0], slice.reduce((acc, p) => acc + p[1], 0) / slice.length];
    });
  }

  const smNoP = smoothPoints(DATA.curves[0].val, 9);
  const smP = smoothPoints(DATA.curves[1].val, 9);
  const smDN = smoothPoints(DATA.curves[2].val, 9);
  const nearestPt = (arr, ep) => arr.reduce((best, p) => Math.abs(p[0] - ep) < Math.abs(best[0] - ep) ? p : best, arr[0]);

  function renderLogsChart() {
    logsSvg.innerHTML = "";
    const W = 980, H = 280, ml = 50, mr = 22, mt = 18, mb = 32;
    const pw = W - ml - mr, ph = H - mt - mb;

    if (logMode === "ba") {
      logTitle.textContent = "Динамика Validation BA на финальном отрезке (эпохи 500–800)";
      logSlider.min = 500;
      logSlider.max = 800;
      if (Number(logSlider.value) < 500) logSlider.value = 782;

      const sx = (ep) => ml + ((ep - 500) / 300) * pw;
      const sy = (v) => mt + ph - ((v - 72) / (82.8 - 72)) * ph;

      // Tail zone highlight (741-800)
      el("rect", {
        x: sx(740), y: mt, width: sx(800) - sx(740), height: ph,
        fill: COLORS.hub, opacity: logFocus === "tail" ? 0.95 : 0.45,
        stroke: logFocus === "tail" ? COLORS.orange : "none", "stroke-width": 1.2
      }, logsSvg);
      el("text", { x: sx(770), y: mt + 13, "text-anchor": "middle", "font-size": 10, "font-weight": 600, fill: "#7e5917" }, logsSvg).textContent = "без Mixup/CutMix";

      [74, 76, 78, 80, 82].forEach((v) => {
        const y = sy(v);
        el("line", { x1: ml, y1: y, x2: W - mr, y2: y, stroke: COLORS.grid }, logsSvg);
        el("text", { x: ml - 7, y: y + 3.5, "text-anchor": "end", "font-size": 10.5, fill: COLORS.muted }, logsSvg).textContent = `${v}%`;
      });
      [500, 550, 600, 650, 700, 740, 782, 800].forEach((ep) => {
        el("text", { x: sx(ep), y: H - 10, "text-anchor": "middle", "font-size": 10.5, fill: ep === 782 ? COLORS.accent : COLORS.muted, "font-weight": ep === 782 ? 700 : 400 }, logsSvg).textContent = ep;
      });

      // Shaded gain ribbon between R18+pseudo and R18 no-pseudo
      const pFiltered = smP.filter((p) => p[0] >= 500);
      const nFiltered = smNoP.filter((p) => p[0] >= 500);
      const dFiltered = smDN.filter((p) => p[0] >= 500);
      const ribbonPts = [
        ...pFiltered.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`),
        ...nFiltered.slice().reverse().map((p) => `L${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`),
        "Z"
      ].join(" ");
      el("path", { d: ribbonPts, fill: "#28627b", opacity: logFocus === "ribbon" ? 0.22 : 0.09 }, logsSvg);

      // Subtle raw dots
      const rawSets = [
        { pts: DATA.curves[0].val, col: COLORS.accentMid },
        { pts: DATA.curves[1].val, col: COLORS.accent },
        { pts: DATA.curves[2].val, col: COLORS.navy },
      ];
      rawSets.forEach((s) => {
        s.pts.forEach(([ep, ba]) => {
          if (ep < 500 || ba < 72) return;
          el("circle", { cx: sx(ep), cy: sy(ba), r: 1.8, fill: s.col, opacity: 0.28 }, logsSvg);
        });
      });

      // Smoothed curves
      const mkPath = (pts) => pts.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(" ");
      el("path", { d: mkPath(nFiltered), fill: "none", stroke: COLORS.accentMid, "stroke-width": 2.0 }, logsSvg);
      el("path", { d: mkPath(dFiltered), fill: "none", stroke: COLORS.navy, "stroke-width": 2.0, "stroke-dasharray": "5 3" }, logsSvg);
      el("path", { d: mkPath(pFiltered), fill: "none", stroke: COLORS.accent, "stroke-width": 2.8 }, logsSvg);

      // Peak markers at epoch 782
      if (logFocus === "peak") {
        el("line", { x1: sx(782), y1: mt, x2: sx(782), y2: mt + ph, stroke: COLORS.accent, "stroke-width": 1.6, "stroke-dasharray": "4 3" }, logsSvg);
      }
      el("circle", { cx: sx(782), cy: sy(81.41), r: logFocus === "peak" ? 6.5 : 5, fill: "#fff", stroke: COLORS.accent, "stroke-width": 2.4 }, logsSvg);
      el("circle", { cx: sx(782), cy: sy(80.25), r: logFocus === "peak" ? 6.5 : 5, fill: "#fff", stroke: COLORS.navy, "stroke-width": 2.2 }, logsSvg);

      // Active scrubber crosshair
      const ep = Number(logSlider.value);
      const cursor = el("line", { x1: sx(ep), y1: mt, x2: sx(ep), y2: mt + ph, stroke: COLORS.orange, "stroke-width": 1.4, "stroke-dasharray": "3 3" }, logsSvg);
      const pCur = nearestPt(smP, ep);
      const nCur = nearestPt(smNoP, ep);
      const dCur = nearestPt(smDN, ep);
      document.getElementById("epoch-val").textContent = ep;
      document.getElementById("epoch-readout").textContent = `R18+пс: ${fmt(pCur[1], 2)}% · без пс: ${fmt(nCur[1], 2)}% · отрыв ${fmtSign(pCur[1] - nCur[1], 2)} п.п. (DN121: ${fmt(dCur[1], 2)}%)`;
      void cursor;
    } else {
      logTitle.textContent = "Динамика Train Loss по всем эпохам (1–800)";
      logSlider.min = 1;
      logSlider.max = 800;
      const sx = (ep) => ml + ((ep - 1) / 799) * pw;
      const sy = (v) => mt + ph - ((v - 0.5) / (4.1 - 0.5)) * ph;

      el("rect", { x: sx(740), y: mt, width: sx(800) - sx(740), height: ph, fill: COLORS.hub, opacity: 0.6 }, logsSvg);
      [1, 2, 3, 4].forEach((v) => {
        const y = sy(v);
        el("line", { x1: ml, y1: y, x2: W - mr, y2: y, stroke: COLORS.grid }, logsSvg);
        el("text", { x: ml - 7, y: y + 3.5, "text-anchor": "end", "font-size": 10.5, fill: COLORS.muted }, logsSvg).textContent = v;
      });
      [1, 200, 400, 600, 740, 800].forEach((ep) => {
        el("text", { x: sx(ep), y: H - 10, "text-anchor": "middle", "font-size": 10.5, fill: COLORS.muted }, logsSvg).textContent = ep;
      });
      const cols = [COLORS.accentMid, COLORS.accent, COLORS.navy];
      DATA.curves.forEach((c, idx) => {
        const d = c.train.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join(" ");
        el("path", { d, fill: "none", stroke: cols[idx], "stroke-width": idx === 1 ? 2.4 : 1.8 }, logsSvg);
      });
      const ep = Number(logSlider.value);
      el("line", { x1: sx(ep), y1: mt, x2: sx(ep), y2: mt + ph, stroke: COLORS.orange, "stroke-width": 1.4, "stroke-dasharray": "3 3" }, logsSvg);
      const lP = nearestPt(DATA.curves[1].train, ep);
      document.getElementById("epoch-val").textContent = ep;
      document.getElementById("epoch-readout").textContent = `Train loss (R18+псевдо): ${fmt(lP[1], 2)}`;
    }
  }

  logSlider.addEventListener("input", renderLogsChart);
  document.querySelectorAll("[data-log-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-log-mode]").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      logMode = btn.dataset.logMode;
      renderLogsChart();
    });
  });
  document.querySelectorAll("#log-insights .log-insight-card").forEach((card) => {
    card.addEventListener("click", () => {
      document.querySelectorAll("#log-insights .log-insight-card").forEach((c) => c.classList.remove("is-active"));
      card.classList.add("is-active");
      logFocus = card.dataset.logFocus;
      logMode = "ba";
      document.querySelectorAll("[data-log-mode]").forEach((b) => b.classList.toggle("is-active", b.dataset.logMode === "ba"));
      if (logFocus === "peak") logSlider.value = 782;
      if (logFocus === "tail") logSlider.value = 740;
      renderLogsChart();
    });
  });
  renderLogsChart();

  // ===== 8. Round 3 Deep Dive (5-fold) =====
  if (DATA.round3) {
    const r3 = DATA.round3;
    const stages = [
      {
        title: "Без псевдовырезок",
        sub: "Только размеченные вырезки train",
        ba: r3.ensembles.np.la,
        std: r3.ensembles.np.std,
        nw: r3.ensembles.np.new,
        singleLine: "Ансамбль 5 фолдов (без псевдовырезок)",
        pseudo: "0",
        best: false
      },
      {
        title: "Раунд 2 (1 учитель R18)",
        sub: "5 фолдов · 64 попытки · ≥ 3/4 TTA",
        ba: r3.ensembles.r2.la,
        std: r3.ensembles.r2.std,
        nw: r3.ensembles.r2.new,
        singleLine: `R18 (одиночн.): <b>${fmt(r3.singleModels.r18.r2, 2)}%</b> · DN121: <b>${fmt(r3.singleModels.dn121.r2, 2)}%</b>`,
        pseudo: r3.r2PseudoTotal.toLocaleString("ru-RU"),
        best: false
      },
      {
        title: "Раунд 3 (R18 + DN121)",
        sub: "5 фолдов · 144 попытки · 2×4 вида (≥ 6/8)",
        ba: r3.ensembles.r3.la,
        std: r3.ensembles.r3.std,
        nw: r3.ensembles.r3.new,
        singleLine: `R18 (одиночн.): <b>${fmt(r3.singleModels.r18.r3, 2)}%</b> · DN121: <b>${fmt(r3.singleModels.dn121.r3, 2)}%</b>`,
        pseudo: r3.r3PseudoTotal.toLocaleString("ru-RU"),
        best: true
      }
    ];
    document.getElementById("r3-stage-meters").innerHTML = stages.map((s) => `
      <div class="r3-stage-card ${s.best ? "is-best" : ""}">
        <div class="r3-stage-title">${s.title}</div>
        <div class="r3-stage-sub">${s.sub}</div>
        <div class="r3-stage-ba">${fmt(s.ba, 2)}%</div>
        <div class="meter-track thin"><div class="meter-fill" style="width:${s.ba}%;background:${accuracyColor(s.ba)};"></div></div>
        <div class="r3-stage-meta">
          <div>${s.singleLine}</div>
          <div>Standard: <b>${fmt(s.std, 1)}%</b> · New: <b>${fmt(s.nw, 1)}%</b></div>
          <div>Псевдовырезок: <b>${s.pseudo}</b>${s.best ? " · Private: <b>81,26%</b>" : ""}</div>
        </div>
      </div>
    `).join("");

    document.getElementById("r3-paired-bar").innerHTML =
      `<strong>Одиночные модели (5 фолдов):</strong> R18 выросла с <strong>${fmt(r3.singleModels.r18.r2)}% → ${fmt(r3.singleModels.r18.r3)}%</strong>, DN121 с <strong>${fmt(r3.singleModels.dn121.r2)}% → ${fmt(r3.singleModels.dn121.r3)}%</strong>. В полном 5-фолдовом ансамбле (6× TTA + поправки): <strong>${fmt(r3.ensembles.r2.la)}% → ${fmt(r3.ensembles.r3.la)}%</strong> (${r3.pairedR2ToR3.fixed} исправлено, ${r3.pairedR2ToR3.broken} новых ошибок; 95% ДИ ${fmtSign(r3.pairedR2ToR3.ciLo, 2)} … ${fmtSign(r3.pairedR2ToR3.ciHi, 2)}), а на приватном тесте Раунд 3 обновил рекорд проекта — <strong>81,26%</strong>.`;

    const finalR3Cell = document.getElementById("final-r3-oof");
    if (finalR3Cell) finalR3Cell.innerHTML = `<strong>${fmt(r3.ensembles.r3.la)}%</strong>`;

    const r3Svg = document.getElementById("chart-r3-delta");
    const r3Title = document.getElementById("r3-chart-title");
    function renderR3Chart(mode = "pseudo") {
      r3Svg.innerHTML = "";
      const key = mode === "pseudo" ? "pseudoDelta" : "recDelta";
      const rows = [...r3.perClass].sort((a, b) => b[key] - a[key]);
      r3Title.textContent = mode === "pseudo"
        ? "Прирост числа псевдовырезок по видам (Раунд 2 → Раунд 3)"
        : "Дельта полноты 5-фолдового ансамбля по видам (Раунд 2 → Раунд 3), п.п.";

      const W = 980, H = 410, mt = 14, mb = 32;
      const ph = H - mt - mb;
      const col1 = rows.slice(0, 15);
      const col2 = rows.slice(15);
      const maxVal = Math.max(...rows.map((r) => Math.abs(r[key])));
      const maxAbs = mode === "pseudo"
        ? Math.max(100, Math.ceil(maxVal / 200) * 200)
        : Math.max(6, Math.ceil(maxVal / 2) * 2);

      const drawCol = (items, offsetX, colW) => {
        const innerL = offsetX + 106;
        const innerW = colW - 160;
        const allPos = items.every((r) => r[key] >= 0) && mode === "pseudo";
        const sx = allPos
          ? (v) => innerL + (v / maxAbs) * innerW
          : (v) => innerL + ((v + maxAbs) / (2 * maxAbs)) * innerW;
        const x0 = sx(0);
        el("line", { x1: x0, y1: mt, x2: x0, y2: mt + ph, stroke: COLORS.navy, "stroke-width": 1.1 }, r3Svg);
        const step = ph / 15;
        const bh = step * 0.62;
        items.forEach((r, i) => {
          const val = r[key];
          const y = mt + i * step + (step - bh) / 2;
          const x1 = sx(Math.max(-maxAbs, Math.min(maxAbs, val)));
          const rect = el("rect", {
            x: Math.min(x0, x1), y, width: Math.max(2, Math.abs(x1 - x0)), height: bh, rx: 1.5,
            fill: val > 0 ? COLORS.accent : val < 0 ? COLORS.orange : "#c3d1d9", style: "cursor:pointer"
          }, r3Svg);
          el("text", { x: innerL - 8, y: y + bh / 2 + 3.5, "text-anchor": "end", "font-size": 11, fill: COLORS.ink }, r3Svg).textContent = r.name;
          el("text", {
            x: val >= 0 ? x1 + 5 : x1 - 5, y: y + bh / 2 + 3.5,
            "text-anchor": val >= 0 ? "start" : "end", "font-size": 10, "font-weight": 600,
            fill: val > 0 ? COLORS.accent : val < 0 ? COLORS.orange : COLORS.muted
          }, r3Svg).textContent = mode === "pseudo"
            ? (val > 0 ? `+${val.toLocaleString("ru-RU")}` : val < 0 ? `−${Math.abs(val).toLocaleString("ru-RU")}` : "0")
            : fmtSign(val, 1);
          rect.addEventListener("mousemove", (e) => {
            showTip(e, r.name, `Псевдовырезки: <b>${r.r2Pseudo.toLocaleString("ru-RU")} → ${r.r3Pseudo.toLocaleString("ru-RU")}</b> (${r.pseudoDelta >= 0 ? "+" : ""}${r.pseudoDelta.toLocaleString("ru-RU")})<br/>Полнота Р2 → Р3: <b>${fmt(r.recR2, 1)}% → ${fmt(r.recR3, 1)}%</b> (${fmtSign(r.recDelta, 1)} п.п.)`);
          });
          rect.addEventListener("mouseleave", hideTip);
        });
      };
      drawCol(col1, 0, W / 2 - 10);
      drawCol(col2, W / 2 + 10, W / 2 - 10);
    }
    renderR3Chart("pseudo");
    document.querySelectorAll("[data-r3-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-r3-mode]").forEach((b) => b.classList.remove("is-active"));
        btn.classList.add("is-active");
        renderR3Chart(btn.dataset.r3Mode);
      });
    });
  }

  // ===== 9. Ablation Forest Plot & Fold Slope =====
  const abSvg = document.getElementById("chart-ablation");
  const abDetail = document.getElementById("ablation-detail");
  (function renderAblations() {
    const W = 470, H = 235, ml = 138, mr = 38, mt = 16, mb = 32;
    const pw = W - ml - mr, ph = H - mt - mb;
    const minV = -0.45, maxV = 3.6;
    const sx = (v) => ml + ((v - minV) / (maxV - minV)) * pw;
    [0, 1, 2, 3].forEach((t) => {
      const x = sx(t);
      el("line", { x1: x, y1: mt, x2: x, y2: mt + ph, stroke: t === 0 ? COLORS.navy : COLORS.grid, "stroke-width": t === 0 ? 1.2 : 1 }, abSvg);
      el("text", { x, y: H - 10, "text-anchor": "middle", "font-size": 10.5, fill: COLORS.muted }, abSvg).textContent = t === 0 ? "0" : `+${t}`;
    });
    const step = ph / DATA.ablations.length;
    DATA.ablations.forEach((a, i) => {
      const cy = mt + i * step + step / 2;
      const g = el("g", { style: "cursor:pointer" }, abSvg);
      el("rect", { x: sx(0), y: cy - 11, width: Math.max(2, sx(a.diff) - sx(0)), height: 22, rx: 2, fill: a.significant ? COLORS.accent : COLORS.accentMid, opacity: 0.9 }, g);
      el("line", { x1: sx(a.lo), y1: cy, x2: sx(a.hi), y2: cy, stroke: COLORS.navy, "stroke-width": 1.6 }, g);
      el("line", { x1: sx(a.lo), y1: cy - 5, x2: sx(a.lo), y2: cy + 5, stroke: COLORS.navy, "stroke-width": 1.6 }, g);
      el("line", { x1: sx(a.hi), y1: cy - 5, x2: sx(a.hi), y2: cy + 5, stroke: COLORS.navy, "stroke-width": 1.6 }, g);
      el("text", { x: ml - 10, y: cy + 4, "text-anchor": "end", "font-size": 11.5, fill: COLORS.ink, "font-weight": a.significant ? 600 : 400 }, g).textContent = a.label;
      el("text", { x: sx(a.hi) + 7, y: cy + 3.5, "font-size": 10.5, fill: a.significant ? COLORS.accent : COLORS.muted, "font-weight": 600 }, g).textContent = fmtSign(a.diff, 2);
      g.addEventListener("click", () => {
        abDetail.className = "ablation-detail-bar" + (a.significant ? "" : " is-muted");
        abDetail.innerHTML = `<strong>${a.label}:</strong> ${fmt(a.before)}% → ${fmt(a.after)}% (<strong>${fmtSign(a.diff)} п.п.</strong>, 95% ДИ ${fmtSign(a.lo)} … ${fmtSign(a.hi)}). Исправлено: <strong>${a.fixed}</strong>, новых ошибок: <strong>${a.broken}</strong>. ${a.note}`;
      });
      g.addEventListener("mousemove", (e) => showTip(e, a.label, `${fmt(a.before)}% → ${fmt(a.after)}%<br/>95% ДИ: ${fmtSign(a.lo)} … ${fmtSign(a.hi)} п.п.`));
      g.addEventListener("mouseleave", hideTip);
    });
  })();

  const slopeSvg = document.getElementById("chart-fold-slope");
  (function renderFoldSlope() {
    const W = 470, H = 235, ml = 46, mr = 24, mt = 18, mb = 32;
    const pw = W - ml - mr, ph = H - mt - mb;
    const sy = (v) => mt + ph - ((v - 75) / (87.5 - 75)) * ph;
    [76, 80, 84].forEach((t) => {
      const y = sy(t);
      el("line", { x1: ml, y1: y, x2: W - mr, y2: y, stroke: COLORS.grid }, slopeSvg);
      el("text", { x: ml - 7, y: y + 3.5, "text-anchor": "end", "font-size": 10.5, fill: COLORS.muted }, slopeSvg).textContent = `${t}%`;
    });
    const slot = pw / DATA.foldPseudo.length;
    DATA.foldPseudo.forEach((f, i) => {
      const x = ml + i * slot + slot / 2;
      const g = el("g", { style: "cursor:pointer" }, slopeSvg);
      el("line", { x1: x, y1: sy(f.before), x2: x, y2: sy(f.after), stroke: COLORS.accentMid, "stroke-width": 2.4 }, g);
      el("circle", { cx: x, cy: sy(f.before), r: 5, fill: "#fff", stroke: COLORS.accentMid, "stroke-width": 2.2 }, g);
      el("circle", { cx: x, cy: sy(f.after), r: 5.5, fill: COLORS.accent }, g);
      el("text", { x, y: sy(f.after) - 10, "text-anchor": "middle", "font-size": 10.5, "font-weight": 600, fill: COLORS.accent }, g).textContent = fmtSign(f.diff, 2);
      el("text", { x, y: H - 10, "text-anchor": "middle", "font-size": 11, fill: COLORS.muted }, slopeSvg).textContent = `Фолд ${f.fold}`;
      g.addEventListener("mousemove", (e) => showTip(e, `Фолд ${f.fold}`, `Без псевдо: <b>${fmt(f.before)}%</b><br/>С псевдо: <b>${fmt(f.after)}%</b><br/>Прирост: <b>${fmtSign(f.diff)} п.п.</b>`));
      g.addEventListener("mouseleave", hideTip);
    });
  })();

  // ===== 10. Real Logit Adjustment Curve & 8 Flower Cards =====
  const tauSvg = document.getElementById("chart-tau-curve");
  const logitCards = document.getElementById("logit-cards");
  const tauSlider = document.getElementById("tau-slider");
  const tauVal = document.getElementById("tau-val");
  const tauReadout = document.getElementById("tau-readout");
  const showcaseIds = [23, 25, 22, 12, 0, 6, 4, 13];
  const nMean = DATA.classes.reduce((s, c) => s + c.count, 0) / DATA.classes.length;
  let tauCursorLine = null, tauDotBa = null, tauDotAcc = null;

  if (DATA.tauSweep && DATA.tauSweep.length) {
    const W = 980, H = 215, ml = 50, mr = 22, mt = 16, mb = 30;
    const pw = W - ml - mr, ph = H - mt - mb;
    const sx = (t) => ml + (t / 1.25) * pw;
    const sy = (v) => mt + ph - ((v - 81.2) / (84.3 - 81.2)) * ph;

    [81.5, 82.0, 82.5, 83.0, 83.5, 84.0].forEach((v) => {
      const y = sy(v);
      el("line", { x1: ml, y1: y, x2: W - mr, y2: y, stroke: "#e4e1d7" }, tauSvg);
      el("text", { x: ml - 7, y: y + 3.5, "text-anchor": "end", "font-size": 10, fill: COLORS.muted }, tauSvg).textContent = `${fmt(v, 1)}%`;
    });
    [0, 0.25, 0.5, 0.75, 0.875, 1.0, 1.25].forEach((t) => {
      el("text", { x: sx(t), y: H - 9, "text-anchor": "middle", "font-size": 10, fill: t === 0.875 ? COLORS.accent : COLORS.muted, "font-weight": t === 0.875 ? 700 : 400 }, tauSvg).textContent = t === 0.875 ? "0,875" : fmt(t, 2);
    });
    const dBa = DATA.tauSweep.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.tau).toFixed(1)},${sy(p.ba).toFixed(1)}`).join(" ");
    const dAcc = DATA.tauSweep.map((p, i) => `${i === 0 ? "M" : "L"}${sx(p.tau).toFixed(1)},${sy(p.acc).toFixed(1)}`).join(" ");
    el("path", { d: dBa, fill: "none", stroke: COLORS.accent, "stroke-width": 2.4 }, tauSvg);
    el("path", { d: dAcc, fill: "none", stroke: COLORS.orange, "stroke-width": 2.0, "stroke-dasharray": "5 3" }, tauSvg);
    tauCursorLine = el("line", { x1: sx(0.875), y1: mt, x2: sx(0.875), y2: mt + ph, stroke: COLORS.navy, "stroke-width": 1.3, "stroke-dasharray": "3 3" }, tauSvg);
    tauDotBa = el("circle", { cx: sx(0.875), cy: sy(83.85), r: 5, fill: "#fff", stroke: COLORS.accent, "stroke-width": 2.4 }, tauSvg);
    tauDotAcc = el("circle", { cx: sx(0.875), cy: sy(82.31), r: 4.5, fill: "#fff", stroke: COLORS.orange, "stroke-width": 2.2 }, tauSvg);

    function nearestTau(t) {
      return DATA.tauSweep.reduce((best, p) => Math.abs(p.tau - t) < Math.abs(best.tau - t) ? p : best, DATA.tauSweep[0]);
    }

    function renderTauState(tau) {
      const pt = nearestTau(tau);
      tauVal.textContent = fmt(tau, 3);
      tauCursorLine.setAttribute("x1", sx(pt.tau));
      tauCursorLine.setAttribute("x2", sx(pt.tau));
      tauDotBa.setAttribute("cx", sx(pt.tau));
      tauDotBa.setAttribute("cy", sy(pt.ba));
      tauDotAcc.setAttribute("cx", sx(pt.tau));
      tauDotAcc.setAttribute("cy", sy(pt.acc));
      tauReadout.textContent = `BA: ${fmt(pt.ba)}% · Acc: ${fmt(pt.acc)}% · испр. ${pt.fixed} / нов. ${pt.broken}`;

      logitCards.innerHTML = showcaseIds.map((tid) => {
        const c = DATA.classes.find((x) => x.id === tid);
        const shift = -tau * Math.log(c.count / nMean);
        const pct = Math.min(50, (Math.abs(shift) / 1.8) * 50);
        const left = shift >= 0 ? 50 : 50 - pct;
        const barColor = shift >= 0 ? "#28627b" : "#ac6538";
        const img = DATA.specimens[c.slug] || "assets/crop_rosa.jpg";
        const rec = pt.rec[String(tid)] !== undefined ? `${fmt(pt.rec[String(tid)], 1)}%` : `${fmt(c.recFinal, 1)}%`;
        return `
          <div class="logit-mini">
            <img class="logit-mini-thumb" src="${img}" alt="${c.name}" />
            <div style="min-width:0;">
              <div class="logit-mini-name">${c.name} <span style="font-weight:400;color:var(--muted);">n=${c.count}</span></div>
              <div style="display:flex;justify-content:space-between;align-items:baseline;font-size:11px;margin-top:1px;">
                <strong style="color:${barColor};">${fmtSign(shift, 2)}</strong>
                <span style="color:var(--ink-strong);font-weight:600;">${rec}</span>
              </div>
              <div class="logit-mini-bar"><span class="logit-mini-bar-fill" style="left:${left}%;width:${pct}%;background:${barColor};"></span></div>
            </div>
          </div>`;
      }).join("");
    }
    tauSlider.addEventListener("input", () => renderTauState(Number(tauSlider.value)));
    document.querySelectorAll("[data-jump-tau]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-jump-tau]").forEach((b) => b.classList.remove("is-active"));
        btn.classList.add("is-active");
        const t = Number(btn.dataset.jumpTau);
        tauSlider.value = t;
        renderTauState(t);
      });
    });
    renderTauState(0.875);
  }

  // ===== 11. Negative Results Horizontal Bars =====
  function renderCompareBars(containerId, items, baseVal, minScale, maxScale) {
    const wrap = document.getElementById(containerId);
    wrap.innerHTML = items.map((it) => {
      const w = Math.max(2, Math.min(100, ((it.ba - minScale) / (maxScale - minScale)) * 100));
      const baseW = ((baseVal - minScale) / (maxScale - minScale)) * 100;
      return `
        <div class="neg-bar-row">
          <div class="neg-bar-label">${it.label}${it.sub ? `<span class="neg-bar-sub">${it.sub}</span>` : ""}</div>
          <div class="meter-track"><div class="meter-fill" style="width:${w}%;background:${it.isBase ? "#28627b" : "#ac6538"};"></div><span class="meter-ref" style="left:${baseW}%;"></span></div>
          <div class="neg-bar-val ${it.isBase ? "base" : "drop"}">${fmt(it.ba)}% ${it.diffText || ""}</div>
        </div>`;
    }).join("");
  }
  renderCompareBars("negative-bars", [
    { label: "Базовый 5-фолдовый ансамбль", sub: "Эталон", ba: 83.85, isBase: true, diffText: "(база)" },
    ...DATA.negAlts.map((n) => ({ label: n.label, sub: n.desc, ba: n.ba, diffText: `(${fmtSign(n.diff, 2)})` }))
  ], 83.85, 79, 85);
  renderCompareBars("pretrain-bars", [
    { label: "5-фолдовый ансамбль (687 Id)", sub: "Эталон на фолде 0", ba: 82.91, isBase: true, diffText: "(база)" },
    { label: "Ансамбль + 20% дообученной сети", sub: "2 исправлено / 9 новых ошибок", ba: 82.11, diffText: "(−0,80)" },
    { label: "Дообучение с новой головой", sub: "640 шагов", ba: 78.16, diffText: "(−4,75)" },
    { label: "Дообучение со старой головой", sub: "640 шагов", ba: 76.15, diffText: "(−6,76)" },
    { label: "Собственный претрейн (BN)", sub: "Без дообучения головы", ba: 75.54, diffText: "(−7,37)" },
  ], 82.91, 72, 84.5);

  // ===== 12. Source Gap Dumbbell Chart =====
  const gapSvg = document.getElementById("chart-source-gap");
  function renderSourceGap(mode = "top12") {
    let rows = [...DATA.classes].map((c) => ({ ...c, gap: c.recNew - c.recStd }));
    if (mode === "top12") rows = rows.sort((a, b) => Math.abs(b.gap) - Math.abs(a.gap)).slice(0, 12);
    else if (mode === "worst") rows = rows.sort((a, b) => a.recStd - b.recStd).slice(0, 12);
    else rows = rows.sort((a, b) => a.recStd - b.recStd);

    const rowH = mode === "all" ? 21 : 25;
    const H = rows.length * rowH + 46;
    gapSvg.setAttribute("viewBox", `0 0 980 ${H}`);
    gapSvg.innerHTML = "";
    const ml = 128, mr = 52, mt = 14, mb = 28;
    const pw = 980 - ml - mr;
    const sx = (v) => ml + ((v - 42) / (102 - 42)) * pw;

    [50, 60, 70, 80, 90, 100].forEach((t) => {
      const x = sx(t);
      el("line", { x1: x, y1: mt, x2: x, y2: H - mb, stroke: COLORS.grid }, gapSvg);
      el("text", { x, y: H - 10, "text-anchor": "middle", "font-size": 10, fill: COLORS.muted }, gapSvg).textContent = `${t}%`;
    });
    rows.forEach((r, i) => {
      const cy = mt + i * rowH + rowH / 2;
      const g = el("g", { style: "cursor:pointer" }, gapSvg);
      el("line", { x1: sx(r.recStd), y1: cy, x2: sx(r.recNew), y2: cy, stroke: r.gap >= 0 ? "#b7d2dc" : "#dfc2ae", "stroke-width": 2.4 }, g);
      el("circle", { cx: sx(r.recStd), cy, r: 4.5, fill: COLORS.orange }, g);
      el("circle", { cx: sx(r.recNew), cy, r: 4.5, fill: COLORS.accent }, g);
      el("text", { x: ml - 10, y: cy + 3.5, "text-anchor": "end", "font-size": 11, fill: COLORS.ink }, g).textContent = r.name;
      el("text", { x: 980 - mr + 8, y: cy + 3.5, "font-size": 10, "font-weight": 600, fill: r.gap >= 0 ? COLORS.accent : COLORS.orange }, g).textContent = fmtSign(r.gap, 1);
      g.addEventListener("mousemove", (e) => {
        showTip(e, r.name, `Standard: <b>${fmt(r.recStd, 1)}%</b><br/>New Bouquet: <b>${fmt(r.recNew, 1)}%</b><br/>Разрыв: <b>${fmtSign(r.gap, 1)} п.п.</b>`);
      });
      g.addEventListener("mouseleave", hideTip);
    });
  }
  renderSourceGap("top12");
  document.querySelectorAll("[data-gap-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-gap-filter]").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      renderSourceGap(btn.dataset.gapFilter);
    });
  });

  // ===== 13. Visual Top-10 Confusion Pair Explorer =====
  const confList = document.getElementById("conf-list");
  const confCard = document.getElementById("conf-compare-card");
  function selectConfusion(idx) {
    const p = DATA.topConfusions[idx];
    const cTrue = DATA.classes.find((c) => c.id === p.trueId);
    const cPred = DATA.classes.find((c) => c.id === p.predId);
    confList.querySelectorAll(".conf-btn").forEach((b, i) => b.classList.toggle("is-active", i === idx));
    const imgT = DATA.specimens[cTrue.slug] || "assets/crop_rosa.jpg";
    const imgP = DATA.specimens[cPred.slug] || "assets/crop_rosa.jpg";
    confCard.innerHTML = `
      <div class="conf-pair-photos">
        <div class="conf-photo-box">
          <img src="${imgT}" alt="${p.trueName}" />
          <div class="conf-photo-cap">
            <span class="conf-photo-role">Истинный вид</span>
            <strong>${p.trueName}</strong><br/>
            <span style="color:var(--muted);font-size:11px;">n=${cTrue.count} · BA ${fmt(cTrue.recFinal, 1)}%</span>
          </div>
        </div>
        <div class="conf-photo-arrow" aria-hidden="true">→</div>
        <div class="conf-photo-box">
          <img src="${imgP}" alt="${p.predName}" />
          <div class="conf-photo-cap">
            <span class="conf-photo-role">Ответ модели</span>
            <strong>${p.predName}</strong><br/>
            <span style="color:var(--muted);font-size:11px;">n=${cPred.count} · BA ${fmt(cPred.recFinal, 1)}%</span>
          </div>
        </div>
      </div>
      <div style="font-size:12.5px;line-height:1.5;color:var(--byline-ink);">
        В 5-фолдовом ансамбле модель перепутала <strong>${p.trueName}</strong> с видом <strong>${p.predName}</strong> ровно <strong>${p.count} раз</strong>.<br/>
        Полнота ${p.trueName}: <b>${fmt(cTrue.recStd, 1)}%</b> на <code>standard</code> против <b>${fmt(cTrue.recNew, 1)}%</b> на <code>new_bouquet</code>.
      </div>
    `;
  }
  confList.innerHTML = DATA.topConfusions.map((p, i) => `
    <button type="button" class="conf-btn ${i === 0 ? "is-active" : ""}" data-conf-idx="${i}">
      <span><strong>${p.trueName}</strong><span class="conf-arrow">→</span>${p.predName}</span>
      <span class="conf-count">${p.count}×</span>
    </button>
  `).join("");
  confList.querySelectorAll(".conf-btn").forEach((b) => {
    b.addEventListener("click", () => selectConfusion(Number(b.dataset.confIdx)));
  });
  selectConfusion(0);

  // ===== 14. Grayscale Heatmap Table =====
  let sortKey = "recFinal";
  let sortDir = -1;
  let trackFilter = "all";
  const hmBody = document.getElementById("heatmap-body");
  function cellStyle(val) {
    const t = Math.max(0, Math.min(1, (val - 55) / 45));
    const r = Math.round(244 - t * 184);
    const g = Math.round(247 - t * 179);
    const b = Math.round(248 - t * 168);
    return `background:rgb(${r},${g},${b});color:${t > 0.56 ? "#ffffff" : "#222629"};`;
  }
  function renderHeatmap() {
    let rows = DATA.classes.filter((c) => trackFilter === "all" || c.track === trackFilter);
    rows = [...rows].sort((a, b) => {
      const av = a[sortKey], bv = b[sortKey];
      return typeof av === "string" ? av.localeCompare(bv, "ru") * sortDir : (av - bv) * sortDir;
    });
    hmBody.innerHTML = rows.map((c) => `
      <tr>
        <td class="hm-name">${c.name}</td>
        <td style="text-align:right; color:var(--muted); padding-right:8px;">${c.count}</td>
        <td class="hm-cell" style="${cellStyle(c.recNoPseudo)}">${fmt(c.recNoPseudo, 1)}%</td>
        <td class="hm-cell" style="${cellStyle(c.recPseudo)}">${fmt(c.recPseudo, 1)}%</td>
        <td class="hm-cell" style="${cellStyle(c.recNoPrior)}">${fmt(c.recNoPrior, 1)}%</td>
        <td class="hm-cell" style="${cellStyle(c.recFinal)} font-weight:600;">${fmt(c.recFinal, 1)}%</td>
        <td class="hm-cell" style="${cellStyle(c.recStd)}">${fmt(c.recStd, 1)}%</td>
        <td class="hm-cell" style="${cellStyle(c.recNew)}">${fmt(c.recNew, 1)}%</td>
        <td class="hm-cell" style="background:${c.priorDelta > 0 ? "#edf5f8" : c.priorDelta < 0 ? "#f7ece4" : "#f4f7f8"};color:${c.priorDelta > 0 ? "#28627b" : c.priorDelta < 0 ? "#ac6538" : "#677179"};font-weight:600;">${fmtSign(c.priorDelta, 1)}</td>
        <td class="hm-conf">${c.topConf ? `→ ${c.topConf.label} (${c.topConf.count})` : "—"}</td>
      </tr>
    `).join("");
  }
  renderHeatmap();
  document.querySelectorAll("#heatmap-table th[data-sort]").forEach((th) => {
    th.addEventListener("click", () => {
      const k = th.dataset.sort;
      if (sortKey === k) sortDir *= -1;
      else { sortKey = k; sortDir = k === "name" ? 1 : -1; }
      document.querySelectorAll("#heatmap-table th[data-sort]").forEach((h) => {
        h.classList.remove("is-sorted");
        h.textContent = h.textContent.replace(/ [↑↓]$/, "");
      });
      th.classList.add("is-sorted");
      th.textContent += sortDir === -1 ? " ↓" : " ↑";
      renderHeatmap();
    });
  });
  document.querySelectorAll("[data-track-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-track-filter]").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      trackFilter = btn.dataset.trackFilter;
      renderHeatmap();
    });
  });

  // ===== 15. Interactive 6-View TTA Strip & Inference Pipeline =====
  const TTA_VIEWS = [
    { cls: "", label: "112 px база" },
    { cls: "flip", label: "112 px отраж." },
    { cls: "zoom", label: "Зум центра" },
    { cls: "zoom-flip", label: "Зум + отраж." },
    { cls: "pad", label: "96 px в полях" },
    { cls: "pad-flip", label: "96 px + отраж." },
  ];
  document.getElementById("tta-strip").innerHTML = TTA_VIEWS.map((v) => `
    <div class="tta-card">
      <div class="tta-thumb-box ${v.cls}"><img src="assets/crop_dahlia.jpg" alt="${v.label}" /></div>
      <div class="tta-cap">${v.label}</div>
    </div>
  `).join("");

  const PIPE_NOTES = {
    tta: "<strong>Шесть видов TTA (+0,52 п.п., 95% ДИ −0,19 … +1,24):</strong> усреднение предсказаний по исходнику 112 px, увеличенному центру, уменьшенной версии 96 px и отражениям каждого варианта сглаживает чувствительность к кадрированию.",
    ens: "<strong>Ансамбль R18 (60%) + DN121 (40%):</strong> вероятности сначала усредняются внутри каждого семейства по всем фолдам, а затем смешиваются между двумя архитектурно разными сетями — плотные связи DenseNet хорошо дополняют остаточные блоки ResNet.",
    obj: "<strong>Мягкий бонус типа объекта (+0,21 п.п., 95% ДИ −0,04 … +0,47):</strong> вероятности видов, совместимых с предсказанным вспомогательной головой атрибутом <code>object_type</code>, умножаются на <code>1 + 0,5·q</code>.",
    prior: "<strong>Поправка частот логитов (+1,15 п.п., 95% ДИ +0,57 … +1,77):</strong> главный статистически значимый шаг инференса. Вычитание <code>0,875·log(n_c)</code> компенсирует 8-кратный перекос классов под Balanced Accuracy."
  };
  const pipeDetail = document.getElementById("pipe-detail");
  pipeDetail.innerHTML = PIPE_NOTES.tta;
  document.querySelectorAll("#pipe-steps .pipe-step").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#pipe-steps .pipe-step").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      pipeDetail.innerHTML = PIPE_NOTES[btn.dataset.pipe];
    });
  });

  // ===== 16. Appendix Table =====
  document.getElementById("appendix-body").innerHTML = DATA.oofSummary.map((r, i) => `
    <tr class="${r.name.includes("5 фолдов R18 + DN121") || r.name.includes("Раунд 3") ? "is-highlight" : ""}">
      <td style="color:var(--muted);">${i + 1}</td>
      <td>${r.name}</td>
      <td class="num">${fmt(r.all)}%</td>
      <td class="num">${fmt(r.std)}%</td>
      <td class="num">${fmt(r.new)}%</td>
    </tr>
  `).join("");
})();
