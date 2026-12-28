/* AgroPulse AI — Theme, Hideable Sidebar, CSRF Helpers & Premium AI Copilot */
(function () {
  const THEME_KEY = "agropulse_theme";
  const SIDEBAR_KEY = "agropulse_sidebar_hidden";
  const CHAT_KEY = "agropulse_copilot_history_v2";
  const FALLBACK_IMG = "/static/crop_app/images/crops/fallback.svg";

  const QUICK_SWITCH_TARGETS = [
    { crop: "rice", label: "Rice", emoji: "🌾" },
    { crop: "cotton", label: "Cotton", emoji: "☁️" },
    { crop: "apple", label: "Apple", emoji: "🍏" },
    { crop: "mango", label: "Mango", emoji: "🥭" },
    { crop: "grapes", label: "Grapes", emoji: "🍇" },
    { crop: "coffee", label: "Coffee", emoji: "☕" },
    { crop: "maize", label: "Maize", emoji: "🌽" },
    { crop: "banana", label: "Banana", emoji: "🍌" },
    { crop: "pomegranate", label: "Pomegranate", emoji: "🍎" },
    { crop: "watermelon", label: "Watermelon", emoji: "🍉" },
    { crop: "chickpea", label: "Chickpea", emoji: "🫘" },
  ];

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    document.documentElement.setAttribute("data-bs-theme", theme);
    localStorage.setItem(THEME_KEY, theme);
    const labelEl = document.getElementById("themeToggleLabel");
    if (labelEl) {
      labelEl.textContent = theme === "dark" ? "Light Mode" : "Dark Mode";
    }
    window.dispatchEvent(new CustomEvent("agropulse:theme-change", { detail: { theme } }));
  }

  function applySidebarState(hidden) {
    document.body.classList.toggle("sidebar-hidden", hidden);
    localStorage.setItem(SIDEBAR_KEY, hidden ? "1" : "0");
    const lbl = document.getElementById("sidebarToggleLabel");
    if (lbl) {
      lbl.textContent = hidden ? "Show Sidebar" : "Hide Sidebar";
    }
  }

  const savedTheme = localStorage.getItem(THEME_KEY) || "dark";
  document.documentElement.setAttribute("data-theme", savedTheme);
  document.documentElement.setAttribute("data-bs-theme", savedTheme);

  function escapeHtml(text) {
    return String(text || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatInlineMarkdown(text) {
    return escapeHtml(text).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  }

  function syncRangeTrack(rangeEl) {
    if (!rangeEl) return;
    const min = parseFloat(rangeEl.min);
    const max = parseFloat(rangeEl.max);
    const val = parseFloat(rangeEl.value);
    const pct = Number.isFinite(min) && Number.isFinite(max) && max > min && Number.isFinite(val)
      ? Math.min(100, Math.max(0, ((val - min) / (max - min)) * 100))
      : 50;
    rangeEl.style.setProperty("--range-pct", `${pct.toFixed(1)}%`);
  }

  function syncAllRanges() {
    document.querySelectorAll(".ap-range").forEach(syncRangeTrack);
  }

  document.addEventListener("DOMContentLoaded", function () {
    applyTheme(localStorage.getItem(THEME_KEY) || "dark");
    applySidebarState(localStorage.getItem(SIDEBAR_KEY) === "1");
    syncAllRanges();

    document.addEventListener("input", function (e) {
      if (e.target && e.target.classList && e.target.classList.contains("ap-range")) {
        syncRangeTrack(e.target);
      }
    });

    if (window.matchMedia && window.matchMedia("(hover: hover) and (pointer: fine)").matches) {
      let activeCard = null;
      let pointerX = 0;
      let pointerY = 0;
      let rafPending = false;

      document.addEventListener("pointermove", function (e) {
        const card = e.target && e.target.closest ? e.target.closest(".ap-card") : null;
        if (!card) return;
        activeCard = card;
        pointerX = e.clientX;
        pointerY = e.clientY;
        if (!rafPending) {
          rafPending = true;
          requestAnimationFrame(function () {
            rafPending = false;
            if (!activeCard) return;
            const rect = activeCard.getBoundingClientRect();
            activeCard.style.setProperty("--mx", `${(pointerX - rect.left).toFixed(1)}px`);
            activeCard.style.setProperty("--my", `${(pointerY - rect.top).toFixed(1)}px`);
          });
        }
      }, { passive: true });
    }

    const toggleBtn = document.getElementById("themeToggleBtn");
    if (toggleBtn) {
      toggleBtn.addEventListener("click", function () {
        const current = document.documentElement.getAttribute("data-theme") || "dark";
        applyTheme(current === "dark" ? "light" : "dark");
      });
    }

    const desktopSidebarBtn = document.getElementById("sidebarCollapseBtn");
    if (desktopSidebarBtn) {
      desktopSidebarBtn.addEventListener("click", function () {
        const isHidden = document.body.classList.contains("sidebar-hidden");
        applySidebarState(!isHidden);
        setTimeout(() => window.dispatchEvent(new Event("resize")), 260);
      });
    }

    const sidebar = document.getElementById("agroSidebar");
    const backdrop = document.getElementById("agroBackdrop");
    const openBtn = document.getElementById("mobileNavToggle");

    function closeNav() {
      if (sidebar) sidebar.classList.remove("open");
      if (backdrop) backdrop.classList.remove("open");
    }

    if (openBtn && sidebar && backdrop) {
      openBtn.addEventListener("click", function () {
        sidebar.classList.toggle("open");
        backdrop.classList.toggle("open");
      });
      backdrop.addEventListener("click", closeNav);
    }

    setTimeout(function () {
      document.querySelectorAll(".ap-toast[data-auto-dismiss]").forEach(function (el) {
        el.style.opacity = "0";
        el.style.transition = "opacity 0.35s ease";
        setTimeout(() => el.remove(), 380);
      });
    }, 4500);

    // =========================================================================
    // AgroPulse Premium AI Copilot Chatbox
    // =========================================================================
    const launcher = document.getElementById("aiCopilotLauncher");
    const drawer = document.getElementById("aiCopilotDrawer");
    const closeBtn = document.getElementById("aiCopilotClose");
    const clearBtn = document.getElementById("aiCopilotClear");
    const expandBtn = document.getElementById("aiCopilotExpand");
    const exportBtn = document.getElementById("aiCopilotExport");
    const switchToggle = document.getElementById("aiCopilotSwitchToggle");
    const switchBar = document.getElementById("aiCopilotSwitchBar");
    const form = document.getElementById("aiCopilotForm");
    const input = document.getElementById("aiCopilotInput");
    const micBtn = document.getElementById("aiCopilotMic");
    const msgList = document.getElementById("aiCopilotMessages");
    const contextBadge = document.getElementById("aiCopilotContextBadge");

    if (launcher && drawer && msgList) {
      const chatUrl = document.body.dataset.chatUrl || "/api/v1/chat/";
      const homeUrl = document.body.dataset.homeUrl || "/";

      let history = [];
      try {
        history = JSON.parse(sessionStorage.getItem(CHAT_KEY) || "[]");
      } catch (e) {
        history = [];
      }

      if (!Array.isArray(history) || history.length === 0) {
        history = [
          {
            role: "bot",
            reply:
              "Welcome to **AgroPulse Copilot**. I inspect your live sensors or saved plots, compute **counterfactual soil transitions**, verify **IsolationForest sensor realism**, and size **50-kg fertilizer bags**.",
            cards: [],
            quick_replies: [
              "Analyze my current soil & weather",
              "How can I switch to Cotton?",
              "How many fertilizer bags for 3 ha?",
              "Check VPD & anomaly status",
            ],
          },
        ];
      }

      function saveHistory() {
        try {
          sessionStorage.setItem(CHAT_KEY, JSON.stringify(history.slice(-24)));
        } catch (e) {}
      }

      function applyFeaturesToWorkspace(feats) {
        if (typeof window.AgroPulseApplyFeatures === "function") {
          window.AgroPulseApplyFeatures(feats);
          return;
        }
        const params = new URLSearchParams();
        Object.entries(feats).forEach(([k, v]) => params.set(k, v));
        params.set("field_name", "AI Counterfactual Target");
        window.location.href = `${homeUrl}?${params.toString()}`;
      }

      function renderChat() {
        msgList.innerHTML = "";
        history.forEach((item, idx) => {
          const bubble = document.createElement("div");
          bubble.className = `copilot-msg ${item.role === "user" ? "copilot-msg-user" : "copilot-msg-bot"}`;

          const textEl = document.createElement("div");
          textEl.innerHTML = formatInlineMarkdown(item.reply || "");
          bubble.appendChild(textEl);

          if (Array.isArray(item.cards)) {
            item.cards.forEach((card) => {
              const cardEl = document.createElement("div");
              cardEl.className = "copilot-card";

              const head = document.createElement("div");
              head.className = "d-flex align-items-center gap-2 mb-2";
              if (card.image_url) {
                const img = document.createElement("img");
                img.src = card.image_url;
                img.alt = card.title || "Crop";
                img.className = "copilot-card-img";
                img.onerror = function () {
                  this.onerror = null;
                  this.src = FALLBACK_IMG;
                };
                head.appendChild(img);
              }
              const titleWrap = document.createElement("div");
              titleWrap.className = "flex-grow-1 min-w-0";
              titleWrap.innerHTML =
                `<div class="fw-bold text-truncate" style="font-size:0.81rem;">${escapeHtml(card.title)}</div>` +
                `<span class="ap-badge ap-badge-emerald mt-1" style="font-size:0.65rem;">${escapeHtml(card.badge)}</span>`;
              head.appendChild(titleWrap);
              cardEl.appendChild(head);

              if (Array.isArray(card.metrics) && card.metrics.length) {
                const grid = document.createElement("div");
                grid.className = "row g-1 mb-2";
                card.metrics.forEach((m) => {
                  grid.innerHTML += `
                    <div class="col-4">
                      <div class="p-1 px-2 rounded-2" style="background:var(--bg-subtle);">
                        <div style="font-size:0.62rem;color:var(--text-muted);">${escapeHtml(m.label)}</div>
                        <div class="font-mono-num fw-bold text-truncate" style="font-size:0.73rem;">${escapeHtml(m.value)}</div>
                      </div>
                    </div>`;
                });
                cardEl.appendChild(grid);
              }

              if (Array.isArray(card.bars) && card.bars.length) {
                const barsWrap = document.createElement("div");
                barsWrap.className = "d-grid gap-1 mb-2";
                card.bars.forEach((b, bIdx) => {
                  const pct = Math.max(0, Math.min(100, Number(b.pct) || 0));
                  barsWrap.innerHTML += `
                    <div>
                      <div class="d-flex justify-content-between" style="font-size:0.69rem;">
                        <span>${escapeHtml(b.label)}</span>
                        <span class="font-mono-num fw-semibold">${pct.toFixed(1)}%</span>
                      </div>
                      <div class="ap-bar-track" style="height:5px;">
                        <div class="ap-bar-fill" style="width:${Math.max(3, pct)}%;background:${bIdx === 0 ? 'var(--accent)' : 'var(--accent-cyan)'};"></div>
                      </div>
                    </div>`;
                });
                cardEl.appendChild(barsWrap);
              }

              if (Array.isArray(card.bullets) && card.bullets.length) {
                const ul = document.createElement("ul");
                ul.className = "mb-0 ps-3";
                ul.style.fontSize = "0.75rem";
                ul.style.color = "var(--text-secondary)";
                card.bullets.forEach((b) => {
                  const li = document.createElement("li");
                  li.textContent = b;
                  ul.appendChild(li);
                });
                cardEl.appendChild(ul);
              }
              bubble.appendChild(cardEl);
            });
          }

          if (item.apply_features) {
            const applyBtn = document.createElement("button");
            applyBtn.type = "button";
            applyBtn.className = "btn-ap-primary btn-sm w-100 mt-2";
            applyBtn.style.fontSize = "0.76rem";
            applyBtn.textContent = item.apply_label || "Apply to Prediction Studio";
            applyBtn.addEventListener("click", () => applyFeaturesToWorkspace(item.apply_features));
            bubble.appendChild(applyBtn);
          }

          if (item.role === "bot" && idx > 0) {
            const footer = document.createElement("div");
            footer.className = "d-flex justify-content-end mt-1";
            const copyBtn = document.createElement("button");
            copyBtn.type = "button";
            copyBtn.className = "btn btn-link p-0 text-decoration-none";
            copyBtn.style.fontSize = "0.68rem";
            copyBtn.style.color = "var(--text-muted)";
            copyBtn.textContent = "Copy Advice";
            copyBtn.addEventListener("click", () => {
              const summary = [item.reply.replace(/\*\*/g, "")].concat(
                (item.cards || []).flatMap((c) => c.bullets || [])
              ).join("\n• ");
              navigator.clipboard?.writeText(summary);
              copyBtn.textContent = "Copied ✓";
              setTimeout(() => (copyBtn.textContent = "Copy Advice"), 1500);
            });
            footer.appendChild(copyBtn);
            bubble.appendChild(footer);
          }

          if (idx === history.length - 1 && Array.isArray(item.quick_replies) && item.quick_replies.length) {
            const chipsWrap = document.createElement("div");
            chipsWrap.className = "d-flex flex-wrap gap-1 mt-2";
            item.quick_replies.forEach((qr) => {
              const chip = document.createElement("button");
              chip.type = "button";
              chip.className = "copilot-chip";
              chip.textContent = qr;
              chip.addEventListener("click", () => sendCopilotMessage(qr));
              chipsWrap.appendChild(chip);
            });
            bubble.appendChild(chipsWrap);
          }

          msgList.appendChild(bubble);
        });
        msgList.scrollTop = msgList.scrollHeight;
      }

      async function sendCopilotMessage(promptText) {
        const clean = (promptText || "").trim();
        if (!clean) return;
        if (switchBar) switchBar.classList.add("d-none");

        history.push({ role: "user", reply: clean });
        renderChat();
        saveHistory();

        const ctx = typeof window.AgroPulseGetContext === "function" ? window.AgroPulseGetContext() : {};
        if (contextBadge && ctx.source) {
          contextBadge.textContent = ctx.source;
        }

        const thinking = document.createElement("div");
        thinking.className = "copilot-msg copilot-msg-bot";
        thinking.style.width = "76%";
        thinking.innerHTML = `
          <div class="small fw-semibold mb-2" style="color: var(--accent-bright);">Evaluating 8 ML Pipelines &amp; Soil Envelope...</div>
          <div class="copilot-shimmer mb-1" style="width: 92%;"></div>
          <div class="copilot-shimmer mb-1" style="width: 78%;"></div>
          <div class="copilot-shimmer" style="width: 58%;"></div>`;
        msgList.appendChild(thinking);
        msgList.scrollTop = msgList.scrollHeight;

        try {
          const resp = await fetch(chatUrl, {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "X-CSRFToken": window.AgroPulse.getCsrfToken(),
            },
            body: JSON.stringify({
              message: clean,
              context_features: ctx.features || null,
              model_name: ctx.model_name || null,
              area_ha: ctx.area_ha || 2.5,
            }),
          });
          const data = await resp.json();
          thinking.remove();

          if (!resp.ok) {
            history.push({ role: "bot", reply: data.error || "Unable to process request right now." });
          } else {
            if (contextBadge && data.context_source) {
              contextBadge.textContent = data.context_source;
            }
            history.push({
              role: "bot",
              reply: data.reply,
              cards: data.cards || [],
              quick_replies: data.quick_replies || [],
              apply_features: data.apply_features || null,
              apply_label: data.apply_label || null,
            });
          }
        } catch (err) {
          thinking.remove();
          history.push({ role: "bot", reply: "Connection error reaching AgroPulse Copilot." });
        }
        renderChat();
        saveHistory();
      }

      // Build inline crop quick-switch strip
      if (switchBar && switchToggle) {
        switchBar.innerHTML = "";
        QUICK_SWITCH_TARGETS.forEach((t) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "copilot-chip";
          btn.innerHTML = `${t.emoji} ${t.label}`;
          btn.addEventListener("click", () => sendCopilotMessage(`How can I switch to ${t.label}?`));
          switchBar.appendChild(btn);
        });
        switchToggle.addEventListener("click", () => switchBar.classList.toggle("d-none"));
      }

      // Wire quick command deck buttons
      document.querySelectorAll("[data-copilot-cmd]").forEach((btn) => {
        btn.addEventListener("click", () => sendCopilotMessage(btn.getAttribute("data-copilot-cmd")));
      });

      launcher.addEventListener("click", function () {
        drawer.classList.toggle("open");
        if (drawer.classList.contains("open")) {
          renderChat();
          if (input) input.focus();
        }
      });

      if (expandBtn) {
        expandBtn.addEventListener("click", () => drawer.classList.toggle("expanded"));
      }

      if (exportBtn) {
        exportBtn.addEventListener("click", () => {
          const md = history
            .map((m) => `### ${m.role === "user" ? "Agronomist" : "AgroPulse Copilot"}\n${m.reply.replace(/\*\*/g, "")}`)
            .join("\n\n");
          const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = "agropulse_copilot_session.md";
          a.click();
          URL.revokeObjectURL(url);
        });
      }

      if (closeBtn) {
        closeBtn.addEventListener("click", () => drawer.classList.remove("open"));
      }

      if (clearBtn) {
        clearBtn.addEventListener("click", () => {
          history = history.slice(0, 1);
          saveHistory();
          renderChat();
        });
      }

      if (form && input) {
        input.addEventListener("input", function () {
          this.style.height = "auto";
          this.style.height = Math.min(110, this.scrollHeight) + "px";
        });
        input.addEventListener("keydown", function (e) {
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            form.requestSubmit();
          }
        });
        form.addEventListener("submit", function (e) {
          e.preventDefault();
          const val = input.value;
          input.value = "";
          input.style.height = "auto";
          sendCopilotMessage(val);
        });
      }

      // Optional browser Voice Recognition (Web Speech API)
      const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (SpeechRec && micBtn && input) {
        micBtn.classList.remove("d-none");
        const rec = new SpeechRec();
        rec.lang = "en-US";
        rec.interimResults = false;
        micBtn.addEventListener("click", () => {
          micBtn.textContent = "🎙️";
          rec.start();
        });
        rec.onresult = (evt) => {
          const transcript = evt.results?.[0]?.[0]?.transcript || "";
          if (transcript) input.value = transcript;
          micBtn.textContent = "🎤";
        };
        rec.onerror = () => (micBtn.textContent = "🎤");
        rec.onend = () => (micBtn.textContent = "🎤");
      }

      window.AgroPulseAskCopilot = function (prompt) {
        drawer.classList.add("open");
        renderChat();
        sendCopilotMessage(prompt);
      };

      renderChat();
    }
  });

  window.AgroPulse = {
    fallbackImg: FALLBACK_IMG,
    syncRangeTrack: syncRangeTrack,
    syncAllRanges: syncAllRanges,
    getCsrfToken: function () {
      const meta = document.querySelector('meta[name="csrf-token"]');
      if (meta && meta.content) return meta.content;
      const match = document.cookie.match(/csrftoken=([^;]+)/);
      return match ? decodeURIComponent(match[1]) : "";
    },
    getChartPalette: function () {
      const styles = getComputedStyle(document.documentElement);
      return {
        tick: styles.getPropertyValue("--chart-tick").trim() || "#94a3b8",
        grid: styles.getPropertyValue("--chart-grid").trim() || "rgba(148,163,184,0.12)",
        accent: styles.getPropertyValue("--accent").trim() || "#10b981",
        cyan: styles.getPropertyValue("--accent-cyan").trim() || "#38bdf8",
        amber: styles.getPropertyValue("--accent-amber").trim() || "#f59e0b",
        text: styles.getPropertyValue("--text-primary").trim() || "#f1f5f9",
      };
    },
  };
})();
