/*
 * Interactive Chat Studio & Magic Backpack Controller
 * Connects the 3D frontend to /api/health, /api/chat (SSE), /api/upload, /api/retrieve.
 */
import { COPY } from "./copy.js";

export function initStudio(heroScene) {
  const studioEl = document.getElementById("studio");
  if (!studioEl) return;

  const state = {
    buddy: "Beep-Boop Bob",
    silliness: "Super Goofy",
    model: "qwen/qwen3.8-27b",
    hasKey: false,
    messages: [],
    kb: { total_docs: 0, total_chunks: 0, search_mode: "Keyword", docs: [], chunk_size: 900, overlap: 150 },
    knobs: {
      temperature: 0.7,
      max_tokens: 1024,
      context_window_tokens: 8192,
      history_turns: 6,
      mode: "Hybrid",
      top_k: 4,
      min_sim: 0.25,
      rewrite: true,
      strict: false,
      web_search: true,
      web_sources: 8,
      read_pages: true,
      api_key: "",
    },
    busy: false,
  };

  // Elements
  const buddySelect = document.getElementById("studio-buddy");
  const buddyBlurb = document.getElementById("studio-buddy-blurb");
  const modelSelect = document.getElementById("studio-model");
  const keyBadge = document.getElementById("studio-key-badge");
  const backpackBadge = document.getElementById("studio-backpack-badge");
  const boopBtn = document.getElementById("btn-boop");
  const boopStatus = document.getElementById("boop-status");

  const tabChat = document.getElementById("tab-chat");
  const tabBackpack = document.getElementById("tab-backpack");
  const panelChat = document.getElementById("panel-chat");
  const panelBackpack = document.getElementById("panel-backpack");

  const chatLog = document.getElementById("chat-log");
  const chatEmpty = document.getElementById("chat-empty");
  const startersBox = document.getElementById("chat-starters");
  const chatForm = document.getElementById("chat-form");
  const chatInput = document.getElementById("chat-input");
  const sendBtn = document.getElementById("btn-send");
  const clearBtn = document.getElementById("btn-clear-chat");
  const exportBtn = document.getElementById("btn-export-chat");
  const surpriseBtn = document.getElementById("btn-surprise");

  const uploadForm = document.getElementById("upload-form");
  const uploadInput = document.getElementById("upload-files");
  const uploadStatus = document.getElementById("upload-status");
  const docsList = document.getElementById("docs-list");
  const detectiveForm = document.getElementById("detective-form");
  const detectiveInput = document.getElementById("detective-query");
  const detectiveResults = document.getElementById("detective-results");

  // Knobs
  const knobTemp = document.getElementById("knob-temp");
  const knobTokens = document.getElementById("knob-tokens");
  const knobContextWindow = document.getElementById("knob-context-window");
  const knobTurns = document.getElementById("knob-turns");
  const knobMode = document.getElementById("knob-mode");
  const knobTopK = document.getElementById("knob-topk");
  const knobMinSim = document.getElementById("knob-minsim");
  const knobRewrite = document.getElementById("knob-rewrite");
  const knobReadPages = document.getElementById("knob-read-pages");
  const knobWebSources = document.getElementById("knob-web-sources");
  const studioWebSearch = document.getElementById("studio-web-search");
  const knobStrict = document.getElementById("knob-strict");
  const knobKey = document.getElementById("knob-key");
  const knobChunk = document.getElementById("knob-chunk");
  const knobOverlap = document.getElementById("knob-overlap");
  const applyChunkBtn = document.getElementById("btn-apply-chunk");

  function setBuddy(name) {
    if (!COPY.buddies[name]) return;
    state.buddy = name;
    if (buddySelect) buddySelect.value = name;
    if (buddyBlurb) {
      const info = COPY.buddies[name];
      buddyBlurb.textContent = `${info.code} — ${info.role}: ${info.blurb}`;
    }
    document.querySelectorAll("[data-hero-buddy]").forEach((btn) => {
      const active = btn.dataset.heroBuddy === name;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
    if (heroScene) heroScene.setBuddy(name);
  }

  function renderStarters() {
    if (!startersBox) return;
    startersBox.innerHTML = "";
    const list = state.kb.total_chunks > 0 ? COPY.docSuggestions : COPY.chatSuggestions;
    list.forEach((prompt) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn";
      btn.textContent = prompt;
      btn.addEventListener("click", () => sendMessage(prompt));
      startersBox.appendChild(btn);
    });
  }

  function renderBadges() {
    if (keyBadge) {
      keyBadge.textContent = state.hasKey || state.knobs.api_key ? `Brain: ${state.model}` : "Key needed in Knobs";
    }
    if (backpackBadge) {
      backpackBadge.textContent =
        state.kb.total_chunks > 0
          ? `Backpack: ${state.kb.total_docs} files, ${state.kb.total_chunks} clues (${state.kb.search_mode})`
          : "Backpack: Empty (Free Chat)";
    }
    if (clearBtn) clearBtn.disabled = state.messages.length === 0;
    if (exportBtn) exportBtn.disabled = state.messages.length === 0;
    renderStarters();
  }

  function renderDocs() {
    if (!docsList) return;
    if (!state.kb.docs.length) {
      docsList.innerHTML =
        '<div class="notice-box">Your Magic Backpack is empty. Drop PDF, Word, TXT, MD or CSV files above, or keep chatting freely.</div>';
      return;
    }
    docsList.innerHTML = "";
    state.kb.docs.forEach((doc) => {
      const row = document.createElement("div");
      row.className = "doc-row";

      const meta = document.createElement("div");
      const title = document.createElement("strong");
      title.textContent = doc.name;
      const sub = document.createElement("div");
      sub.style.fontSize = "0.82rem";
      sub.textContent = `${doc.type} · ${doc.pages} pages · ${doc.pieces} puzzle pieces · ${doc.size_kb} KB`;
      meta.append(title, sub);

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn";
      delBtn.textContent = "Remove";
      delBtn.addEventListener("click", async () => {
        const res = await fetch(`/api/docs/${encodeURIComponent(doc.name)}`, { method: "DELETE" });
        const data = await res.json();
        if (data.ok) {
          state.kb = data.kb;
          renderDocs();
          renderBadges();
          if (uploadStatus) uploadStatus.textContent = `Tossed ${doc.name} out of the backpack.`;
        }
      });

      row.append(meta, delBtn);
      docsList.appendChild(row);
    });
  }

  function buildSourcesNode(sources) {
    if (!sources || !sources.length) return null;
    const details = document.createElement("details");
    details.className = "clues-details";
    if (sources.some((s) => s.kind === "web")) {
      details.open = true;
    }
    const summary = document.createElement("summary");
    summary.textContent = `Sources & Web Links (${sources.length})`;
    details.appendChild(summary);

    sources.forEach((s, idx) => {
      const item = document.createElement("div");
      item.className = "clue-item";
      const head = document.createElement("div");
      head.className = "clue-item__head";

      if (s.kind === "web") {
        const badge = document.createElement("span");
        badge.className = "spec-badge";
        badge.textContent = `[${idx + 1}] ${s.source_engine || "Web"}`;
        head.appendChild(badge);

        if (s.url && (s.url.startsWith("https://") || s.url.startsWith("http://"))) {
          const link = document.createElement("a");
          link.href = s.url;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          link.textContent = s.title || s.domain || s.url;
          head.appendChild(link);
        } else {
          const title = document.createElement("strong");
          title.textContent = s.title || s.domain || "Web source";
          head.appendChild(title);
        }

        const dom = document.createElement("span");
        dom.className = "clue-item__domain";
        dom.textContent = `${s.domain || "web"}${s.read_full_page ? " (page read)" : ""}`;
        head.appendChild(dom);
      } else {
        const loc = s.page ? `Page ${s.page}` : "Full story";
        const score =
          s.semantic !== null && s.semantic !== undefined
            ? `Match ${s.semantic.toFixed(2)}`
            : `Word score ${Number(s.keyword || 0).toFixed(2)}`;
        const strong = document.createElement("strong");
        strong.textContent = `Clue #${idx + 1} · ${s.doc} (${loc}) — ${score}`;
        head.appendChild(strong);
      }

      const body = document.createElement("p");
      body.style.margin = "0.3rem 0 0";
      body.textContent = s.text.length > 420 ? `${s.text.slice(0, 420)}...` : s.text;
      item.append(head, body);
      details.appendChild(item);
    });

    return details;
  }

  function appendMessageNode(msg) {
    if (chatEmpty) chatEmpty.hidden = true;
    const card = document.createElement("article");
    card.className = `msg ${msg.role === "user" ? "msg--user" : "msg--bot"}`;

    const role = document.createElement("div");
    role.className = "msg__role";
    role.textContent = msg.role === "user" ? "You" : msg.buddy || state.buddy;

    const body = document.createElement("div");
    body.className = "msg__body";
    body.textContent = msg.content;

    card.append(role, body);

    const cluesSlot = document.createElement("div");
    if (msg.sources && msg.sources.length) {
      const node = buildSourcesNode(msg.sources);
      if (node) cluesSlot.appendChild(node);
    }
    card.appendChild(cluesSlot);

    const meta = document.createElement("div");
    meta.className = "msg__meta";
    if (msg.metaText) meta.textContent = msg.metaText;
    card.appendChild(meta);

    chatLog.appendChild(card);
    chatLog.scrollTop = chatLog.scrollHeight;
    return { body, cluesSlot, meta };
  }

  async function sendMessage(rawPrompt) {
    const prompt = (rawPrompt || "").trim();
    if (!prompt || state.busy) return;

    state.busy = true;
    if (sendBtn) sendBtn.disabled = true;
    if (chatInput) chatInput.value = "";

    const historySnapshot = state.messages
      .filter((m) => !m.error)
      .map((m) => ({ role: m.role, content: m.content }));

    const userMsg = { role: "user", content: prompt };
    state.messages.push(userMsg);
    appendMessageNode(userMsg);

    const botMsg = { role: "assistant", buddy: state.buddy, content: "...", sources: [], metaText: "" };
    const botUi = appendMessageNode(botMsg);
    let accumulated = "";

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt,
          buddy: state.buddy,
          silliness: state.silliness,
          model: state.model,
          history: historySnapshot,
          ...state.knobs,
        }),
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.message || "Chat request failed");
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() || "";

        for (const evt of events) {
          if (!evt.startsWith("data: ")) continue;
          const payload = JSON.parse(evt.slice(6));
          if (payload.type === "status") {
            if (!accumulated) botUi.body.textContent = payload.message;
          } else if (payload.type === "meta") {
            botMsg.sources = payload.sources || [];
            const node = buildSourcesNode(botMsg.sources);
            if (node) botUi.cluesSlot.appendChild(node);
            const webCount = (payload.web_domains || []).length;
            botUi.meta.textContent =
              (webCount ? `Searched ${webCount} websites (read ${payload.pages_read || 0} pages) · ` : "") +
              `Context: ~${payload.input_tokens_estimate} / ${payload.context_window_tokens} estimated tokens ` +
              `(${payload.max_output_tokens} answer reserved; ${payload.sources_used} clues, ` +
              `${payload.history_messages_used} memory messages)`;
            const omitted = [];
            if (payload.sources_dropped) omitted.push(`${payload.sources_dropped} clues`);
            if (payload.history_messages_dropped) omitted.push(`${payload.history_messages_dropped} memory messages`);
            if (omitted.length) botUi.meta.textContent += ` · Left out to fit: ${omitted.join(", ")}`;
            if (payload.web_queries?.length) {
              botUi.meta.textContent += ` · Web queries: ${payload.web_queries.join(" | ")}`;
            } else if (payload.query) {
              botUi.meta.textContent += ` · Looked up: "${payload.query}"`;
            }
          } else if (payload.type === "token") {
            accumulated += payload.text;
            botUi.body.textContent = accumulated;
            chatLog.scrollTop = chatLog.scrollHeight;
          } else if (payload.type === "done") {
            botMsg.content = accumulated;
            botMsg.metaText = `Brain: ${state.model} · Speed: ${payload.latency} s${botUi.meta.textContent ? ` · ${botUi.meta.textContent}` : ""}`;
            botUi.meta.textContent = botMsg.metaText;
          } else if (payload.type === "error") {
            throw new Error(payload.message);
          }
        }
      }
    } catch (err) {
      botMsg.error = true;
      botMsg.content = `Whoopsie-daisy! ${err.message}`;
      botUi.body.textContent = botMsg.content;
    } finally {
      state.messages.push(botMsg);
      state.busy = false;
      if (sendBtn) sendBtn.disabled = false;
      renderBadges();
    }
  }

  // Wire Buddy & Silliness Controls
  document.querySelectorAll("[data-hero-buddy], [data-pick-buddy]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.heroBuddy || btn.dataset.pickBuddy;
      setBuddy(target);
      if (btn.dataset.pickBuddy) {
        studioEl.scrollIntoView({ behavior: "smooth" });
      }
    });
  });

  buddySelect?.addEventListener("change", (e) => setBuddy(e.target.value));

  document.querySelectorAll('input[name="silliness"]').forEach((radio) => {
    radio.addEventListener("change", (e) => {
      if (e.target.checked) state.silliness = e.target.value;
    });
  });

  modelSelect?.addEventListener("change", (e) => {
    state.model = e.target.value;
    renderBadges();
  });

  // Tabs (Chat vs Magic Backpack)
  const switchTab = (mode) => {
    const isChat = mode === "chat";
    tabChat?.setAttribute("aria-selected", String(isChat));
    tabBackpack?.setAttribute("aria-selected", String(!isChat));
    tabChat?.classList.toggle("btn--primary", isChat);
    tabBackpack?.classList.toggle("btn--primary", !isChat);
    if (panelChat) panelChat.hidden = !isChat;
    if (panelBackpack) panelBackpack.hidden = isChat;
  };
  tabChat?.addEventListener("click", () => switchTab("chat"));
  tabBackpack?.addEventListener("click", () => switchTab("backpack"));

  // Boop Test
  boopBtn?.addEventListener("click", async () => {
    if (boopStatus) boopStatus.textContent = "Pinging Groq brain...";
    const res = await fetch("/api/test", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: state.model, api_key: state.knobs.api_key }),
    });
    const data = await res.json();
    if (boopStatus) boopStatus.textContent = data.message;
  });

  // Chat Form & Helpers
  chatForm?.addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage(chatInput?.value || "");
  });

  surpriseBtn?.addEventListener("click", () => {
    const pick = COPY.surprisePrompts[Math.floor(Math.random() * COPY.surprisePrompts.length)];
    sendMessage(pick);
  });

  clearBtn?.addEventListener("click", () => {
    state.messages = [];
    chatLog.querySelectorAll(".msg").forEach((n) => n.remove());
    if (chatEmpty) chatEmpty.hidden = false;
    renderBadges();
  });

  exportBtn?.addEventListener("click", () => {
    const lines = ["# GiggleBot & Co. Adventure Log", ""];
    state.messages.forEach((m) => {
      lines.push(`## ${m.role === "user" ? "Kid" : m.buddy || state.buddy}`, m.content, "");
      if (m.sources && m.sources.length) {
        const refs = m.sources
          .map((s, i) =>
            s.kind === "web"
              ? `[${i + 1}] [${s.title || s.domain}](${s.url})`
              : `[${i + 1}] ${s.doc}${s.page ? ` p.${s.page}` : ""}`
          )
          .join("; ");
        lines.push(`Sources: ${refs}`, "");
      }
    });
    const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "gigglebot_chat.md";
    a.click();
    URL.revokeObjectURL(a.href);
  });

  // Magic Backpack Upload & Clue Detective
  uploadForm?.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!uploadInput?.files?.length) {
      if (uploadStatus) uploadStatus.textContent = "Choose at least one file first!";
      return;
    }
    if (uploadStatus) uploadStatus.textContent = "Packing your Magic Backpack (first run loads embeddings)...";
    const fd = new FormData();
    Array.from(uploadInput.files).forEach((f) => fd.append("files", f));
    const res = await fetch("/api/upload", { method: "POST", body: fd });
    const data = await res.json();
    if (data.ok) {
      state.kb = data.kb;
      uploadInput.value = "";
      renderDocs();
      renderBadges();
      const notes = [`Packed ${data.added} new file(s).`];
      if (data.skipped) notes.push(`Skipped ${data.skipped} duplicate(s).`);
      if (data.warnings?.length) notes.push(...data.warnings);
      if (uploadStatus) uploadStatus.textContent = notes.join(" ");
    } else if (uploadStatus) {
      uploadStatus.textContent = data.message || "Could not pack files.";
    }
  });

  detectiveForm?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const query = (detectiveInput?.value || "").trim();
    if (!query) return;
    const res = await fetch("/api/retrieve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        top_k: state.knobs.top_k,
        mode: state.knobs.mode,
        min_sim: state.knobs.min_sim,
      }),
    });
    const data = await res.json();
    detectiveResults.innerHTML = "";
    if (!data.results?.length) {
      detectiveResults.innerHTML =
        '<div class="notice-box">No clues matched closely enough. Try simpler words or lower Minimum Match in Nerd Knobs.</div>';
      return;
    }
    const listNode = buildSourcesNode(data.results);
    if (listNode) {
      listNode.open = true;
      detectiveResults.appendChild(listNode);
    }
  });

  // Nerd Knobs listeners
  knobTemp?.addEventListener("input", (e) => { state.knobs.temperature = Number(e.target.value); });
  knobTokens?.addEventListener("input", (e) => {
    const limit = Math.min(4096, state.knobs.context_window_tokens / 2);
    state.knobs.max_tokens = Math.min(Number(e.target.value), limit);
    e.target.value = String(state.knobs.max_tokens);
  });
  knobContextWindow?.addEventListener("input", (e) => {
    state.knobs.context_window_tokens = Math.max(4096, Math.min(32768, Number(e.target.value) || 8192));
    e.target.value = String(state.knobs.context_window_tokens);
    if (knobTokens) {
      const limit = Math.min(4096, state.knobs.context_window_tokens / 2);
      knobTokens.max = String(limit);
      if (Number(knobTokens.value) > limit) knobTokens.value = String(limit);
      state.knobs.max_tokens = Number(knobTokens.value);
    }
  });
  knobTurns?.addEventListener("input", (e) => { state.knobs.history_turns = Number(e.target.value); });
  knobMode?.addEventListener("change", (e) => { state.knobs.mode = e.target.value; });
  knobTopK?.addEventListener("input", (e) => { state.knobs.top_k = Number(e.target.value); });
  knobMinSim?.addEventListener("input", (e) => { state.knobs.min_sim = Number(e.target.value); });
  knobRewrite?.addEventListener("change", (e) => { state.knobs.rewrite = e.target.checked; });
  knobReadPages?.addEventListener("change", (e) => { state.knobs.read_pages = e.target.checked; });
  knobWebSources?.addEventListener("input", (e) => {
    state.knobs.web_sources = Math.max(1, Math.min(12, Number(e.target.value) || 8));
  });
  studioWebSearch?.addEventListener("change", (e) => { state.knobs.web_search = e.target.checked; });
  knobStrict?.addEventListener("change", (e) => { state.knobs.strict = e.target.checked; });
  knobKey?.addEventListener("input", (e) => {
    state.knobs.api_key = e.target.value.trim();
    renderBadges();
  });
  applyChunkBtn?.addEventListener("click", async () => {
    const res = await fetch("/api/rechunk", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        chunk_size: Number(knobChunk?.value || 900),
        overlap: Number(knobOverlap?.value || 150),
      }),
    });
    const data = await res.json();
    if (data.ok) {
      state.kb = data.kb;
      renderDocs();
      renderBadges();
    }
  });

  // Hydrate initial state from backend & optional URL params from trial.html
  fetch("/api/health")
    .then((r) => r.json())
    .then((data) => {
      state.hasKey = Boolean(data.has_key);
      state.kb = data.kb;
      if (modelSelect && data.models?.length) {
        modelSelect.innerHTML = "";
        data.models.forEach((id) => {
          const opt = document.createElement("option");
          opt.value = id;
          opt.textContent = COPY.modelLabels[id] || id;
          modelSelect.appendChild(opt);
        });
        state.model = data.default_model || data.models[0];
        modelSelect.value = state.model;
      }

      const params = new URLSearchParams(window.location.search);
      const qBuddy = params.get("buddy");
      const qSilly = params.get("silliness");
      const qTopic = params.get("topic");
      if (qBuddy && COPY.buddies[qBuddy]) setBuddy(qBuddy);
      if (qSilly) {
        state.silliness = qSilly;
        const radio = document.querySelector(`input[name="silliness"][value="${CSS.escape(qSilly)}"]`);
        if (radio) radio.checked = true;
      }
      renderDocs();
      renderBadges();
      if (qTopic && chatInput) {
        chatInput.value = qTopic;
      }
    })
    .catch(() => {
      if (keyBadge) keyBadge.textContent = "Offline mode";
      renderBadges();
    });

  setBuddy("Beep-Boop Bob");
  renderBadges();
}
