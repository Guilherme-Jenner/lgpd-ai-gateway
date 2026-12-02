XRAY_HTML = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>LGPD AI Gateway — Raio-X ao Vivo</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: system-ui, -apple-system, sans-serif;
      background: #0f172a; color: #e2e8f0; height: 100vh; display: flex; flex-direction: column;
    }
    header {
      padding: 12px 20px; background: #1e293b; border-bottom: 1px solid #334155;
      display: flex; align-items: center; justify-content: space-between; gap: 12px;
    }
    header h1 { margin: 0; font-size: 16px; font-weight: 600; }
    .controls { display: flex; gap: 10px; align-items: center; font-size: 13px; }
    input[type="password"] {
      background: #0f172a; color: #e2e8f0; border: 1px solid #475569;
      border-radius: 6px; padding: 6px 10px; font-size: 13px;
    }
    main { flex: 1; display: grid; grid-template-columns: 1fr 1fr; min-height: 0; }
    .pane { display: flex; flex-direction: column; min-height: 0; padding: 16px; }
    .pane + .pane { border-left: 1px solid #334155; background: #0b1120; }
    .pane-title { font-size: 13px; text-transform: uppercase; letter-spacing: .06em; color: #94a3b8; margin: 0 0 10px; }
    #messages { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; padding-right: 4px; }
    .msg { padding: 10px 12px; border-radius: 8px; white-space: pre-wrap; line-height: 1.45; font-size: 14px; }
    .msg.user { background: #1d4ed8; align-self: flex-end; max-width: 85%; }
    .msg.assistant { background: #1e293b; align-self: flex-start; max-width: 90%; border: 1px solid #334155; }
    form { display: flex; gap: 8px; margin-top: 12px; }
    textarea {
      flex: 1; resize: none; height: 54px; background: #1e293b; color: #e2e8f0;
      border: 1px solid #475569; border-radius: 8px; padding: 10px; font-family: inherit; font-size: 14px;
    }
    button {
      background: #2563eb; color: #fff; border: none; border-radius: 8px;
      padding: 0 18px; font-weight: 600; cursor: pointer;
    }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    #traces { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 10px; }
    .trace-card {
      background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 12px; font-size: 13px;
    }
    .badges { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 8px; }
    .badge {
      padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; background: #334155;
    }
    .badge.hit { background: #15803d; color: #dcfce7; }
    .badge.pii { background: #b45309; color: #fef3c7; }
    .prompt-box {
      background: #0f172a; border: 1px solid #334155; border-radius: 6px; padding: 8px;
      font-family: ui-monospace, monospace; font-size: 12px; white-space: pre-wrap; color: #cbd5e1;
    }
  </style>
</head>
<body>
  <header>
    <h1>LGPD AI Gateway — Raio-X ao Vivo</h1>
    <div class="controls">
      <label>Chave de API: <input id="tenant" type="password" autocomplete="off" placeholder="GATEWAY_API_KEY" /></label>
      <label><input id="streamToggle" type="checkbox" checked /> Streaming SSE</label>
    </div>
  </header>
  <main>
    <section class="pane">
      <h2 class="pane-title">Chat (o usuário vê os dados restaurados)</h2>
      <div id="messages"></div>
      <form id="chatForm">
        <textarea id="prompt" placeholder="Ex.: Resuma: cliente CPF 529.982.247-25 pediu 2a via"></textarea>
        <button id="sendBtn" type="submit">Enviar</button>
      </form>
    </section>
    <section class="pane">
      <h2 class="pane-title">Raio-X (enquanto você digita + histórico que saiu para a IA)</h2>
      <div class="trace-card" style="margin-bottom: 12px; border-color: #2563eb;">
        <div class="badges">
          <span class="badge">PREVIEW AO VIVO (enquanto digita)</span>
          <span id="liveBadges" class="badge pii" style="display:none;"></span>
        </div>
        <div id="livePreview" class="prompt-box">Digite na caixa à esquerda para ver o mascaramento LGPD em tempo real...</div>
      </div>
      <div id="traces"></div>
    </section>
  </main>
  <script>
    const messagesEl = document.getElementById("messages");
    const tracesEl = document.getElementById("traces");
    const formEl = document.getElementById("chatForm");
    const promptEl = document.getElementById("prompt");
    const tenantEl = document.getElementById("tenant");
    const streamEl = document.getElementById("streamToggle");
    const sendBtn = document.getElementById("sendBtn");

    function addMsg(role, text) {
      const div = document.createElement("div");
      div.className = "msg " + role;
      div.textContent = text;
      messagesEl.appendChild(div);
      messagesEl.scrollTop = messagesEl.scrollHeight;
      return div;
    }

    function makeBadge(text, extraClass) {
      const span = document.createElement("span");
      span.className = "badge" + (extraClass ? " " + extraClass : "");
      span.textContent = text;
      return span;
    }

    function authHeaders(extra) {
      return Object.assign(
        { Authorization: "Bearer " + (tenantEl.value.trim() || "default") },
        extra || {}
      );
    }

    async function refreshTraces() {
      if (!tenantEl.value.trim()) return;
      const res = await fetch("/xray/traces?limit=15", {
        headers: authHeaders(),
      });
      if (!res.ok) return;
      const items = await res.json();
      tracesEl.textContent = "";
      for (const t of items) {
        const card = document.createElement("div");
        card.className = "trace-card";

        const badges = document.createElement("div");
        badges.className = "badges";
        badges.appendChild(makeBadge(t.tenant_id));
        badges.appendChild(makeBadge(t.model + " (" + t.route_tier + ")"));
        badges.appendChild(makeBadge(t.cached ? "CACHE HIT" : t.provider, t.cached ? "hit" : ""));
        badges.appendChild(makeBadge(t.streamed ? "SSE" : "JSON"));
        badges.appendChild(makeBadge(t.latency_ms + " ms"));
        if (t.masked_types.length > 0) {
          badges.appendChild(makeBadge("LGPD: " + t.masked_types.join(", "), "pii"));
        }

        const box = document.createElement("div");
        box.className = "prompt-box";
        box.textContent = t.masked_prompt;

        card.appendChild(badges);
        card.appendChild(box);
        tracesEl.appendChild(card);
      }
    }

    formEl.addEventListener("submit", async (e) => {
      e.preventDefault();
      const text = promptEl.value.trim();
      if (!text) return;
      promptEl.value = "";
      addMsg("user", text);
      const botDiv = addMsg("assistant", "...");
      sendBtn.disabled = true;

      try {
        const useStream = streamEl.checked;
        const res = await fetch("/v1/chat/completions", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "Authorization": "Bearer " + (tenantEl.value.trim() || "default"),
          },
          body: JSON.stringify({
            model: "auto",
            stream: useStream,
            messages: [{ role: "user", content: text }],
          }),
        });

        if (!res.ok) {
          botDiv.textContent = "Erro HTTP " + res.status + ": " + (await res.text());
        } else if (!useStream) {
          const data = await res.json();
          botDiv.textContent = data.choices[0].message.content;
        } else {
          botDiv.textContent = "";
          const reader = res.body.getReader();
          const decoder = new TextDecoder();
          let buf = "";
          while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            buf += decoder.decode(value, { stream: true });
            const lines = buf.split("\\n");
            buf = lines.pop() || "";
            for (const line of lines) {
              if (!line.startsWith("data: ")) continue;
              const raw = line.slice(6).trim();
              if (!raw || raw === "[DONE]") continue;
              const payload = JSON.parse(raw);
              const delta = payload.choices[0].delta.content;
              if (delta) botDiv.textContent += delta;
            }
          }
        }
      } catch (err) {
        botDiv.textContent = "Falha de rede: " + err;
      } finally {
        sendBtn.disabled = false;
        await refreshTraces();
      }
    });

    promptEl.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        formEl.requestSubmit();
      }
    });

    const livePreviewEl = document.getElementById("livePreview");
    const liveBadgesEl = document.getElementById("liveBadges");
    let previewTimer = null;

    promptEl.addEventListener("input", () => {
      clearTimeout(previewTimer);
      const text = promptEl.value;
      if (!text.trim()) {
        livePreviewEl.textContent = "Digite na caixa à esquerda para ver o mascaramento LGPD em tempo real...";
        liveBadgesEl.style.display = "none";
        return;
      }
      previewTimer = setTimeout(async () => {
        const res = await fetch("/xray/preview", {
          method: "POST",
          headers: authHeaders({ "Content-Type": "application/json" }),
          body: JSON.stringify({ text }),
        });
        if (!res.ok) return;
        const data = await res.json();
        livePreviewEl.textContent = data.masked_text;
        if (data.masked_types && data.masked_types.length > 0) {
          liveBadgesEl.textContent = "LGPD: " + data.masked_types.join(", ");
          liveBadgesEl.style.display = "inline-block";
        } else {
          liveBadgesEl.style.display = "none";
        }
      }, 120);
    });

    tenantEl.addEventListener("change", refreshTraces);
    setInterval(refreshTraces, 3000);
    refreshTraces();
  </script>
</body>
</html>
"""
