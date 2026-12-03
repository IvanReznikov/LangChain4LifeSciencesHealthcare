/* LifeScienceBench Agentic Research Workbench — Client Controller */
(() => {
  "use strict";

  const state = {
    view: "studio",
    mode: "auto",
    health: null,
    agentsData: null,
    selectedAgents: new Set(),
    activePreset: null,
    tools: [],
    toolsDomains: {},
    toolFilterKind: "all",
    toolFilterDomain: "all",
    toolSearch: "",
    activeTool: null,
    lastToolResult: null,
    attachments: { smiles: "", fasta_text: "", csv_text: "", fhir_text: "" },
    activeAttachKey: null,
    running: false,
    graph: null, // compiled StateGraph topology from /api/langgraph
    visited: [], // nodes visited by the latest graph-mode run (in order)
    lastGraphRun: null, // manifest of the latest graph-mode run (carries node_details)
    inspectedNode: null, // node currently shown in the Architecture tab's inspector
  };

  const ATTACH_SAMPLES = {
    smiles: "CC(=O)Oc1ccccc1C(=O)O",
    fasta_text:
      ">KRAS_HUMAN_1_50\nMTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGET",
    csv_text:
      "compound_id,smiles,ic50_nm,logp\nCMPD1,CC(=O)Oc1ccccc1C(=O)O,1200,1.19\nCMPD2,CC(C)Cc1ccc(C(C)C(=O)O)cc1,450,3.97\nCMPD3,CN1C=NC2=C1C(=O)N(C(=O)N2C)C,2400,-0.07",
    fhir_text: JSON.stringify(
      {
        resourceType: "Bundle",
        type: "collection",
        entry: [
          {
            resource: {
              resourceType: "Patient",
              id: "synth-001",
              gender: "female",
              birthDate: "1972-09-14",
            },
          },
          {
            resource: {
              resourceType: "Observation",
              id: "obs-egfr",
              status: "final",
              code: { text: "eGFR" },
              valueQuantity: { value: 62, unit: "mL/min/1.73m2" },
            },
          },
        ],
      },
      null,
      2
    ),
  };

  const ARCH_NODE_INFO = {
    input:
      "Research Query + Lab Artifacts: accepts natural-language questions alongside attached SMILES, FASTA, CSV, or FHIR JSON payloads.",
    safety:
      "Medical Safety Gate (mandatory): runs before all LLM and multi-agent pipelines. Blocks clinical actions (diagnose, treat, prescribe, dose, triage, patient messaging) to preserve research-only guardrails.",
    fast:
      "Fast ReAct Tool Loop (POST /runs): shortlists up to 48 high-relevance introspected tools (strictly below OpenAI's 128-tool cap), executes up to 4 chained tool calls safely, and falls back to the Direct Deterministic Engine when offline.",
    tools:
      "134 Registered Bench Tools: dynamically introspected Python signatures across chemistry (RDKit), biology/genomics, transcriptomics, clinical calculators, public biomedical APIs, and local hybrid RAG.",
    deep:
      "Deep 3-Round Peer Review (POST /runs/full): Round 1 dispatches selected specialist agents in parallel across any of the 32 domain agents.",
    critique:
      "Adversarial Cross-Review (Round 2): independent peer-review pass identifying inter-agent disagreements, methodological blind spots, and evidence strength before Round 3 synthesis.",
    graph:
      "LangGraph StateGraph (POST /runs/graph): checkpointed workflow (discover → router → supervisor_plan → execute_teams → after_execute_router → supervisor_review → discuss → report) whose path lights up on the execution graph above while it runs.",
    board:
      "3-Reviewer Independent Board: Domain Scientist, Methods & Statistics Critic, and Data Quality Reviewer evaluate findings independently without forced consensus.",
    report:
      "Final Synthesized Report & Provenance Manifest: structured Markdown, RDKit 2D molecular SVGs, step-by-step latency trace, warnings, and exportable JSON manifest.",
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  /* ── Safe Lightweight Markdown Renderer ─────────────────────── */
  function renderMarkdown(md) {
    const src = String(md || "");
    const lines = src.replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let inCode = false;
    let codeBuf = [];
    let listType = null;
    let tableRows = [];

    function flushList() {
      if (listType) {
        out.push(listType === "ol" ? "</ol>" : "</ul>");
        listType = null;
      }
    }

    function flushTable() {
      if (!tableRows.length) return;
      let html = '<div class="table-scroll"><table><thead><tr>';
      const header = tableRows[0];
      header.forEach((cell) => {
        html += `<th>${inlineMd(cell)}</th>`;
      });
      html += "</tr></thead><tbody>";
      const startIdx =
        tableRows.length > 1 && tableRows[1].every((c) => /^:?-+:?$/.test(c.trim()))
          ? 2
          : 1;
      for (let i = startIdx; i < tableRows.length; i++) {
        html += "<tr>";
        tableRows[i].forEach((cell) => {
          html += `<td>${inlineMd(cell)}</td>`;
        });
        html += "</tr>";
      }
      html += "</tbody></table></div>";
      out.push(html);
      tableRows = [];
    }

    // CommonMark-style flanking rules: `*` may emphasise inside a word, `_` may not,
    // so snake_case identifiers (boiled_egg_position, OPENAI_API_KEY) stay literal.
    function emphasize(s, marker, intraword) {
      const isWs = (ch) => ch === undefined || /\s/.test(ch);
      const isPunct = (ch) => ch !== undefined && /[!-/:-@[-`{-~]/.test(ch);
      const delims = [];
      for (let i = 0; i < s.length; i++) {
        if (s[i] !== marker || s[i - 1] === marker || s[i + 1] === marker) continue;
        const before = s[i - 1];
        const after = s[i + 1];
        const left = !isWs(after) && (!isPunct(after) || isWs(before) || isPunct(before));
        const right = !isWs(before) && (!isPunct(before) || isWs(after) || isPunct(after));
        const canOpen = left && (intraword || !right || isPunct(before));
        const canClose = right && (intraword || !left || isPunct(after));
        if (canOpen || canClose) delims.push({ i, canOpen, canClose });
      }
      const pairs = [];
      const openers = [];
      for (const d of delims) {
        if (d.canClose && openers.length) pairs.push([openers.pop(), d.i]);
        else if (d.canOpen) openers.push(d.i);
      }
      if (!pairs.length) return s;
      pairs.sort((a, b) => a[0] - b[0]);
      let out = "";
      let cursor = 0;
      let pi = 0;
      const closers = [];
      for (let i = 0; i < s.length; i++) {
        while (closers.length && closers[closers.length - 1] === i) {
          out += s.slice(cursor, i) + "</em>";
          closers.pop();
          cursor = i + 1;
        }
        if (pi < pairs.length && pairs[pi][0] === i) {
          out += s.slice(cursor, i) + "<em>";
          closers.push(pairs[pi][1]);
          pi++;
          cursor = i + 1;
        }
      }
      return out + s.slice(cursor);
    }

    function inlineMd(text) {
      let s = esc(text);
      // Stash resolved spans so later emphasis rules never touch their contents
      const slots = [];
      const stash = (html) => {
        slots.push(html);
        return `\x00${slots.length - 1}\x00`;
      };
      s = s.replace(/`([^`]+)`/g, (_, code) => stash(`<code>${code}</code>`));
      s = s.replace(/\*\*([^*]+)\*\*/g, (_, bold) => stash(`<strong>${bold}</strong>`));
      s = s.replace(
        /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
        (_, label, url) =>
          stash(`<a href="${url}" target="_blank" rel="noopener">${label}</a>`)
      );
      s = emphasize(s, "*", true);
      s = emphasize(s, "_", false);
      // restore stashed spans recursively: a stashed <strong> or <a> may itself hold a
      // <code> token ("**a `x` b**"); every slot holds pre-escaped text, so looping is safe
      let out = s;
      for (let pass = 0; /\x00\d+\x00/.test(out) && pass < 10; pass++) {
        out = out.replace(/\x00(\d+)\x00/g, (_, i) => slots[Number(i)]);
      }
      return out;
    }

    for (const rawLine of lines) {
      const line = rawLine;
      if (line.trim().startsWith("```")) {
        flushList();
        flushTable();
        if (!inCode) {
          inCode = true;
          codeBuf = [];
        } else {
          out.push(`<pre><code>${esc(codeBuf.join("\n"))}</code></pre>`);
          inCode = false;
        }
        continue;
      }
      if (inCode) {
        codeBuf.push(line);
        continue;
      }

      if (/^\s*\|.*\|\s*$/.test(line)) {
        flushList();
        // Split on unescaped pipes so a literal "\|" inside a cell survives
        const cells = line
          .trim()
          .replace(/^\|/, "")
          .replace(/\|$/, "")
          .split(/(?<!\\)\|/)
          .map((c) => c.trim().replace(/\\\|/g, "|"));
        tableRows.push(cells);
        continue;
      } else {
        flushTable();
      }

      if (/^---+$/.test(line.trim())) {
        flushList();
        out.push("<hr />");
        continue;
      }

      const hMatch = line.match(/^(#{1,4})\s+(.*)$/);
      if (hMatch) {
        flushList();
        const lvl = hMatch[1].length;
        out.push(`<h${lvl}>${inlineMd(hMatch[2])}</h${lvl}>`);
        continue;
      }

      if (line.trim().startsWith(">")) {
        flushList();
        out.push(`<blockquote>${inlineMd(line.trim().slice(1).trim())}</blockquote>`);
        continue;
      }

      const ulMatch = line.match(/^\s*[-*]\s+(.*)$/);
      if (ulMatch) {
        if (listType !== "ul") {
          flushList();
          listType = "ul";
          out.push("<ul>");
        }
        out.push(`<li>${inlineMd(ulMatch[1])}</li>`);
        continue;
      }

      const olMatch = line.match(/^\s*\d+\.\s+(.*)$/);
      if (olMatch) {
        if (listType !== "ol") {
          flushList();
          listType = "ol";
          out.push("<ol>");
        }
        out.push(`<li>${inlineMd(olMatch[1])}</li>`);
        continue;
      }

      flushList();
      if (line.trim() === "") {
        continue;
      }
      out.push(`<p>${inlineMd(line)}</p>`);
    }

    if (inCode) {
      out.push(`<pre><code>${esc(codeBuf.join("\n"))}</code></pre>`);
    }
    flushList();
    flushTable();
    return out.join("\n");
  }

  /* ── Theme & Navigation ─────────────────────────────────────── */
  function initTheme() {
    const saved = localStorage.getItem("lsb_theme") || "light";
    applyTheme(saved);
    $("#btn-theme").addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme") || "light";
      applyTheme(cur === "light" ? "dark" : "light");
    });
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("lsb_theme", theme);
    $("#btn-theme").textContent = theme === "light" ? "Dark" : "Light";
  }

  // Sent with requests so server-rendered SVGs (molecules) use the right palette
  const currentTheme = () =>
    document.documentElement.getAttribute("data-theme") === "dark" ? "dark" : "light";

  function switchView(viewName) {
    state.view = viewName;
    $$(".nav-item").forEach((btn) =>
      btn.classList.toggle("active", btn.dataset.view === viewName)
    );
    $$(".view").forEach((sec) =>
      sec.classList.toggle("active", sec.id === `view-${viewName}`)
    );
    if (viewName === "corpus") loadCorpus();
    if (viewName === "architecture") {
      loadGraph();
      loadRecentRuns();
    }
  }

  /* ── Initial Data Bootstrap ─────────────────────────────────── */
  async function loadHealth() {
    const res = await fetch("/api/health");
    const data = await res.json();
    state.health = data;

    $("#pill-counts").textContent = `${data.agent_count} Agents · ${data.tool_count} Tools`;
    $("#nav-tool-badge").textContent = String(data.tool_count);
    $("#nav-agent-badge").textContent = String(data.agent_count);

    const llmPill = $("#pill-llm");
    if (data.llm_configured) {
      llmPill.textContent = `${data.provider}: ${data.model}`;
      llmPill.className = "status-pill ok";
    } else {
      llmPill.textContent = "Offline · Deterministic Tools";
      llmPill.className = "status-pill warn";
      llmPill.title =
        "No LLM key: every mode runs without LLM synthesis (keyword routing, quoted tool output and evidence). Set OPENAI_API_KEY or DEEPSEEK_API_KEY in .env to enable it.";
    }

    renderDiagnostics(data.diagnostics);
  }

  async function loadAgents() {
    const res = await fetch("/api/agents");
    const data = await res.json();
    state.agentsData = data;
    renderPresets();
    renderAgentSidebar();
    renderArchAgentsTable();
  }

  async function loadTools() {
    const res = await fetch("/api/tools");
    const data = await res.json();
    const kindRank = { local: 0, live_api: 1, llm: 2 };
    state.tools = (data.tools || []).sort((a, b) => {
      const ka = kindRank[a.execution_kind] ?? 3;
      const kb = kindRank[b.execution_kind] ?? 3;
      if (ka !== kb) return ka - kb;
      const ea = a.example ? 0 : 1;
      const eb = b.example ? 0 : 1;
      if (ea !== eb) return ea - eb;
      return a.name.localeCompare(b.name);
    });
    state.toolsDomains = data.domains || {};
    renderDomainPills();
    renderToolList();
    // Auto-select a high-value local chemistry tool on first open
    const defaultTool =
      state.tools.find((t) => t.name === "druglikeness_panel") || state.tools[0];
    if (defaultTool) selectTool(defaultTool);
  }

  /* ── Research Studio: Agents & Presets ──────────────────────── */
  function renderPresets() {
    const wrap = $("#preset-list");
    if (!state.agentsData) return;
    wrap.innerHTML = state.agentsData.presets
      .map(
        (p) =>
          `<button class="preset-chip ${state.activePreset === p.id ? "active" : ""}" data-preset="${esc(p.id)}" title="${esc(p.description)}" type="button">${esc(p.label)}</button>`
      )
      .join("");
    $$(".preset-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = state.agentsData.presets.find((p) => p.id === btn.dataset.preset);
        if (!preset) return;
        state.activePreset = preset.id;
        state.selectedAgents = new Set(preset.agents);
        renderPresets();
        renderAgentSidebar();
      });
    });
  }

  function renderAgentSidebar() {
    const wrap = $("#agent-roster-sidebar");
    const query = ($("#agent-search").value || "").trim().toLowerCase();
    if (!state.agentsData) return;

    const countEl = $("#selected-agent-count");
    countEl.textContent = state.selectedAgents.size
      ? `${state.selectedAgents.size} selected`
      : "Auto";

    const htmlParts = [];
    for (const team of state.agentsData.teams) {
      const matched = team.agents.filter(
        (a) =>
          !query ||
          a.name.toLowerCase().includes(query) ||
          a.display_name.toLowerCase().includes(query) ||
          a.domain.toLowerCase().includes(query)
      );
      if (!matched.length) continue;
      htmlParts.push(`<div class="agent-group"><div class="agent-group-label">${esc(team.label)}</div>`);
      for (const a of matched) {
        const checked = state.selectedAgents.has(a.name) ? "checked" : "";
        htmlParts.push(
          `<label class="agent-row" title="${esc(a.description)}">
            <input type="checkbox" value="${esc(a.name)}" ${checked} />
            <span class="a-name">${esc(a.display_name)}</span>
            <span class="a-count">${a.tool_count}t</span>
          </label>`
        );
      }
      htmlParts.push("</div>");
    }
    wrap.innerHTML = htmlParts.join("");
    $$("#agent-roster-sidebar input[type='checkbox']").forEach((cb) => {
      cb.addEventListener("change", () => {
        state.activePreset = null;
        if (cb.checked) state.selectedAgents.add(cb.value);
        else state.selectedAgents.delete(cb.value);
        renderPresets();
        $("#selected-agent-count").textContent = state.selectedAgents.size
          ? `${state.selectedAgents.size} selected`
          : "Auto";
      });
    });
  }

  /* ── Research Studio: Attachments ───────────────────────────── */
  function initAttachments() {
    $$(".attach-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        const key = chip.dataset.attach;
        state.activeAttachKey = key;
        const labels = {
          smiles: "SMILES Molecule(s)",
          fasta_text: "FASTA Sequence Record(s)",
          csv_text: "CSV Assay / Omics Table",
          fhir_text: "FHIR JSON Resource / Bundle",
        };
        $("#attach-drawer-title").textContent = `Attach ${labels[key] || key}`;
        $("#attach-drawer-input").value = state.attachments[key] || "";
        $("#attach-drawer").classList.remove("hidden");
        $("#attach-drawer-input").focus();
      });
    });

    $("#attach-drawer-input").addEventListener("input", () => {
      if (state.activeAttachKey) {
        state.attachments[state.activeAttachKey] = $("#attach-drawer-input").value;
        updateAttachIndicators();
      }
    });

    $("#btn-attach-sample").addEventListener("click", () => {
      if (!state.activeAttachKey) return;
      const sample = ATTACH_SAMPLES[state.activeAttachKey] || "";
      $("#attach-drawer-input").value = sample;
      state.attachments[state.activeAttachKey] = sample;
      updateAttachIndicators();
    });

    $("#btn-attach-close").addEventListener("click", () => {
      $("#attach-drawer").classList.add("hidden");
    });
  }

  function updateAttachIndicators() {
    const activeNames = [];
    $$(".attach-chip").forEach((chip) => {
      const k = chip.dataset.attach;
      const filled = Boolean((state.attachments[k] || "").trim());
      chip.classList.toggle("has-data", filled);
      if (filled) activeNames.push(k.replace("_text", "").toUpperCase());
    });
    $("#attach-active-summary").textContent = activeNames.length
      ? `Attached: ${activeNames.join(", ")}`
      : "";
  }

  /* ── Research Studio: Streaming Execution ───────────────────── */
  function appendUserMessage(question, mode, agents) {
    $("#studio-welcome")?.classList.add("hidden");
    const stream = $("#chat-stream");
    const card = document.createElement("div");
    card.className = "msg-card user";
    const agentBadge = agents.length
      ? `<span class="badge">${esc(agents.join(", "))}</span>`
      : '<span class="badge">Auto Agents</span>';
    card.innerHTML = `
      <div class="msg-meta">
        <span class="msg-role">Researcher</span>
        <span class="badge">${esc(mode)}</span>
        ${agentBadge}
      </div>
      <div class="md-body">${renderMarkdown(question)}</div>
    `;
    stream.appendChild(card);
    stream.scrollTop = stream.scrollHeight;
  }

  function createAssistantMessageCard() {
    const stream = $("#chat-stream");
    const card = document.createElement("div");
    card.className = "msg-card assistant";
    card.innerHTML = `
      <div class="msg-meta">
        <span class="msg-role">LifeScienceBench</span>
        <span class="badge" data-role="mode-badge">Running…</span>
        <span class="muted-small" data-role="latency"></span>
      </div>
      <details class="trace-box" open>
        <summary data-role="trace-summary">Execution trace (streaming…)</summary>
        <div class="trace-steps" data-role="trace-steps"></div>
      </details>
      <div class="route-strip hidden" data-role="route-strip" aria-label="StateGraph path"></div>
      <div class="svg-gallery hidden" data-role="svg-gallery"></div>
      <div class="md-body" data-role="answer-body"><p class="muted-small">Dispatching agents &amp; bench tools…</p></div>
      <div class="msg-actions hidden" data-role="msg-actions"></div>
    `;
    // a node chip in the route strip opens that node in the Architecture inspector
    const strip = card.querySelector('[data-role="route-strip"]');
    const openChip = (target) => {
      const chip = target.closest("[data-node]");
      if (chip) inspectNode(chip.dataset.node);
    };
    strip.addEventListener("click", (e) => openChip(e.target));
    strip.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openChip(e.target);
      }
    });
    stream.appendChild(card);
    stream.scrollTop = stream.scrollHeight;
    return card;
  }

  function appendTraceStep(card, step) {
    const list = card.querySelector('[data-role="trace-steps"]');
    const row = document.createElement("div");
    row.className = "trace-step";
    const status = step.status || "running";
    const badgeCls =
      status === "blocked" || status === "error"
        ? "blocked"
        : status === "success"
        ? "success"
        : status === "abstain" || status === "none"
        ? "warn"
        : "";
    row.innerHTML = `
      <span class="trace-ms">${esc(step.elapsed_ms ?? 0)} ms</span>
      <span class="badge ${badgeCls}">${esc(step.tool || step.phase || "step")}</span>
      <div>
        <div>${esc(step.message || "")}</div>
        ${step.detail ? `<div class="trace-detail">${esc(step.detail)}</div>` : ""}
      </div>
    `;
    list.appendChild(row);
    const count = list.children.length;
    card.querySelector('[data-role="trace-summary"]').textContent =
      `Execution trace (${count} step${count === 1 ? "" : "s"})`;
    // Graph-mode steps carry the StateGraph node they came from: grow the route strip
    if (step.node && step.phase !== "done") {
      const strip = card.querySelector('[data-role="route-strip"]');
      const last = state.visited[state.visited.length - 1];
      if (last !== step.node) {
        state.visited.push(step.node);
        const prev = state.visited[state.visited.length - 2];
        const labels = Object.fromEntries(
          (state.graph?.topology?.nodes || []).map((n) => [n.id, n.label])
        );
        strip.classList.remove("hidden");
        strip.insertAdjacentHTML(
          "beforeend",
          `${prev ? '<span class="route-arrow" aria-hidden="true">→</span>' : ""}` +
            `<span class="route-chip${status === "blocked" ? " blocked" : ""}" data-node="${esc(step.node)}" role="button" tabindex="0" title="Open this node in the Architecture inspector">${esc(labels[step.node] || step.node)}</span>`
        );
        strip.scrollLeft = strip.scrollWidth;
      }
      markGraphPath(state.visited);
    }
    $("#chat-stream").scrollTop = $("#chat-stream").scrollHeight;
  }

  function finalizeAssistantCard(card, payload) {
    const modeBadge = card.querySelector('[data-role="mode-badge"]');
    modeBadge.textContent = `${payload.mode} · ${payload.status}`;
    modeBadge.className = `badge ${payload.status === "blocked" ? "blocked" : "success"}`;
    if (payload.status === "blocked") card.classList.add("blocked");

    card.querySelector('[data-role="latency"]').textContent =
      `${payload.elapsed_ms ?? 0} ms · Run ${String(payload.run_id || "").slice(0, 8)}`;

    // Collapse trace once finished unless blocked
    if (payload.status !== "blocked") {
      card.querySelector(".trace-box").removeAttribute("open");
    }

    // Molecule SVGs
    const svgs = payload.artifacts?.filter((a) => a.type === "molecule_svg") || [];
    if (svgs.length) {
      const gal = card.querySelector('[data-role="svg-gallery"]');
      gal.classList.remove("hidden");
      gal.innerHTML = svgs
        .map(
          (a) =>
            `<div class="svg-card">${a.svg}<code>${esc(a.label)}</code></div>`
        )
        .join("");
    }

    // Answer markdown
    card.querySelector('[data-role="answer-body"]').innerHTML = renderMarkdown(
      payload.markdown || ""
    );

    // Export / provenance actions
    const actions = card.querySelector('[data-role="msg-actions"]');
    actions.classList.remove("hidden");
    actions.innerHTML = `
      <button class="ghost-btn" data-act="copy-md" type="button">Copy Markdown</button>
      <button class="ghost-btn" data-act="export-json" type="button">Export Provenance JSON</button>
    `;
    actions.querySelector('[data-act="copy-md"]').addEventListener("click", (e) => {
      navigator.clipboard?.writeText(payload.markdown || "");
      e.target.textContent = "Copied!";
      setTimeout(() => (e.target.textContent = "Copy Markdown"), 1500);
    });
    actions.querySelector('[data-act="export-json"]').addEventListener("click", () => {
      const blob = new Blob([JSON.stringify(payload, null, 2)], {
        type: "application/json",
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `lifesciencebench-run-${String(payload.run_id || "manifest").slice(0, 8)}.json`;
      a.click();
      URL.revokeObjectURL(url);
    });

    card.scrollIntoView({ behavior: "smooth", block: "start" });
    // graph-mode runs describe what every node did: keep it for the Architecture inspector
    if (payload.mode === "graph" && payload.manifest?.node_details) setLastGraphRun(payload.manifest);
  }

  async function runStudioQuery(question, overrideMode = null) {
    const q = (question || "").trim();
    if (!q || state.running) return;

    state.running = true;
    $("#btn-send").disabled = true;
    $("#btn-send").textContent = "Running…";

    const mode = overrideMode || state.mode;
    const activeAgents = Array.from(state.selectedAgents);
    state.visited = [];

    appendUserMessage(q, mode, activeAgents);
    const card = createAssistantMessageCard();

    const body = {
      question: q,
      mode,
      active_agents: activeAgents.length ? activeAgents : null,
      force_multi_agent: mode === "multi" || (activeAgents.length > 1 && mode === "deep"),
      smiles: state.attachments.smiles.trim() || null,
      fasta_text: state.attachments.fasta_text.trim() || null,
      csv_text: state.attachments.csv_text.trim() || null,
      fhir_text: state.attachments.fhir_text.trim() || null,
      theme: currentTheme(),
    };

    try {
      const res = await fetch("/api/runs/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok || !res.body) {
        throw new Error(`HTTP ${res.status}`);
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let settled = false; // a terminal event (result or error) was received

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split("\n\n");
        buffer = parts.pop() || "";
        for (const chunk of parts) {
          const line = chunk.trim();
          if (!line.startsWith("data:")) continue;
          const raw = line.slice(5).trim();
          if (raw === "[DONE]") continue;
          let evt;
          try {
            evt = JSON.parse(raw);
          } catch {
            continue;
          }
          if (evt.type === "trace" && evt.step) {
            appendTraceStep(card, evt.step);
          } else if (evt.type === "result" && evt.payload) {
            settled = true;
            finalizeAssistantCard(card, evt.payload);
          } else if (evt.type === "error") {
            settled = true;
            card.querySelector('[data-role="answer-body"]').innerHTML =
              `<p style="color:var(--danger)"><strong>Error:</strong> ${esc(evt.detail)}</p>`;
          }
        }
      }
      if (!settled) {
        // the stream closed without a result (proxy timeout, dropped connection): never
        // leave the card on "Running…"
        throw new Error("The run ended without a result - the connection was closed. Please run it again.");
      }
    } catch (err) {
      card.querySelector('[data-role="mode-badge"]').textContent = "Error";
      card.querySelector('[data-role="mode-badge"]').className = "badge error";
      card.querySelector('[data-role="answer-body"]').innerHTML =
        `<p style="color:var(--danger)"><strong>Request failed:</strong> ${esc(err.message)}</p>`;
    } finally {
      state.running = false;
      $("#btn-send").disabled = false;
      $("#btn-send").textContent = "Run Research";
    }
  }

  /* ── Tool Lab (134 Tools) ───────────────────────────────────── */
  function renderDomainPills() {
    const wrap = $("#tool-domain-pills");
    const entries = Object.entries(state.toolsDomains).sort((a, b) => b[1] - a[1]);
    const pills = [
      `<button class="domain-pill ${state.toolFilterDomain === "all" ? "active" : ""}" data-domain="all" type="button">all (${state.tools.length})</button>`,
      ...entries.map(
        ([dom, cnt]) =>
          `<button class="domain-pill ${state.toolFilterDomain === dom ? "active" : ""}" data-domain="${esc(dom)}" type="button">${esc(dom)} (${cnt})</button>`
      ),
    ];
    wrap.innerHTML = pills.join("");
    $$(".domain-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.toolFilterDomain = btn.dataset.domain;
        renderDomainPills();
        renderToolList();
      });
    });
  }

  function renderToolList() {
    const list = $("#tool-list");
    const q = state.toolSearch.trim().toLowerCase();
    const filtered = state.tools.filter((t) => {
      if (state.toolFilterDomain !== "all" && t.domain !== state.toolFilterDomain) return false;
      if (state.toolFilterKind !== "all" && t.execution_kind !== state.toolFilterKind) return false;
      if (
        q &&
        !t.name.toLowerCase().includes(q) &&
        !t.domain.toLowerCase().includes(q) &&
        !(t.description || "").toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });

    $("#tools-counter").textContent = `${filtered.length} of ${state.tools.length} tools`;

    list.innerHTML = filtered
      .map((t) => {
        const active = state.activeTool && state.activeTool.name === t.name ? "active" : "";
        const kindLbl =
          t.execution_kind === "local"
            ? "Local"
            : t.execution_kind === "live_api"
            ? "API"
            : "LLM";
        return `
          <button class="tool-item ${active}" data-tool="${esc(t.name)}" type="button">
            <div class="tool-item-top">
              <span class="tool-item-name">${esc(t.name)}</span>
              <span class="badge ${esc(t.execution_kind)}">${kindLbl}</span>
            </div>
            <div class="tool-item-desc">${esc(t.description)}</div>
          </button>
        `;
      })
      .join("");

    $$(".tool-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tool = state.tools.find((t) => t.name === btn.dataset.tool);
        if (tool) selectTool(tool);
      });
    });
  }

  function selectTool(tool) {
    state.activeTool = tool;
    state.lastToolResult = null;
    renderToolList();

    $("#tool-detail-empty").classList.add("hidden");
    $("#tool-detail").classList.remove("hidden");
    $("#tool-output-wrap").classList.add("hidden");
    $("#tool-run-status").textContent = "";

    $("#td-name").textContent = tool.name;
    $("#td-domain").textContent = tool.domain;
    const kindMap = { local: "Local Offline", live_api: "Public API", llm: "LLM Knowledge" };
    $("#td-kind").textContent = kindMap[tool.execution_kind] || tool.execution_kind;
    $("#td-kind").className = `badge ${tool.execution_kind}`;
    $("#td-danger").classList.toggle("hidden", !tool.is_dangerous);
    $("#td-desc").textContent = tool.description || "";
    $("#btn-tool-example").classList.toggle("hidden", !tool.example);

    const isClinical = ["medical", "healthcare", "clinical"].includes(tool.domain);
    $("#td-clinical-banner").classList.toggle("hidden", !isClinical);

    renderToolForm(tool);
  }

  function renderToolForm(tool, presetValues = null) {
    const grid = $("#tool-form-fields");
    const props = tool.parameters?.properties || {};
    const reqSet = new Set(tool.parameters?.required || []);
    const entries = Object.entries(props);

    if (!entries.length) {
      grid.innerHTML =
        '<div class="field full"><span class="muted-small">This tool takes no required parameters.</span></div>';
      return;
    }

    grid.innerHTML = entries
      .map(([pname, pdef]) => {
        const isReq = reqSet.has(pname);
        const val =
          presetValues && presetValues[pname] !== undefined
            ? presetValues[pname]
            : pdef.default !== undefined && pdef.default !== null
            ? pdef.default
            : "";

        if (pdef.type === "boolean") {
          return `
            <div class="field checkbox-field">
              <input id="tf-${esc(pname)}" name="${esc(pname)}" type="checkbox" ${val ? "checked" : ""} />
              <label for="tf-${esc(pname)}">${esc(pname)}</label>
            </div>
          `;
        }

        const isMulti = Boolean(pdef.x_multiline);
        const cls = isMulti || entries.length === 1 ? "field full" : "field";
        const star = isReq ? '<span class="req-star">*</span>' : "";
        const hint = pdef.description || "";

        if (isMulti) {
          return `
            <div class="${cls}">
              <label for="tf-${esc(pname)}">${esc(pname)}${star}</label>
              <textarea id="tf-${esc(pname)}" name="${esc(pname)}" rows="4" placeholder="Enter value — one item per line">${esc(val)}</textarea>
              ${hint ? `<span class="hint">${esc(hint)}</span>` : ""}
            </div>
          `;
        }

        const inputType = pdef.type === "integer" || pdef.type === "number" ? "number" : "text";
        const step = pdef.type === "number" ? 'step="any"' : "";
        const placeholder = inputType === "number" ? "Enter number" : "Enter value";
        return `
          <div class="${cls}">
            <label for="tf-${esc(pname)}">${esc(pname)}${star}</label>
            <input id="tf-${esc(pname)}" name="${esc(pname)}" type="${inputType}" ${step} value="${esc(val)}" placeholder="${placeholder}" />
            ${hint ? `<span class="hint">${esc(hint)}</span>` : ""}
          </div>
        `;
      })
      .join("");
  }

  function collectToolArgs(tool) {
    const props = tool.parameters?.properties || {};
    const args = {};
    for (const [pname, pdef] of Object.entries(props)) {
      const el = document.getElementById(`tf-${pname}`);
      if (!el) continue;
      if (pdef.type === "boolean") {
        args[pname] = el.checked;
      } else if (pdef.type === "integer" || pdef.type === "number") {
        if (el.value !== "") args[pname] = Number(el.value);
      } else if (el.value !== "") {
        args[pname] = el.value;
      }
    }
    return args;
  }

  async function executeSelectedTool(e) {
    e.preventDefault();
    const tool = state.activeTool;
    if (!tool) return;

    const args = collectToolArgs(tool);
    $("#btn-tool-run").disabled = true;
    $("#tool-run-status").textContent = "Executing…";

    try {
      const res = await fetch(`/api/tools/${encodeURIComponent(tool.name)}/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ args, question: args.question || "", theme: currentTheme() }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      state.lastToolResult = { tool: tool.name, args, response: data };
      renderToolOutput(tool.name, args, data);
      $("#tool-run-status").textContent = `Completed in ${data.elapsed_ms} ms`;
    } catch (err) {
      $("#tool-run-status").textContent = `Error: ${err.message}`;
    } finally {
      $("#btn-tool-run").disabled = false;
    }
  }

  function renderToolOutput(toolName, args, payload) {
    const env = payload.result || {};
    const wrap = $("#tool-output-wrap");
    wrap.classList.remove("hidden");

    const status = env.status || "unknown";
    const badge = $("#to-status-badge");
    badge.textContent = status;
    badge.className = `badge ${status}`;
    $("#to-summary").textContent = env.summary || "(no summary)";
    $("#to-latency").textContent = `${payload.elapsed_ms ?? 0} ms`;

    // Warnings
    const warnBox = $("#to-warnings");
    const warns = env.warnings || [];
    if (warns.length) {
      warnBox.classList.remove("hidden");
      warnBox.innerHTML =
        "<strong>Caveats &amp; Warnings</strong><ul>" +
        warns.map((w) => `<li>${esc(w)}</li>`).join("") +
        "</ul>";
    } else {
      warnBox.classList.add("hidden");
    }

    // 2D Structure SVGs
    const svgs = payload.svg_previews || [];
    const svgBox = $("#to-svgs");
    if (svgs.length) {
      svgBox.classList.remove("hidden");
      svgBox.innerHTML = svgs
        .map(
          (item) =>
            `<div class="svg-card">${item.svg}<code>${esc(item.smiles)}</code></div>`
        )
        .join("");
    } else {
      svgBox.classList.add("hidden");
    }

    // Scalar Metrics + Auto Tables (longer text values become notes, not cramped tiles)
    const data = env.data && typeof env.data === "object" ? env.data : {};
    const scalars = [];
    const notes = [];
    const tableBlocks = [];

    for (const [k, v] of Object.entries(data)) {
      if (v === null || v === undefined) continue;
      if (typeof v === "string" || typeof v === "number" || typeof v === "boolean") {
        if (String(v).length <= 44) scalars.push([k, v]);
        else if (String(v).length <= 240) notes.push([k, v]);
      } else if (Array.isArray(v) && v.length && typeof v[0] === "object" && !Array.isArray(v[0])) {
        const cols = Object.keys(v[0]).filter((c) => typeof v[0][c] !== "object").slice(0, 10);
        if (cols.length) {
          let tbl = `<div><div class="code-label">${esc(k)} (${v.length})</div><div class="table-scroll"><table class="data-table"><thead><tr>`;
          cols.forEach((c) => (tbl += `<th>${esc(c)}</th>`));
          tbl += "</tr></thead><tbody>";
          v.slice(0, 25).forEach((row) => {
            tbl += "<tr>";
            cols.forEach((c) => (tbl += `<td>${esc(row[c] ?? "")}</td>`));
            tbl += "</tr>";
          });
          tbl += "</tbody></table></div></div>";
          tableBlocks.push(tbl);
        }
      } else if (typeof v === "object" && !Array.isArray(v)) {
        // Flatten 1-level nested scalar dicts (like renal_function / liver_scores sub-objects)
        for (const [subK, subV] of Object.entries(v)) {
          if (
            (typeof subV === "string" || typeof subV === "number" || typeof subV === "boolean") &&
            String(subV).length <= 80 &&
            scalars.length < 16
          ) {
            scalars.push([`${k}.${subK}`, subV]);
          }
        }
      }
    }

    const metricsBox = $("#to-metrics");
    if (scalars.length) {
      metricsBox.classList.remove("hidden");
      metricsBox.innerHTML = scalars
        .slice(0, 16)
        .map(
          ([k, v]) =>
            `<div class="metric-tile"><div class="m-key">${esc(k.replace(/_/g, " "))}</div><div class="m-val">${esc(v)}</div></div>`
        )
        .join("");
    } else {
      metricsBox.classList.add("hidden");
    }

    $("#to-tables").innerHTML =
      notes
        .map(([k, v]) => `<div class="tool-note"><span class="code-label">${esc(k.replace(/_/g, " "))}</span>${esc(v)}</div>`)
        .join("") + tableBlocks.join("");
    $("#to-raw-json").textContent = JSON.stringify(env, null, 2);

    const pyArgs = Object.entries(args)
      .map(([k, v]) => `${k}=${JSON.stringify(v)}`)
      .join(", ");
    $("#to-python-snippet").textContent =
      `from langgraph_app.bootstrap import bootstrap\n` +
      `from langgraph_app.tools.registry import get_tool\n\n` +
      `bootstrap()\n` +
      `res = get_tool(${JSON.stringify(toolName)}).func(${pyArgs})\n` +
      `print(res["status"], res["summary"])`;
  }

  /* ── Evidence Corpus (RAG) ──────────────────────────────────── */
  async function loadCorpus() {
    const res = await fetch("/api/corpus");
    const data = await res.json();
    $("#nav-corpus-badge").textContent = String(data.count || 0);
    const list = $("#corpus-doc-list");
    if (!data.documents?.length) {
      list.innerHTML =
        '<div class="empty-detail small">No documents indexed yet. Ingest a note or abstract below.</div>';
      return;
    }
    list.innerHTML = data.documents
      .map(
        (d) => `
      <div class="corpus-doc-item">
        <div class="corpus-doc-top">
          <strong><code>${esc(d.name)}</code></strong>
          <div>
            <span class="badge">${d.chunks} chunk${d.chunks === 1 ? "" : "s"} · ${d.size_bytes} B</span>
            <button class="link-btn" data-del-doc="${esc(d.name)}" style="color:var(--danger);" type="button">Delete</button>
          </div>
        </div>
        <div class="corpus-doc-preview">${esc(d.preview)}</div>
      </div>`
      )
      .join("");

    $$("[data-del-doc]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const fname = btn.dataset.delDoc;
        await fetch(`/api/corpus/${encodeURIComponent(fname)}`, { method: "DELETE" });
        loadCorpus();
      });
    });
  }

  /* ── Architecture, Diagnostics & Recent Runs ────────────────── */
  // Embeds the compiled StateGraph (/api/langgraph) and lights up the visited path
  async function loadGraph() {
    const wrap = $("#lg-graph-wrap");
    if (!wrap) return;
    try {
      const res = await fetch("/api/langgraph", { cache: "no-store" });
      const data = await res.json();
      state.graph = data;
      wrap.innerHTML = data.svg || "";
      const svg = wrap.querySelector("svg");
      if (svg) {
        svg.removeAttribute("width");
        svg.removeAttribute("height");
        svg.setAttribute("preserveAspectRatio", "xMidYMin meet");
      }
      wrap.querySelectorAll(".lg-node").forEach((node) => {
        const open = () => renderInspector(node.dataset.node);
        node.addEventListener("click", open);
        node.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            open();
          }
        });
      });
      // a run recorded before this page loaded (or in another tab) is still inspectable
      if (data.last_graph_run?.node_details && !state.lastGraphRun) state.lastGraphRun = data.last_graph_run;
      markGraphPath(state.visited.length ? state.visited : data.last_graph_run?.visited_nodes || []);
      // open on the node that did the work, so the inspector is never an empty box
      if (!state.inspectedNode) {
        renderInspector(
          state.lastGraphRun?.node_details?.execute_teams ? "execute_teams" : (data.topology?.nodes || [])[0]?.id
        );
      } else {
        renderInspector(state.inspectedNode);
      }
    } catch (err) {
      wrap.innerHTML = `<div class="empty-detail small">StateGraph unavailable: ${esc(err.message)}</div>`;
    }
  }

  /* ── Node inspector: what each StateGraph node did in the last run ── */
  function setLastGraphRun(manifest) {
    state.lastGraphRun = manifest;
    if (state.inspectedNode) renderInspector(state.inspectedNode);
  }

  function inspectNode(id) {
    switchView("architecture");
    renderInspector(id);
    $("#lg-inspector")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function badgeFor(status) {
    const cls =
      status === "success" || status === "passed"
        ? "success"
        : status === "blocked" || status === "error"
          ? "blocked"
          : status === "abstain" || status === "none" || status === "review_required"
            ? "warn"
            : "";
    return `<span class="badge ${cls}">${esc(status || "?")}</span>`;
  }

  function kvTable(rows) {
    // label/value pairs; empty values are dropped so the table stays short
    const shown = rows.filter(([, v]) => v !== undefined && v !== null && v !== "" && !(Array.isArray(v) && !v.length));
    if (!shown.length) return "";
    return `<table class="insp-kv">${shown
      .map(([k, v]) => {
        const text = Array.isArray(v) ? v.join(", ") : typeof v === "object" ? JSON.stringify(v) : String(v);
        return `<tr><th>${esc(k)}</th><td>${esc(text)}</td></tr>`;
      })
      .join("")}</table>`;
  }

  function preBlock(label, text) {
    if (!text) return "";
    return `<div class="insp-pre-wrap"><div class="code-label">${esc(label)}</div><pre class="insp-pre">${esc(text)}</pre></div>`;
  }

  // Dispatched teams: who was sent, the role they play and the tools they bring
  function teamRoster(teams) {
    if (!teams?.length) return "";
    return `<div class="insp-teams">${teams
      .map((a) => (typeof a === "string" ? { agent: a } : a))
      .map(
        (a) => `<div class="insp-team insp-roster">
          <div class="insp-sum"><strong>${esc(a.agent)}</strong>${
            a.domain ? `<span class="badge">${esc(a.domain)}</span>` : ""
          }${a.tools?.length ? `<span class="insp-count">${a.tools.length} wired tools</span>` : ""}</div>
          ${a.description ? `<div class="insp-role">${esc(a.description)}</div>` : ""}
          ${
            a.tools?.length
              ? `<div class="insp-chips">${a.tools.map((t) => `<code class="insp-toolchip">${esc(t)}</code>`).join("")}</div>`
              : ""
          }
        </div>`
      )
      .join("")}</div>`;
  }

  function warnList(items) {
    return items?.length ? `<ul class="insp-warn">${items.map((w) => `<li>${esc(w)}</li>`).join("")}</ul>` : "";
  }

  function toolRecord(t) {
    const args = Object.entries(t.args || {}).map(([k, v]) => [k, typeof v === "string" ? v : JSON.stringify(v)]);
    return `<details class="insp-tool">
      <summary><code>${esc(t.tool)}</code>${badgeFor(t.status)}<span class="insp-tool-sum">${esc(t.summary || "")}</span>${
        t.elapsed_ms != null ? `<span class="trace-ms">${esc(t.elapsed_ms)} ms</span>` : ""
      }</summary>
      <div class="insp-tool-body">
        ${kvTable([["domain", t.domain], ...args])}
        ${warnList(t.warnings)}
        ${preBlock("data returned (JSON preview)", t.data)}
      </div>
    </details>`;
  }

  function teamBlock(t) {
    const skipped = t.skipped || [];
    return `<details class="insp-team" open>
      <summary><strong>${esc(t.agent)}</strong>${t.domain ? `<span class="badge">${esc(t.domain)}</span>` : ""}${badgeFor(t.status)}
        <span class="insp-count">${t.tools.length} tool${t.tools.length === 1 ? "" : "s"} run${
          skipped.length ? ` · ${skipped.length} not run` : ""
        }</span></summary>
      <div class="insp-team-body">
        ${t.description ? `<div class="insp-role">${esc(t.description)}</div>` : ""}
        <div class="insp-sum">${esc(t.summary || "")}</div>
        <div class="insp-tools">${
          t.tools.map(toolRecord).join("") || '<div class="muted-small">No tool was invoked for this team.</div>'
        }</div>
        ${
          skipped.length
            ? `<div class="code-label">considered but not run</div><ul class="insp-skip">${skipped
                .map((s) => `<li><code>${esc(s.tool)}</code> — ${esc(s.reason || "")}</li>`)
                .join("")}</ul>`
            : ""
        }
        ${preBlock(t.llm_ok ? "LLM synthesis" : "LLM synthesis (unavailable offline)", t.llm_reasoning)}
        ${warnList(t.warnings)}
      </div>
    </details>`;
  }

  function runSection(node, d) {
    if (node === "__start__" || node === "discover") {
      return kvTable([
        ["question", d.question],
        ...Object.entries(d.inputs || {}).map(([k, v]) => [`input · ${k}`, v]),
        ["agents available", d.agents_available],
        ["tools available", d.tools_available],
        ["selected in the workbench", d.selected_agents],
      ]);
    }
    if (node === "router" || node === "after_execute_router") {
      const target = (state.graph?.topology?.nodes || []).find((n) => n.id === d.decision);
      const teams = d.teams || [];
      return (
        kvTable([
          ["decision", `→ ${target?.label || d.decision}`],
          ["reason", d.reason],
          ...(teams.length ? [] : [["selected teams", d.selected_agents]]),
        ]) +
        teamRoster(teams) +
        (d.thought ? `<div class="md-body insp-md">${renderMarkdown(d.thought)}</div>` : "")
      );
    }
    if (node === "supervisor_plan") {
      return (
        `<div class="code-label">teams dispatched · ${(d.teams || []).length}</div>${teamRoster(d.teams || [])}` +
        kvTable([["planner", d.planner]]) +
        `<div class="code-label">routing rationale</div><div class="md-body insp-md">${renderMarkdown(d.thought || "")}</div>`
      );
    }
    if (node === "execute_teams") {
      const gate = d.safety_gate || {};
      return (
        kvTable([
          ["safety gate", gate.status === "blocked" ? `blocked · ${gate.category || ""}` : "passed"],
          ["matched request", gate.matched],
          ["teams", (d.teams || []).length],
          ["tools run", d.tools_run],
          ["evidence chunks", d.evidence_chunks],
        ]) + `<div class="insp-teams">${(d.teams || []).map(teamBlock).join("")}</div>`
      );
    }
    if (node === "supervisor_review") {
      return (
        kvTable([["reviewer", d.reviewer], ["teams reviewed", d.teams_reviewed]]) +
        `<div class="md-body insp-md">${renderMarkdown(d.synthesis || "")}</div>`
      );
    }
    if (node === "discuss") {
      return (
        kvTable([["mode", d.mode], ["reviewers", d.reviewers]]) +
        `<div class="md-body insp-md">${renderMarkdown(d.board_review || "")}</div>`
      );
    }
    if (node === "report") {
      return (
        kvTable([
          ["length", `${d.characters} characters`],
          ["sections", d.sections],
          ["teams", d.teams],
          ["evidence chunks", d.evidence_chunks],
        ]) +
        `<details class="insp-tool"><summary><span class="insp-tool-sum">Report assembled by this node</span></summary><div class="insp-tool-body md-body insp-md">${
          renderMarkdown(d.report || "") || ""
        }</div></details>`
      );
    }
    if (node === "__end__") {
      return kvTable([
        ["status", d.status],
        ["elapsed", `${d.elapsed_ms} ms`],
        ["path", d.visited],
        ["tools used", d.tools_used],
        ...warnRows(d.warnings),
      ]);
    }
    return kvTable(Object.entries(d));
  }

  function warnRows(items) {
    return (items || []).map((w, i) => [`warning ${i + 1}`, w]);
  }

  function renderInspector(id) {
    const box = $("#lg-inspector");
    if (!box) return;
    state.inspectedNode = id;
    const meta = (state.graph?.topology?.nodes || []).find((n) => n.id === id);
    const run = state.lastGraphRun;
    const d = run?.node_details?.[id];
    box.innerHTML = `
      <div class="insp-head">
        <strong>${esc(meta?.label || id)}</strong> <code>${esc(id)}</code>
        ${meta?.kind ? `<span class="badge">${esc(meta.kind)}</span>` : ""}
        ${meta?.phase ? `<span class="badge">${esc(meta.phase)}</span>` : ""}
        ${
          d
            ? `<span class="badge success">ran in the last run${d.duration_ms != null ? ` · ${esc(d.duration_ms)} ms` : ""}</span>`
            : '<span class="badge">did not run in the last run</span>'
        }
        ${
          d && run.timestamp
            ? `<span class="muted-small insp-runref">${esc(run.timestamp.slice(0, 19).replace("T", " "))} UTC · “${esc((run.question || "").slice(0, 90))}”</span>`
            : ""
        }
      </div>
      ${meta ? `<p class="insp-desc">${esc(meta.description)}</p>` : ""}
      ${
        d
          ? `<div class="insp-run">${runSection(id, d)}</div>`
          : '<p class="muted-small insp-idle">Run a question in LangGraph mode to record what this node does.</p>'
      }`;
    $("#lg-graph-wrap")
      ?.querySelectorAll(".lg-node")
      .forEach((n) => n.classList.toggle("active", n.dataset.node === id));
  }

  function markGraphPath(nodes) {
    const wrap = $("#lg-graph-wrap");
    if (!wrap || !nodes?.length) return;
    // the compiled graph enters through __start__ and leaves through __end__
    const has = (id) => wrap.querySelector(`[data-node="${id}"]`);
    const path = [...nodes];
    if (has("__start__") && path[0] !== "__start__") path.unshift("__start__");
    if (has("__end__") && path[path.length - 1] !== "__end__") path.push("__end__");
    // Only edges actually traversed count: consecutive nodes in visit order
    const hops = new Set(path.slice(1).map((n, i) => `${path[i]}>${n}`));
    const seen = new Set(path);
    wrap.querySelectorAll(".lg-node").forEach((n) => n.classList.toggle("visited", seen.has(n.dataset.node)));
    wrap.querySelectorAll(".lg-edge").forEach((e) => {
      const onPath = hops.has(e.dataset.edge);
      e.classList.toggle("active", onPath);
      // markers do not inherit the edge colour: switch to the accent arrowhead on the path
      e.setAttribute("marker-end", `url(#${onPath ? "lg-arrow-active" : "lg-arrow"})`);
    });
  }

  function renderDiagnostics(diag) {
    const grid = $("#diag-grid");
    if (!diag) return;
    const pkgs = diag.packages || {};
    const cards = [
      `<div class="diag-card">
        <div class="diag-top"><strong>Python</strong><span class="badge success">${esc(diag.python)}</span></div>
        <div class="diag-role">Runtime interpreter</div>
      </div>`,
      `<div class="diag-card">
        <div class="diag-top"><strong>LLM Backend</strong><span class="badge ${diag.llm?.configured ? "success" : "warn"}">${diag.llm?.configured ? esc(diag.llm.provider) : "Offline"}</span></div>
        <div class="diag-role">${diag.llm?.configured ? esc(diag.llm.model) : "No API key in .env"}</div>
      </div>`,
      ...Object.entries(pkgs).map(
        ([name, info]) => `
        <div class="diag-card">
          <div class="diag-top">
            <strong>${esc(name)}</strong>
            <span class="badge ${info.available ? "success" : "warn"}">${info.available ? esc(info.version || "OK") : "Optional"}</span>
          </div>
          <div class="diag-role">${esc(info.role)}</div>
        </div>`
      ),
    ];
    grid.innerHTML = cards.join("");
  }

  function renderArchAgentsTable() {
    const tbody = $("#arch-agent-table tbody");
    const q = ($("#arch-agent-filter").value || "").trim().toLowerCase();
    if (!state.agentsData) return;

    const rows = [];
    for (const team of state.agentsData.teams) {
      for (const a of team.agents) {
        const toolsStr = a.tools.join(", ");
        if (
          q &&
          !a.name.toLowerCase().includes(q) &&
          !a.domain.toLowerCase().includes(q) &&
          !toolsStr.toLowerCase().includes(q) &&
          !a.description.toLowerCase().includes(q)
        ) {
          continue;
        }
        const shown = a.tools.slice(0, 6).map((t) => `<code>${esc(t)}</code>`).join(" ");
        const extra = a.tools.length > 6 ? ` <span class="muted-small">+${a.tools.length - 6} more</span>` : "";
        rows.push(`
          <tr>
            <td><strong>${esc(a.name)}</strong>${!a.is_safe_for_auto ? ' <span class="badge danger">Safety-Gated</span>' : ""}</td>
            <td><span class="badge">${esc(team.label)}</span></td>
            <td>${esc(a.description)}</td>
            <td>${shown || '<span class="muted-small">none</span>'}${extra}</td>
          </tr>
        `);
      }
    }
    tbody.innerHTML = rows.join("");
  }

  async function loadRecentRuns() {
    const res = await fetch("/api/runs/recent");
    const data = await res.json();
    const wrap = $("#recent-runs-list");
    const runs = data.runs || [];
    if (!runs.length) {
      wrap.innerHTML =
        '<div class="empty-detail small">No runs recorded in this session yet. Execute a query in Research Studio.</div>';
      return;
    }
    wrap.innerHTML = runs
      .map(
        (r) => {
          const qText = r.question.length > 88 ? r.question.slice(0, 88) + "…" : r.question;
          const toolCount = (r.tools_used || []).length;
          return `
      <div class="run-row">
        <div>
          <div><strong>${esc(qText)}</strong></div>
          <div class="muted-small">${esc(r.mode)} · ${esc(r.model)} · ${toolCount} tool${toolCount === 1 ? "" : "s"} · ${r.elapsed_ms} ms</div>
        </div>
        <span class="badge ${r.status === "blocked" ? "blocked" : "success"}">${esc(r.status)}</span>
      </div>`;
        }
      )
      .join("");
  }

  /* ── Wire Event Listeners ───────────────────────────────────── */
  function bindEvents() {
    $$(".nav-item").forEach((btn) =>
      btn.addEventListener("click", () => switchView(btn.dataset.view))
    );

    $$("#mode-selector .mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.mode = btn.dataset.mode;
        $$("#mode-selector .mode-btn").forEach((b) =>
          b.classList.toggle("active", b === btn)
        );
      });
    });

    $("#btn-clear-agents").addEventListener("click", () => {
      state.selectedAgents.clear();
      state.activePreset = null;
      renderPresets();
      renderAgentSidebar();
    });

    $("#agent-search").addEventListener("input", renderAgentSidebar);

    $$(".starter-card").forEach((card) => {
      card.addEventListener("click", () => {
        const prompt = card.dataset.prompt;
        const mode = card.dataset.mode || state.mode;
        state.mode = mode;
        $$("#mode-selector .mode-btn").forEach((b) =>
          b.classList.toggle("active", b.dataset.mode === mode)
        );
        runStudioQuery(prompt, mode);
      });
    });

    $("#chat-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const input = $("#chat-input");
      const val = input.value;
      // while a run is streaming the query cannot start: keep what the user typed
      if (!val.trim() || state.running) return;
      input.value = "";
      runStudioQuery(val);
    });

    $("#chat-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        $("#chat-form").requestSubmit();
      }
    });

    $("#btn-clear-chat").addEventListener("click", () => {
      $$("#chat-stream .msg-card").forEach((el) => el.remove());
      $("#studio-welcome")?.classList.remove("hidden");
    });

    // Tool Lab events
    $("#tool-search").addEventListener("input", (e) => {
      state.toolSearch = e.target.value;
      renderToolList();
    });

    $$("#tool-kind-filters .pill-filter").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.toolFilterKind = btn.dataset.kind;
        $$("#tool-kind-filters .pill-filter").forEach((b) =>
          b.classList.toggle("active", b === btn)
        );
        renderToolList();
      });
    });

    $("#btn-tool-example").addEventListener("click", () => {
      if (state.activeTool?.example) {
        renderToolForm(state.activeTool, state.activeTool.example);
      }
    });

    $("#btn-tool-reset").addEventListener("click", () => {
      if (state.activeTool) {
        renderToolForm(state.activeTool, null);
        $("#tool-output-wrap").classList.add("hidden");
      }
    });

    $("#tool-form").addEventListener("submit", executeSelectedTool);

    $("#btn-to-copy-json").addEventListener("click", (e) => {
      if (!state.lastToolResult) return;
      navigator.clipboard?.writeText(
        JSON.stringify(state.lastToolResult.response.result, null, 2)
      );
      e.target.textContent = "Copied!";
      setTimeout(() => (e.target.textContent = "Copy JSON"), 1400);
    });

    $("#btn-to-studio").addEventListener("click", () => {
      if (!state.lastToolResult) return;
      const { tool, response } = state.lastToolResult;
      const summary = response?.result?.summary || "";
      switchView("studio");
      $("#chat-input").value = `Interpret and contextualize the output of \`${tool}\`: ${summary}`;
      $("#chat-input").focus();
    });

    // Corpus events
    $("#btn-corpus-refresh").addEventListener("click", loadCorpus);

    $("#corpus-ingest-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const filename = $("#corpus-filename").value.trim();
      const text = $("#corpus-text").value.trim();
      if (!filename || !text) return;
      const res = await fetch("/api/corpus/ingest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ filename, text }),
      });
      const data = await res.json();
      $("#corpus-ingest-msg").textContent = res.ok
        ? `Ingested '${data.stored_as}' (${data.kind}, sha256: ${String(data.sha256 || "").slice(0, 12)})`
        : `Error: ${data.detail}`;
      if (res.ok) {
        $("#corpus-filename").value = "";
        $("#corpus-text").value = "";
        loadCorpus();
      }
    });

    $("#corpus-search-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const query = $("#corpus-query").value.trim();
      if (!query) return;
      const res = await fetch("/api/corpus/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, k: 8 }),
      });
      const data = await res.json();
      const box = $("#corpus-results");
      if (!data.chunks?.length) {
        box.innerHTML =
          '<div class="empty-detail small">No matching chunks found in local corpus.</div>';
        return;
      }
      const maxScore = Math.max(...data.chunks.map((c) => c.score || 0.01), 0.01);
      // query terms inside the chunk text (terms are word tokens, so the markup stays safe)
      const highlight = (text, terms) => {
        let html = esc(text);
        (terms || []).forEach((t) => {
          if (t.length < 3) return;
          const needle = t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
          html = html.replace(new RegExp(`\\b(${needle}s?)\\b`, "gi"), "<mark>$1</mark>");
        });
        return html;
      };
      box.innerHTML = data.chunks
        .map((c) => {
          const pct = Math.min(100, Math.round(((c.score || 0) / maxScore) * 100));
          return `
            <div class="chunk-card">
              <div class="chunk-head">
                <strong><code>${esc(c.citation)}</code></strong>
                <span class="badge" title="Hybrid TF-IDF + character trigram similarity">score ${Number(c.score || 0).toFixed(3)}</span>
              </div>
              <div class="chunk-score-bar"><div class="chunk-score-fill" style="width:${pct}%"></div></div>
              ${c.passage ? `<div class="chunk-passage">${esc(c.passage)}</div>` : ""}
              <div>${highlight(c.excerpt, c.matched_terms).replace(/^#+\s*/gm, "")}</div>
            </div>`;
        })
        .join("");
    });

    // Architecture events
    $$("#arch-svg .arch-node").forEach((node) => {
      const show = () => {
        const key = node.dataset.node;
        $("#arch-inspector").innerHTML = `<strong>${esc(key.toUpperCase())}:</strong> ${esc(ARCH_NODE_INFO[key] || "")}`;
      };
      node.addEventListener("click", show);
      node.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          show();
        }
      });
    });

    $("#arch-agent-filter").addEventListener("input", renderArchAgentsTable);
    $("#btn-runs-refresh").addEventListener("click", loadRecentRuns);
  }

  /* ── Boot ───────────────────────────────────────────────────── */
  async function boot() {
    initTheme();
    initAttachments();
    bindEvents();
    // one failing boot request must not leave the other panes unloaded
    await Promise.all([loadHealth, loadAgents, loadTools, loadCorpus, loadGraph].map((fn) =>
      Promise.resolve()
        .then(fn)
        .catch((err) => console.error(`${fn.name} failed:`, err))
    ));
  }

  boot().catch((err) => console.error("Workbench boot failed:", err));
})();
