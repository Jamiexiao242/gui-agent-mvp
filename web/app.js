const { useEffect, useMemo, useRef, useState } = React;

const EMPTY_STATE = {
  running: false,
  prompt: "",
  phase: "idle",
  status_text: "Idle",
  step: 0,
  latest_thought: null,
  planner_trace: [],
  last_snapshot_url: null,
  result: null,
  error: "",
  final_response: null,
};

function prettyPhase(phase) {
  switch (phase) {
    case "starting":
      return "Starting";
    case "seeing":
      return "Seeing";
    case "thinking":
      return "Thinking";
    case "acting":
      return "Acting";
    case "verifying":
      return "Checking";
    case "completed":
      return "Completed";
    case "failed":
      return "Failed";
    default:
      return "Idle";
  }
}

function traceTitle(item) {
  if (!item) return "";
  if (item.kind === "assistant") {
    return "Assistant";
  }
  if (item.kind === "action_model_check") {
    return `Action Model Check: ${item.verdict || "uncertain"}`;
  }
  return item.action_type || "planner";
}

function traceBody(item) {
  if (!item) return "";
  if (item.kind === "assistant") {
    return item.response || "I completed the task.";
  }
  if (item.kind === "action_model_check") {
    return item.reason || "Action model check finished.";
  }
  return item.rationale || item.reason || "Planner produced an action.";
}

function traceSubtext(item) {
  if (!item || item.kind === "action_model_check") return "";
  const parts = [];
  if (item.text) parts.push(`text=${item.text}`);
  if (item.target_ref) parts.push(`target=${item.target_ref}`);
  if (item.hotkey?.length) parts.push(`hotkey=${item.hotkey.join("+")}`);
  return parts.join(" ");
}

function App() {
  const [prompt, setPrompt] = useState("");
  const [state, setState] = useState(EMPTY_STATE);
  const [requestError, setRequestError] = useState("");
  const pollTimerRef = useRef(null);
  const eventSourceRef = useRef(null);
  const lastPresentAtRef = useRef(0);

  const canRun = prompt.trim().length > 0 && !state.running;
  const latestThought = state.latest_thought;
  const recentTrace = useMemo(() => (state.planner_trace || []).slice(-4).reverse(), [state.planner_trace]);

  useEffect(() => {
    refreshState();
    connectEvents();
    return () => {
      if (pollTimerRef.current) {
        clearTimeout(pollTimerRef.current);
      }
      if (eventSourceRef.current) {
        eventSourceRef.current.close();
      }
    };
  }, []);

  useEffect(() => {
    const api = window.guiAgentDesktop;
    if (!api || typeof api.setRunning !== "function") {
      return;
    }
    api.setRunning(Boolean(state.running));
  }, [state.running]);

  useEffect(() => {
    if (pollTimerRef.current) {
      clearTimeout(pollTimerRef.current);
    }
    const delay = state.running ? 650 : 2400;
    pollTimerRef.current = setTimeout(() => {
      refreshState();
    }, delay);
    return () => {
      if (pollTimerRef.current) {
        clearTimeout(pollTimerRef.current);
      }
    };
  }, [state.running, state.phase, state.status_text]);

  async function refreshState() {
    try {
      const response = await fetch("/api/state", { cache: "no-store" });
      const payload = await response.json();
      if (response.ok && payload.ok && payload.state) {
        setState(payload.state);
      }
    } catch {
      // Keep the last known state; next poll can recover.
    }
  }

  function connectEvents() {
    if (eventSourceRef.current) {
      eventSourceRef.current.close();
    }
    const source = new EventSource("/api/events");
    source.onmessage = (event) => {
      try {
        const payload = JSON.parse(event.data);
        if (payload.ok && payload.state) {
          setState(payload.state);
        }
      } catch {
        // Ignore malformed event payloads.
      }
    };
    source.onerror = () => {
      source.close();
      eventSourceRef.current = null;
      refreshState();
      window.setTimeout(connectEvents, 1500);
    };
    eventSourceRef.current = source;
  }

  function presentOverlay() {
    const api = window.guiAgentDesktop;
    if (!api || typeof api.presentOverlay !== "function") {
      return;
    }
    const now = Date.now();
    if (now - lastPresentAtRef.current < 700) {
      return;
    }
    lastPresentAtRef.current = now;
    api.presentOverlay();
  }

  async function onSubmit(event) {
    event.preventDefault();
    if (!canRun) return;
    setRequestError("");
    try {
      const response = await fetch("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt }),
      });
      const payload = await response.json();
      if (!response.ok || !payload.ok) {
        throw new Error(payload.error || "The agent request failed.");
      }
      if (payload.state) {
        setState(payload.state);
      }
    } catch (err) {
      setRequestError(err.message || String(err));
    }
  }

  return (
    <main className="shell">
      <section className="floatWindow">
        <header className="topbar compactTopbar">
          <div className="brand">
            <p className="eyebrow">GUI Agent</p>
            <h1 className="title compactTitle">Live Run</h1>
          </div>
          <div className={`statusPill ${state.running ? "statusPill-live" : ""}`}>
            {prettyPhase(state.phase)}
          </div>
        </header>

        <section className="composer compactComposer">
          <form className="promptForm" onSubmit={onSubmit}>
            <textarea
              className="promptInput compactInput"
              value={prompt}
              onChange={(event) => setPrompt(event.target.value)}
              placeholder="open Spotify and search illit's song"
              rows={3}
            />
            <div className="composerActions">
              <span className="composerHint">
                {state.running ? "Agent is running" : "Ready"}
              </span>
              <button className="runButton" type="submit" disabled={!canRun}>
                {state.running ? "Running" : "Run"}
              </button>
            </div>
          </form>
        </section>

        <section className="results compactResults">
          <div className="summaryList compactSummary">
            <div className="summaryItem currentStatusCard">
              <span className="summaryLabel">Current Status</span>
              <span className="summaryValue">{state.status_text || "Idle"}</span>
              <span className="statusMeta">Step {state.step || 0}</span>
            </div>

            {latestThought ? (
              <div className="summaryItem liveThoughtCard">
                <span className="summaryLabel">Main AI</span>
                <strong className="liveThoughtTitle">{traceTitle(latestThought)}</strong>
                <p className="liveThoughtBody">{traceBody(latestThought)}</p>
                {traceSubtext(latestThought) ? (
                  <p className="liveThoughtMeta">{traceSubtext(latestThought)}</p>
                ) : null}
              </div>
            ) : (
              <div className="summaryItem mutedCard">
                <span className="summaryLabel">Main AI</span>
                <span className="summaryValue">Waiting for the next planner step.</span>
              </div>
            )}

            {state.result ? (
              <div className="summaryItem resultCard">
                <span className="summaryLabel">Result</span>
                <span className="summaryValue">{state.result.summary}</span>
                <span className="statusMeta">
                  {state.result.status} · {state.result.steps_run} steps
                </span>
              </div>
            ) : null}

            {state.result?.final_response || state.final_response ? (
              <div className="summaryItem resultCard">
                <span className="summaryLabel">Assistant</span>
                <span className="summaryValue">{state.result?.final_response || state.final_response}</span>
              </div>
            ) : null}

            {requestError || state.error ? (
              <pre className="error">{requestError || state.error}</pre>
            ) : null}
          </div>

          <div className="trace compactTrace">
            <div className="sectionHeader compactHeader">
              <h2>Recent Trace</h2>
              {state.result?.log_url ? (
                <a href={state.result.log_url} target="_blank" rel="noreferrer">
                  Log
                </a>
              ) : null}
            </div>
            {recentTrace.length ? (
              <div className="traceList compactTraceList">
                {recentTrace.map((item, index) => (
                  <article className={`traceCard traceCard-${item.kind}`} key={`${item.kind}-${item.step}-${index}`}>
                    <div className="traceMeta">
                      <span>Step {item.step}</span>
                      <span>{traceTitle(item)}</span>
                    </div>
                    <strong className="traceHeadline">{traceBody(item)}</strong>
                    {traceSubtext(item) ? <p className="traceSubtext">{traceSubtext(item)}</p> : null}
                  </article>
                ))}
              </div>
            ) : (
              <p className="placeholder compactPlaceholder">No planner steps yet.</p>
            )}
          </div>
        </section>
      </section>
    </main>
  );
}

ReactDOM.createRoot(document.getElementById("root")).render(<App />);
