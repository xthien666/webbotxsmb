import React, { Suspense, lazy, useEffect, useState } from "react";
import { apiGet, apiPost, sha256HexBrowser } from "./api";
import { AgentChatPanel } from "./components/AgentChatPanel";
import { AuditTab } from "./components/AuditTab";
import { BotDetailModal } from "./components/BotDetailModal";
import { ResultsTab } from "./components/ResultsTab";
import { BotGroupFilter, ChatItem, ComparePreset, TabId, TargetKind } from "./types";

const LeaderboardTab = lazy(() => import("./components/LeaderboardTab"));
const RuleLabTab = lazy(() => import("./components/RuleLabTab"));

export default function App() {
  const [tab, setTab] = useState<TabId>("results");
  const [health, setHealth] = useState<any>(null);

  // Results board state
  const [recentDates, setRecentDates] = useState<any[]>([]);
  const [selectedDate, setSelectedDate] = useState<string>("");
  const [drawResult, setDrawResult] = useState<any>(null);

  // Arena Today, Predicted Boards & Leaderboard state
  const [todayData, setTodayData] = useState<any>(null);
  const [todayTarget, setTodayTarget] = useState<TargetKind>("lo2_nhay");
  const [predBoards, setPredBoards] = useState<any>(null);
  const [selectedPredBotId, setSelectedPredBotId] = useState<string>("consensus_top_ai");
  const [predViewMode, setPredViewMode] = useState<"single" | "compare">("single");
  const [comparePreset, setComparePreset] = useState<ComparePreset>("top4");
  const [botGroupFilter, setBotGroupFilter] = useState<BotGroupFilter>("all");

  const [lbTarget, setLbTarget] = useState<TargetKind>("lo2_nhay");
  const [leaderboard, setLeaderboard] = useState<any>(null);
  const [equityData, setEquityData] = useState<any>(null);
  const [commentary, setCommentary] = useState<any>(null);

  // Bot Detail Modal state
  const [botDetail, setBotDetail] = useState<any>(null);
  const [botDetailOpen, setBotDetailOpen] = useState(false);
  const [botDetailLoading, setBotDetailLoading] = useState(false);

  // Custom event form
  const [evTitle, setEvTitle] = useState("");
  const [evDetail, setEvDetail] = useState("");
  const [evBusy, setEvBusy] = useState(false);

  // Rule Lab state
  const [labFields, setLabFields] = useState<any[]>([]);
  const [nlText, setNlText] = useState("chọn các số gan trên 10 ngày và đuôi chẵn");
  const [ruleSpec, setRuleSpec] = useState<any>({
    name: "Lô gan >= 10 ngày, đuôi chẵn",
    target: "lo2_nhay",
    payout_table: "arena",
    conditions: [
      { field: "gap_loto", op: "gte", value: 10 },
      { field: "is_even", op: "eq", value: 1 },
    ],
    sort_by: "gap_loto",
    sort_desc: true,
    max_picks_per_day: 5,
    start_year: 2017,
    end_year: 2026,
  });
  const [btResult, setBtResult] = useState<any>(null);
  const [btBusy, setBtBusy] = useState(false);

  // Commit-Reveal, Zero-Touch Pipeline & Cages state
  const [commitList, setCommitList] = useState<any[]>([]);
  const [verifyMsg, setVerifyMsg] = useState<Record<string, string>>({});
  const [cageMonitor, setCageMonitor] = useState<any>(null);
  const [pipelineStatus, setPipelineStatus] = useState<any>(null);
  const [pipeBusy, setPipeBusy] = useState(false);

  // Agent Chatbot state
  const [chatInput, setChatInput] = useState("");
  const [chatBusy, setChatBusy] = useState(false);
  const [messages, setMessages] = useState<ChatItem[]>([
    {
      role: "bot",
      text: "Chào bạn! Hãy nhập số bạn đang xem (ví dụ: `27, 68` hoặc `05`), bấm thẳng vào bất kỳ số nào trên bảng, hoặc yêu cầu `backtest` / giải thích chỉ số Trọng tài v3.",
      model: "system",
    },
  ]);

  async function loadCore() {
    const [h, rd, res, td, pb, lb, eq, cm, flds, clist, cg, ps] = await Promise.all([
      apiGet<any>("/api/v1/health"),
      apiGet<any>("/api/v1/results/recent-dates?limit=45"),
      apiGet<any>("/api/v1/results/latest"),
      apiGet<any>("/api/v1/arena/today"),
      apiGet<any>("/api/v1/arena/predicted-boards"),
      apiGet<any>("/api/v1/arena/leaderboard?target=lo2_nhay"),
      apiGet<any>("/api/v1/arena/equity-curve?days=365&target=lo2_nhay"),
      apiGet<any>("/api/v1/arena/commentary/latest"),
      apiGet<any>("/api/v1/lab/fields"),
      apiGet<any>("/api/v1/arena/commitments?limit=15"),
      apiGet<any>("/api/v1/monitor/cages"),
      apiGet<any>("/api/v1/arena/pipeline-status?limit=10"),
    ]);
    setHealth(h);
    setRecentDates(rd.dates || []);
    setDrawResult(res);
    setSelectedDate(res.draw_date);
    setTodayData(td);
    setPredBoards(pb);
    setLeaderboard(lb);
    setEquityData(eq);
    setCommentary(cm);
    setLabFields(flds.fields || []);
    setCommitList(clist.commitments || []);
    setCageMonitor(cg);
    setPipelineStatus(ps);
  }

  useEffect(() => {
    loadCore().catch((e) => console.error(e));
  }, []);

  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      if (e.key === "Escape") setBotDetailOpen(false);
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  async function openBotDetail(agentId: string, target: TargetKind = "lo2_nhay") {
    setBotDetailOpen(true);
    setBotDetailLoading(true);
    try {
      const detail = await apiGet<any>(`/api/v1/arena/bot/${agentId}?target=${target}&history_days=15`);
      setBotDetail(detail);
    } catch (err) {
      console.error(err);
    } finally {
      setBotDetailLoading(false);
    }
  }

  async function handleTodayTargetChange(t: TargetKind) {
    setTodayTarget(t);
    const td = await apiGet<any>(`/api/v1/arena/today?target=${t}`);
    setTodayData(td);
  }

  async function handleDateChange(d: string) {
    setSelectedDate(d);
    const res = await apiGet<any>(`/api/v1/results/${d}`);
    setDrawResult(res);
  }

  async function handleTargetChange(t: TargetKind) {
    setLbTarget(t);
    const [lb, eq] = await Promise.all([
      apiGet<any>(`/api/v1/arena/leaderboard?target=${t}`),
      apiGet<any>(`/api/v1/arena/equity-curve?days=365&target=${t}`),
    ]);
    setLeaderboard(lb);
    setEquityData(eq);
  }

  async function sendChat(textToSend?: string) {
    const q = (textToSend ?? chatInput).trim();
    if (!q || chatBusy) return;
    setChatInput("");
    setMessages((prev) => [...prev, { role: "user", text: q }]);
    setChatBusy(true);
    try {
      const resp = await apiPost<any>("/api/v1/chat/ask", { message: q });
      setMessages((prev) => [
        ...prev,
        { role: "bot", text: resp.reply_md, model: resp.model_used, cards: resp.cards || [] },
      ]);
    } catch (err: any) {
      setMessages((prev) => [...prev, { role: "bot", text: `Lỗi kết nối: ${err.message}` }]);
    } finally {
      setChatBusy(false);
    }
  }

  async function handleAddCustomEvent(e: React.FormEvent) {
    e.preventDefault();
    if (!evTitle.trim() || !evDetail.trim()) return;
    setEvBusy(true);
    try {
      await apiPost("/api/v1/arena/custom-event", { title: evTitle, detail: evDetail });
      setEvTitle("");
      setEvDetail("");
      const [td, pb] = await Promise.all([
        apiGet<any>(`/api/v1/arena/today?target=${todayTarget}`),
        apiGet<any>("/api/v1/arena/predicted-boards"),
      ]);
      setTodayData(td);
      setPredBoards(pb);
    } finally {
      setEvBusy(false);
    }
  }

  async function handleTranslateRule() {
    setBtBusy(true);
    try {
      const r = await apiPost<any>("/api/v1/lab/text-to-rule", { text: nlText });
      setRuleSpec(r.rule);
    } finally {
      setBtBusy(false);
    }
  }

  async function handleRunBacktest() {
    setBtBusy(true);
    try {
      const r = await apiPost<any>("/api/v1/lab/backtest", ruleSpec);
      setBtResult(r);
    } finally {
      setBtBusy(false);
    }
  }

  async function handleVerifySha(drawDate: string) {
    try {
      const detail = await apiGet<any>(`/api/v1/arena/commitments/${drawDate}`);
      if (!detail.canonical_json) {
        setVerifyMsg((prev) => ({ ...prev, [drawDate]: "Kỳ đang LOCKED — chỉ kiểm chứng sau 18:35." }));
        return;
      }
      const computed = await sha256HexBrowser(detail.canonical_json);
      const ok = computed === detail.sha256_hash;
      setVerifyMsg((prev) => ({
        ...prev,
        [drawDate]: ok ? `KHỚP 100% SHA-256 (${computed.slice(0, 14)}...)` : "KHÔNG KHỚP HASH!",
      }));
    } catch (e: any) {
      setVerifyMsg((prev) => ({ ...prev, [drawDate]: `Lỗi: ${e.message}` }));
    }
  }

  async function handlePipelineAction(kind: "commit" | "settle") {
    setPipeBusy(true);
    try {
      const url = kind === "commit" ? "/api/v1/arena/pipeline/run-commit?force=true" : "/api/v1/arena/pipeline/run-settle";
      await apiPost<any>(url, {});
      await loadCore();
    } finally {
      setPipeBusy(false);
    }
  }

  const totalBotsCount = leaderboard?.agents?.length || health?.total_bots || 20;

  return (
    <div>
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <h1>XSMB KẾT QUẢ &amp; ĐẤU TRƯỜNG AI</h1>
            <span>
              Dữ liệu sạch 2005–2026 ({health?.total_draws_21y?.toLocaleString("vi-VN") || "7.910"} kỳ) · 5 Ví độc lập · Đơn vị ảo{" "}
              <b>cb</b>
            </span>
          </div>
          <nav className="nav-tabs">
            <button className={`nav-btn ${tab === "results" ? "active" : ""}`} onClick={() => setTab("results")}>
              1. Kết Quả &amp; Bảng Dự Đoán
            </button>
            <button className={`nav-btn ${tab === "leaderboard" ? "active" : ""}`} onClick={() => setTab("leaderboard")}>
              2. Xếp Hạng {totalBotsCount} AI &amp; Biểu Đồ
            </button>
            <button className={`nav-btn ${tab === "lab" ? "active" : ""}`} onClick={() => setTab("lab")}>
              3. Backtest 21 Năm
            </button>
            <button className={`nav-btn ${tab === "audit" ? "active" : ""}`} onClick={() => setTab("audit")}>
              4. SHA-256 &amp; Tự Động Hóa
            </button>
          </nav>
        </div>
      </header>

      <div className="disclaimer-bar">
        <div className="disclaimer-inner">
          <span>
            <b>Lưu ý khoa học:</b> Mô phỏng nghiên cứu thống kê bằng đơn vị ảo <b>cb</b> (không dùng VND, không khuyến khích đánh bạc). Trọng tài v3 kiểm định tính ngẫu nhiên theo cơ học Tier-WOR.
          </span>
          <span className="num">
            Chế độ: <b>{health?.visibility_mode || "LIVE_PREVIEW"}</b> · LLM:{" "}
            <b>{health?.llm_configured ? `${health.llm_primary_model} / ${health.llm_lite_model}` : "Local Fallback"}</b>
            {health?.youtube_corpus_records ? (
              <>
                {" "}· Kho YouTube RAG: <b>{health.youtube_corpus_records} mẫu thật</b>
              </>
            ) : null}
          </span>
        </div>
      </div>

      <main className="page-wrap">
        <div>
          {tab === "results" && (
            <ResultsTab
              recentDates={recentDates}
              selectedDate={selectedDate}
              onDateChange={handleDateChange}
              drawResult={drawResult}
              predBoards={predBoards}
              selectedPredBotId={selectedPredBotId}
              setSelectedPredBotId={setSelectedPredBotId}
              predViewMode={predViewMode}
              setPredViewMode={setPredViewMode}
              comparePreset={comparePreset}
              setComparePreset={setComparePreset}
              todayData={todayData}
              todayTarget={todayTarget}
              onTodayTargetChange={handleTodayTargetChange}
              botGroupFilter={botGroupFilter}
              setBotGroupFilter={setBotGroupFilter}
              totalBotsCount={totalBotsCount}
              evTitle={evTitle}
              setEvTitle={setEvTitle}
              evDetail={evDetail}
              setEvDetail={setEvDetail}
              evBusy={evBusy}
              onAddCustomEvent={handleAddCustomEvent}
              openBotDetail={openBotDetail}
              sendChat={sendChat}
            />
          )}

          {tab === "leaderboard" && (
            <Suspense fallback={<div className="card"><div className="card-body">Đang tải biểu đồ &amp; bảng xếp hạng...</div></div>}>
              <LeaderboardTab
                commentary={commentary}
                leaderboard={leaderboard}
                equityData={equityData}
                lbTarget={lbTarget}
                onTargetChange={handleTargetChange}
                botGroupFilter={botGroupFilter}
                setBotGroupFilter={setBotGroupFilter}
                totalBotsCount={totalBotsCount}
                openBotDetail={openBotDetail}
              />
            </Suspense>
          )}

          {tab === "lab" && (
            <Suspense fallback={<div className="card"><div className="card-body">Đang tải phòng Backtest 21 năm...</div></div>}>
              <RuleLabTab
                labFields={labFields}
                nlText={nlText}
                setNlText={setNlText}
                ruleSpec={ruleSpec}
                setRuleSpec={setRuleSpec}
                btResult={btResult}
                btBusy={btBusy}
                onTranslateRule={handleTranslateRule}
                onRunBacktest={handleRunBacktest}
              />
            </Suspense>
          )}

          {tab === "audit" && (
            <AuditTab
              commitList={commitList}
              verifyMsg={verifyMsg}
              onVerifySha={handleVerifySha}
              cageMonitor={cageMonitor}
              pipelineStatus={pipelineStatus}
              pipeBusy={pipeBusy}
              onRunAutoCommit={() => handlePipelineAction("commit")}
              onRunAutoSettle={() => handlePipelineAction("settle")}
            />
          )}
        </div>

        <AgentChatPanel
          messages={messages}
          chatBusy={chatBusy}
          chatInput={chatInput}
          setChatInput={setChatInput}
          totalBotsCount={totalBotsCount}
          sendChat={sendChat}
        />
      </main>

      <BotDetailModal
        open={botDetailOpen}
        loading={botDetailLoading}
        botDetail={botDetail}
        onClose={() => setBotDetailOpen(false)}
        onSwitchTarget={openBotDetail}
        sendChat={sendChat}
      />
    </div>
  );
}
