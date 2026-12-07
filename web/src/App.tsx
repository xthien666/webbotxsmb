import React, { useEffect, useState } from "react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { apiGet, apiPost, fmtCb, fmtPct, fmtShortCb, sha256HexBrowser } from "./api";

type TabId = "results" | "leaderboard" | "lab" | "audit";

interface ChatItem {
  role: "user" | "bot";
  text: string;
  model?: string;
  cards?: any[];
}

const LINE_COLORS = [
  "#c81e1e",
  "#1d4ed8",
  "#15803d",
  "#b45309",
  "#6d28d9",
  "#0f766e",
  "#475569",
];

const STATION_LABELS: Record<string, string> = {
  ha_noi: "Hà Nội",
  quang_ninh: "Quảng Ninh",
  bac_ninh: "Bắc Ninh",
  hai_phong: "Hải Phòng",
  nam_dinh: "Nam Định",
  thai_binh: "Thái Bình",
};

function renderInlineMd(line: string): React.ReactNode[] {
  const parts = line.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return parts.map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return <strong key={i}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return (
        <code
          key={i}
          style={{
            background: "#f1f5f9",
            padding: "0 4px",
            borderRadius: 3,
            fontSize: "0.92em",
            fontFamily: "ui-monospace, Consolas, monospace",
          }}
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    return <React.Fragment key={i}>{part}</React.Fragment>;
  });
}

function SimpleMarkdown({ text }: { text: string }) {
  const lines = String(text || "").split("\n");
  return (
    <div style={{ fontSize: 13, lineHeight: 1.5 }}>
      {lines.map((raw, idx) => {
        const line = raw.trimEnd();
        if (!line.trim()) return <div key={idx} style={{ height: 5 }} />;
        if (line.startsWith("### ")) {
          return (
            <div key={idx} style={{ fontWeight: 700, marginTop: 6, marginBottom: 2, color: "#111827" }}>
              {renderInlineMd(line.slice(4))}
            </div>
          );
        }
        if (line.startsWith("## ")) {
          return (
            <div key={idx} style={{ fontWeight: 800, marginTop: 6, marginBottom: 2, color: "#111827" }}>
              {renderInlineMd(line.slice(3))}
            </div>
          );
        }
        const bulletMatch = line.match(/^\s*[-*]\s+(.*)$/);
        if (bulletMatch) {
          return (
            <div key={idx} style={{ paddingLeft: 12, textIndent: -9, marginBottom: 2 }}>
              • {renderInlineMd(bulletMatch[1])}
            </div>
          );
        }
        return (
          <div key={idx} style={{ marginBottom: 2 }}>
            {renderInlineMd(line)}
          </div>
        );
      })}
    </div>
  );
}

type TargetKind = "lo2_nhay" | "de2" | "de3";

const TARGET_TABS: ReadonlyArray<[TargetKind, string]> = [
  ["lo2_nhay", "Lô 2 số (00–99 · 27k ăn 99k)"],
  ["de2", "Đề 2 số (00–99 · 1k ăn 95k)"],
  ["de3", "3 càng Đề (000–999 · 1k ăn 900k)"],
];

interface XsmbBoardProps {
  prizes: Record<string, string[]>;
  headsTable?: Record<string, string[]>;
  highlightNumbers?: string[];
  highlightMode?: "lo2" | "de2_gdb" | "de3_gdb";
  compact?: boolean;
  showHeads?: boolean;
  onNumberClick?: (num: string) => void;
}

function XsmbBoardTable({
  prizes,
  headsTable,
  highlightNumbers = [],
  highlightMode = "lo2",
  compact = false,
  showHeads = true,
  onNumberClick,
}: XsmbBoardProps) {
  const hlSet = new Set(highlightNumbers);

  const renderPrizeVal = (val: string, idx: number, isGdb = false) => {
    const tail2 = String(val).slice(-2).padStart(2, "0");
    const tail3 = String(val).slice(-3).padStart(3, "0");
    const isHl =
      highlightMode === "lo2"
        ? hlSet.has(tail2)
        : isGdb && (highlightMode === "de2_gdb" || highlightMode === "de3_gdb");
    const clickVal = isGdb && highlightMode === "de3_gdb" ? tail3 : tail2;
    const tipText =
      highlightMode === "de2_gdb" && isGdb
        ? `Số Đề 2 số (2 số cuối G.ĐB: ${tail2}) — bấm để tra cứu Chatbot`
        : highlightMode === "de3_gdb" && isGdb
        ? `Số 3 càng Đề (3 số cuối G.ĐB: ${tail3}) — bấm để tra cứu Chatbot`
        : isHl
        ? `Số Lô 2 số Bot chọn đánh (${tail2}) — bấm để tra cứu Chatbot`
        : `Bấm để tra cứu số ${tail2}`;

    if (!onNumberClick && !isHl) {
      return <span key={idx}>{val}</span>;
    }

    let content: React.ReactNode = val;
    if (isGdb && highlightMode === "de2_gdb" && val.length >= 2) {
      content = (
        <>
          <span style={{ opacity: 0.55 }}>{val.slice(0, -2)}</span>
          <span style={{ textDecoration: "underline", fontWeight: 900 }}>{val.slice(-2)}</span>
        </>
      );
    } else if (isGdb && highlightMode === "de3_gdb" && val.length >= 3) {
      content = (
        <>
          <span style={{ opacity: 0.55 }}>{val.slice(0, -3)}</span>
          <span style={{ textDecoration: "underline", fontWeight: 900 }}>{val.slice(-3)}</span>
        </>
      );
    }

    return (
      <button
        key={idx}
        type="button"
        className={`prize-btn ${isHl ? "prize-hl" : ""}`}
        title={tipText}
        onClick={(e) => {
          e.stopPropagation();
          onNumberClick?.(clickVal);
        }}
      >
        {content}
      </button>
    );
  };

  const tableEl = (
    <table className={`xsmb-table ${compact ? "compact" : ""}`}>
      <tbody>
        <tr>
          <td className="tier-label">ĐB</td>
          <td className="prize-gdb">{renderPrizeVal(prizes.gdb[0], 0, true)}</td>
        </tr>
        <tr>
          <td className="tier-label">G.1</td>
          <td className="prize-g1">{renderPrizeVal(prizes.g1[0], 0)}</td>
        </tr>
        <tr>
          <td className="tier-label">G.2</td>
          <td>
            <div className="prize-row-grid cols-2 prize-std">
              {prizes.g2.map((v: string, i: number) => renderPrizeVal(v, i))}
            </div>
          </td>
        </tr>
        <tr>
          <td className="tier-label">G.3</td>
          <td>
            <div className="prize-row-grid cols-3 prize-std">
              {prizes.g3.map((v: string, i: number) => renderPrizeVal(v, i))}
            </div>
          </td>
        </tr>
        <tr>
          <td className="tier-label">G.4</td>
          <td>
            <div className="prize-row-grid cols-4 prize-std">
              {prizes.g4.map((v: string, i: number) => renderPrizeVal(v, i))}
            </div>
          </td>
        </tr>
        <tr>
          <td className="tier-label">G.5</td>
          <td>
            <div className="prize-row-grid cols-3 prize-std">
              {prizes.g5.map((v: string, i: number) => renderPrizeVal(v, i))}
            </div>
          </td>
        </tr>
        <tr>
          <td className="tier-label">G.6</td>
          <td>
            <div className="prize-row-grid cols-3 prize-std">
              {prizes.g6.map((v: string, i: number) => renderPrizeVal(v, i))}
            </div>
          </td>
        </tr>
        <tr>
          <td className="tier-label">G.7</td>
          <td>
            <div className="prize-row-grid cols-4 prize-g7">
              {prizes.g7.map((v: string, i: number) => renderPrizeVal(v, i))}
            </div>
          </td>
        </tr>
      </tbody>
    </table>
  );

  if (!showHeads || !headsTable) {
    return tableEl;
  }

  return (
    <div className="xsmb-grid-wrap">
      {tableEl}
      <table className="heads-table">
        <thead>
          <tr>
            <th>Đầu</th>
            <th>Đuôi Lô (27 giải)</th>
          </tr>
        </thead>
        <tbody>
          {Object.keys(headsTable).map((h) => {
            const list: string[] = headsTable[h];
            return (
              <tr key={h}>
                <td className="head-col">{h}</td>
                <td className={list.length === 0 ? "mute" : ""}>
                  {list.length === 0 ? "câm" : list.join(", ")}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export default function App() {
  const [tab, setTab] = useState<TabId>("results");
  const [health, setHealth] = useState<any>(null);

  // Results board state
  const [recentDates, setRecentDates] = useState<any[]>([]);
  const [selectedDate, setSelectedDate] = useState<string>("");
  const [drawResult, setDrawResult] = useState<any>(null);

  // Arena Today, Predicted 27-Prize Boards & Leaderboard state
  const [todayData, setTodayData] = useState<any>(null);
  const [todayTarget, setTodayTarget] = useState<TargetKind>("lo2_nhay");
  const [predBoards, setPredBoards] = useState<any>(null);
  const [selectedPredBotId, setSelectedPredBotId] = useState<string>("consensus_top_ai");
  const [predViewMode, setPredViewMode] = useState<"single" | "compare">("single");
  const [comparePreset, setComparePreset] = useState<"top4" | "yt7" | "top6" | "all">("top4");
  const [botGroupFilter, setBotGroupFilter] = useState<"all" | "youtube" | "core">("all");

  const [lbTarget, setLbTarget] = useState<TargetKind>("lo2_nhay");
  const [leaderboard, setLeaderboard] = useState<any>(null);
  const [equityData, setEquityData] = useState<any>(null);
  const [commentary, setCommentary] = useState<any>(null);

  // Interactive Bot Detail Modal state (when clicking any AI Bot in Leaderboard or Today)
  const [botDetail, setBotDetail] = useState<any>(null);
  const [botDetailTarget, setBotDetailTarget] = useState<TargetKind>("lo2_nhay");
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

  // Commit-Reveal & Cages state
  const [commitList, setCommitList] = useState<any[]>([]);
  const [verifyMsg, setVerifyMsg] = useState<Record<string, string>>({});
  const [cageMonitor, setCageMonitor] = useState<any>(null);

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
    const [h, rd, res, td, pb, lb, eq, cm, flds, clist, cg] = await Promise.all([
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
    setBotDetailTarget(target);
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

  const totalBotsCount = leaderboard?.agents?.length || health?.total_bots || 18;
  const filterByGroup = (items: any[]) =>
    botGroupFilter === "youtube"
      ? items.filter((b) => String(b.agent_id || "").startsWith("bot_yt_"))
      : botGroupFilter === "core"
      ? items.filter((b) => !String(b.agent_id || "").startsWith("bot_yt_"))
      : items;

  const topChartAgents = filterByGroup(leaderboard?.agents || []).slice(0, 7);

  // Derived active predicted board for Tab 1 switcher
  const allPredList: any[] = predBoards
    ? [
        ...(predBoards.consensus_board ? [predBoards.consensus_board] : []),
        ...(predBoards.boards || []),
      ]
    : [];
  const activePredBoard =
    allPredList.find((b) => b.agent_id === selectedPredBotId) || allPredList[0] || null;
  const compareBoardsList: any[] =
    comparePreset === "top4"
      ? allPredList.slice(0, 4)
      : comparePreset === "yt7"
      ? allPredList.filter((b) => b.agent_id === "consensus_top_ai" || String(b.agent_id).startsWith("bot_yt_"))
      : comparePreset === "top6"
      ? allPredList.slice(0, 7)
      : allPredList;

  return (
    <div>
      {/* Top Minimal Navigation Bar */}
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <h1>XSMB KẾT QUẢ &amp; ĐẤU TRƯỜNG AI</h1>
            <span>
              Dữ liệu sạch 2005–2026 ({health?.total_draws_21y?.toLocaleString("vi-VN") || "7.905"} kỳ) · Đơn vị ảo{" "}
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
              4. SHA-256 &amp; 5 Lồng Cầu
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

      {/* Main 2-Column Content */}
      <main className="page-wrap">
        <div>
          {/* TAB 1: AUTHENTIC MINIMALIST XSMB RESULTS + TODAY'S AI PICKS */}
          {tab === "results" && (
            <>
              <section className="card">
                <div className="card-head">
                  <h2 className="card-title">
                    Kết Quả XSMB — {drawResult ? `${drawResult.weekday_vi}, ngày ${drawResult.draw_date}` : "Đang tải..."}
                    {drawResult ? ` (Đài ${STATION_LABELS[drawResult.station] || drawResult.station})` : ""}
                  </h2>
                  <select
                    className="select num"
                    value={selectedDate}
                    onChange={(e) => handleDateChange(e.target.value)}
                  >
                    {recentDates.map((d) => (
                      <option key={d.draw_date} value={d.draw_date}>
                        {d.draw_date} ({d.weekday_vi} · ĐB {d.gdb})
                      </option>
                    ))}
                  </select>
                </div>

                {drawResult && (
                  <div className="card-body">
                    <XsmbBoardTable
                      prizes={drawResult.prizes}
                      headsTable={drawResult.heads_table}
                      onNumberClick={(num2) => sendChat(`Kiểm tra số ${num2} hôm nay`)}
                    />
                  </div>
                )}
              </section>

              {/* FULL 27-PRIZE PREDICTED BOARDS FOR NEXT DRAW (Multiple AI Bots) */}
              {predBoards && (
                <section className="card">
                  <div className="card-head">
                    <h2 className="card-title">
                      Bảng Kết Quả Dự Đoán 27 Giải — {predBoards.weekday_vi}, ngày {predBoards.draw_date} (Đài{" "}
                      {STATION_LABELS[predBoards.station] || predBoards.station})
                    </h2>
                    <div style={{ display: "flex", gap: 4 }}>
                      <button
                        type="button"
                        className={`btn btn-sm ${predViewMode === "single" ? "btn-primary" : ""}`}
                        onClick={() => setPredViewMode("single")}
                      >
                        Xem 1 bảng đầy đủ
                      </button>
                      <button
                        type="button"
                        className={`btn btn-sm ${predViewMode === "compare" ? "btn-primary" : ""}`}
                        onClick={() => setPredViewMode("compare")}
                      >
                        So sánh nhiều bảng ({allPredList.length})
                      </button>
                    </div>
                  </div>

                  <div className="card-body">
                    {predBoards.commitment?.picks_hidden ? (
                      <div>
                        <b>Chế độ COMMIT_REVEAL đang bật:</b> toàn bộ bảng dự đoán 27 giải đã được khóa sau mã băm{" "}
                        <code className="mono">{predBoards.commitment.sha256_hash}</code> đến 18:35.
                      </div>
                    ) : predViewMode === "single" ? (
                      <>
                        {/* Bot switcher pills: Hội đồng AI + all 11 AI Bots */}
                        <div className="bot-switcher">
                          {allPredList.map((b: any) => {
                            const isCons = b.agent_id === "consensus_top_ai";
                            const isActive = activePredBoard?.agent_id === b.agent_id;
                            return (
                              <button
                                key={b.agent_id}
                                type="button"
                                className={`bot-tab ${isActive ? "active" : ""}`}
                                onClick={() => setSelectedPredBotId(b.agent_id)}
                              >
                                <span>{isCons ? "★ Hội đồng AI" : `#${b.rank} ${b.display_name}`}</span>
                                {!isCons && (
                                  <span className="tab-sub">
                                    {b.ending_cb < 0
                                      ? `VAY ÂM`
                                      : `${b.cumulative_roi_pct >= 0 ? "+" : ""}${b.cumulative_roi_pct.toFixed(0)}%`}
                                  </span>
                                )}
                              </button>
                            );
                          })}
                        </div>

                        {activePredBoard && (
                          <>
                            <div className="pred-summary-bar">
                              <div>
                                <b>
                                  {activePredBoard.agent_id === "consensus_top_ai"
                                    ? "★ Bảng Dự Đoán Hội Đồng AI Tổng Hợp"
                                    : `#${activePredBoard.rank} ${activePredBoard.display_name}`}
                                </b>
                                {activePredBoard.referee_label && (
                                  <>
                                    {" · "}
                                    <span
                                      className={`badge ${
                                        activePredBoard.ending_cb < 0
                                          ? "badge-red"
                                          : "badge-gray"
                                      }`}
                                    >
                                      {activePredBoard.referee_label}
                                    </span>
                                  </>
                                )}
                                <div style={{ color: "#475569", marginTop: 3 }}>
                                  {activePredBoard.summary_note} (Ô viền đỏ là các số Lô Bot chọn đánh — bấm vào bất kỳ giải nào để hỏi Chatbot)
                                </div>
                              </div>
                              {activePredBoard.agent_id !== "consensus_top_ai" && (
                                <div style={{ display: "flex", gap: 4 }}>
                                  <button
                                    type="button"
                                    className="btn btn-sm"
                                    onClick={() => openBotDetail(activePredBoard.agent_id, "lo2_nhay")}
                                  >
                                    Xem đánh Lô
                                  </button>
                                  <button
                                    type="button"
                                    className="btn btn-sm"
                                    onClick={() => openBotDetail(activePredBoard.agent_id, "de2")}
                                  >
                                    Xem đánh Đề
                                  </button>
                                  <button
                                    type="button"
                                    className="btn btn-sm"
                                    onClick={() => openBotDetail(activePredBoard.agent_id, "de3")}
                                  >
                                    Xem đánh 3 càng
                                  </button>
                                </div>
                              )}
                            </div>

                            <XsmbBoardTable
                              prizes={activePredBoard.prizes}
                              headsTable={activePredBoard.heads_table}
                              highlightNumbers={activePredBoard.highlighted_lo2 || []}
                              onNumberClick={(num2) => sendChat(`Kiểm tra số ${num2} hôm nay`)}
                            />
                          </>
                        )}
                      </>
                    ) : (
                      <>
                        {/* Multi-board side-by-side comparison mode */}
                        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: 8, marginBottom: 10 }}>
                          <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                            {(
                              [
                                ["top4", "Hội đồng + Top 3 (4 bảng)"],
                                ["yt7", "Hội đồng + 7 Bot YouTube (8 bảng)"],
                                ["top6", "Hội đồng + Top 6 (7 bảng)"],
                                ["all", `Tất cả (${allPredList.length} bảng)`],
                              ] as const
                            ).map(([k, lbl]) => (
                              <button
                                key={k}
                                type="button"
                                className={`btn btn-sm ${comparePreset === k ? "btn-primary" : ""}`}
                                onClick={() => setComparePreset(k)}
                              >
                                {lbl}
                              </button>
                            ))}
                          </div>
                          <span style={{ fontSize: 12, color: "#64748b" }}>
                            Ô viền đỏ là số Lô Bot chọn đánh · Bấm tên Bot để xem chi tiết cách đánh
                          </span>
                        </div>

                        <div className="multi-board-grid">
                          {compareBoardsList.map((b: any) => {
                            const isCons = b.agent_id === "consensus_top_ai";
                            return (
                              <div className="mini-board-card" key={b.agent_id}>
                                <div className="mini-board-head">
                                  <div>
                                    {isCons ? (
                                      <b>★ Hội Đồng AI Tổng Hợp</b>
                                    ) : (
                                      <button
                                        type="button"
                                        className="bot-link-btn"
                                        onClick={() => openBotDetail(b.agent_id)}
                                      >
                                        #{b.rank} {b.display_name}
                                      </button>
                                    )}
                                    <div style={{ fontSize: 11, color: "#64748b" }}>
                                      {isCons
                                        ? "Tổng hợp trọng số NAV & đồng thuận"
                                        : b.ending_cb < 0
                                        ? `VAY ÂM (${fmtShortCb(b.ending_cb)}) · Đánh ${b.lo2_picks.length} số (${fmtShortCb(b.total_alloc_cb)} cb)`
                                        : `Đánh ${b.lo2_picks.length} số (${fmtShortCb(b.total_alloc_cb)} cb) · ROI ${b.cumulative_roi_pct >= 0 ? "+" : ""}${b.cumulative_roi_pct.toFixed(1)}%`}
                                    </div>
                                  </div>
                                  {!isCons && (
                                    <button
                                      type="button"
                                      className="btn btn-sm"
                                      onClick={() => openBotDetail(b.agent_id)}
                                    >
                                      Xem đánh gì
                                    </button>
                                  )}
                                </div>
                                <div style={{ padding: 6 }}>
                                  <XsmbBoardTable
                                    prizes={b.prizes}
                                    highlightNumbers={b.highlighted_lo2 || []}
                                    compact
                                    showHeads={false}
                                    onNumberClick={(num2) => sendChat(`Kiểm tra số ${num2} hôm nay`)}
                                  />
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </>
                    )}
                  </div>
                </section>
              )}

              {/* Today's Events + All 11 AI Bots' Picks BEFORE draw time */}
              {todayData && (
                <>
                  <section className="card">
                    <div className="card-head">
                      <h2 className="card-title">
                        Kỳ kế tiếp ({todayData.draw_date}) — Sự kiện kích hoạt ({todayData.events?.length || 0})
                      </h2>
                      <span className="mono">
                        SHA-256 ({todayData.commitment?.status}): {String(todayData.commitment?.sha256_hash || "").slice(0, 18)}...
                      </span>
                    </div>
                    <div className="card-body">
                      <div className="event-list">
                        {(todayData.events || []).map((ev: any, idx: number) => (
                          <div className="event-item" key={idx}>
                            <span className={`badge ${ev.source_kind === "in_data" ? "badge-amber" : "badge-blue"}`}>
                              {ev.event_code}
                            </span>{" "}
                            <b>{ev.title}</b> — {ev.detail}
                          </div>
                        ))}
                      </div>

                      {todayData.commitment?.status === "LOCKED" && (
                        <form
                          onSubmit={handleAddCustomEvent}
                          style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 10 }}
                        >
                          <input
                            className="input"
                            style={{ width: 200 }}
                            placeholder="Thêm sự kiện nóng (tiêu đề)..."
                            value={evTitle}
                            onChange={(e) => setEvTitle(e.target.value)}
                          />
                          <input
                            className="input"
                            style={{ flex: 1, minWidth: 200 }}
                            placeholder="Chi tiết sự kiện để Bot Sự Kiện LLM phân tích lại..."
                            value={evDetail}
                            onChange={(e) => setEvDetail(e.target.value)}
                          />
                          <button className="btn btn-primary btn-sm" disabled={evBusy} type="submit">
                            {evBusy ? "Đang cập nhật..." : "Bơm sự kiện cho Bot LLM"}
                          </button>
                        </form>
                      )}
                    </div>
                  </section>

                  <section className="card">
                    <div className="card-head">
                      <div>
                        <h2 className="card-title">
                          Hôm nay {totalBotsCount} AI Bot chọn số gì ({todayData.draw_date}) — Tách riêng 3 mục Lô / Đề / 3 càng
                        </h2>
                        <div style={{ fontSize: 11.5, color: "#64748b", marginTop: 2 }}>
                          Bấm tên Bot để xem chi tiết cách đánh &amp; lịch sử, bấm số để tra cứu Chatbot.
                        </div>
                      </div>
                      <div style={{ display: "flex", flexWrap: "wrap", gap: 4, alignItems: "center" }}>
                        {(
                          [
                            ["all", `Tất cả (${totalBotsCount})`],
                            ["youtube", "7 Bot YouTube Hybrid"],
                            ["core", "11 Bot Cơ Bản"],
                          ] as const
                        ).map(([gk, glbl]) => (
                          <button
                            key={gk}
                            type="button"
                            className={`btn btn-sm ${botGroupFilter === gk ? "btn-primary" : ""}`}
                            onClick={() => setBotGroupFilter(gk)}
                          >
                            {glbl}
                          </button>
                        ))}
                        <span style={{ color: "#cbd5e1", margin: "0 2px" }}>|</span>
                        {TARGET_TABS.map(([k, lbl]) => (
                          <button
                            key={k}
                            type="button"
                            className={`btn btn-sm ${todayTarget === k ? "btn-primary" : ""}`}
                            onClick={() => handleTodayTargetChange(k)}
                          >
                            {lbl}
                          </button>
                        ))}
                      </div>
                    </div>
                    <div className="card-body" style={{ padding: 0, overflowX: "auto" }}>
                      {todayData.commitment?.picks_hidden ? (
                        <div style={{ padding: 14 }}>
                          <b>Chế độ COMMIT_REVEAL đang bật:</b> danh sách số được ẩn sau mã băm{" "}
                          <code className="mono">{todayData.commitment.sha256_hash}</code> đến 18:35.
                        </div>
                      ) : (
                        <table className="data-table">
                          <thead>
                            <tr>
                              <th className="text-center">#</th>
                              <th>AI Bot</th>
                              <th className="text-right">
                                {todayTarget === "lo2_nhay"
                                  ? "Vốn Lô (cb) / ROI"
                                  : todayTarget === "de2"
                                  ? "Vốn Đề (cb) / ROI"
                                  : "Vốn 3C (cb) / ROI"}
                              </th>
                              <th>
                                {todayTarget === "lo2_nhay"
                                  ? "Lô 2 số chọn hôm nay (00–99 · phân bổ cb)"
                                  : todayTarget === "de2"
                                  ? "Đề 2 số G.ĐB chọn hôm nay (00–99 · phân bổ cb)"
                                  : "3 càng Đề G.ĐB chọn hôm nay (000–999 · phân bổ cb)"}
                              </th>
                              <th className="text-right">Trúng 30d</th>
                              <th>Đánh giá / Trọng tài v3</th>
                            </tr>
                          </thead>
                          <tbody>
                            {filterByGroup(todayData.bots || []).map((b: any) => {
                              const activeList: any[] =
                                todayTarget === "lo2_nhay"
                                  ? b.lo2_picks || []
                                  : todayTarget === "de2"
                                  ? b.de2_picks || []
                                  : b.de3_picks || [];
                              const isInDebt = Number(b.ending_cb) < 0;
                              const isYtBot = String(b.agent_id || "").startsWith("bot_yt_");
                              return (
                                <tr
                                  key={b.agent_id}
                                  className="clickable-row"
                                  onClick={() => openBotDetail(b.agent_id, todayTarget)}
                                >
                                  <td className="text-center">
                                    <b>#{b.rank}</b>
                                  </td>
                                  <td>
                                    <button
                                      type="button"
                                      className="bot-link-btn"
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        openBotDetail(b.agent_id, todayTarget);
                                      }}
                                    >
                                      {b.display_name}
                                    </button>{" "}
                                    {isYtBot && <span className="badge badge-blue">YT RAG</span>}
                                    <div style={{ fontSize: 11, color: "#64748b" }}>
                                      {b.category} · <span style={{ color: "#1d4ed8" }}>Xem chi tiết →</span>
                                    </div>
                                  </td>
                                  <td className="text-right">
                                    <div className={isInDebt ? "neg" : ""}>{fmtCb(b.ending_cb)}</div>
                                    <div className={b.cumulative_roi_pct >= 0 ? "pos" : "neg"}>
                                      {isInDebt && <span className="badge badge-red" style={{ marginRight: 4 }}>VAY ÂM</span>}
                                      {b.cumulative_roi_pct >= 0 ? "+" : ""}
                                      {b.cumulative_roi_pct.toFixed(1)}%
                                    </div>
                                  </td>
                                  <td>
                                    <div>
                                      {activeList.map((p: any, pi: number) => (
                                        <button
                                          key={pi}
                                          type="button"
                                          className="num-pill"
                                          title={p.reasoning}
                                          onClick={(e) => {
                                            e.stopPropagation();
                                            sendChat(`Kiểm tra số ${p.number} hôm nay`);
                                          }}
                                        >
                                          <span>{p.number}</span>
                                          <span className="cb-sub">
                                            {todayTarget === "lo2_nhay" && p.points > 0
                                              ? `${p.points}đ · ${fmtShortCb(p.alloc_cb)}`
                                              : fmtShortCb(p.alloc_cb)}
                                          </span>
                                        </button>
                                      ))}
                                      {todayTarget === "lo2_nhay" && activeList[0]?.event_tags && (
                                        <div style={{ marginTop: 2 }}>
                                          <span className="badge badge-amber">{activeList[0].event_tags}</span>
                                        </div>
                                      )}
                                    </div>
                                  </td>
                                  <td className="text-right">{b.hit_rate_30d_pct.toFixed(1)}%</td>
                                  <td>
                                    <span className={`badge ${isInDebt ? "badge-red" : "badge-gray"}`}>
                                      {b.referee_label}
                                    </span>
                                    {todayTarget === "lo2_nhay" && (
                                      <div style={{ fontSize: 11, color: "#64748b", marginTop: 2 }}>
                                        w={b.v3_weight.toFixed(3)} · p={b.v3_pvalue.toFixed(3)}
                                      </div>
                                    )}
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      )}
                    </div>
                  </section>
                </>
              )}
            </>
          )}

          {/* TAB 2: LEADERBOARD & EQUITY CURVE */}
          {tab === "leaderboard" && (
            <>
              {commentary?.headline && (
                <section className="card">
                  <div className="card-head">
                    <h2 className="card-title">Bản tin Trọng tài v3 ({commentary.draw_date})</h2>
                    <span className="badge badge-gray">{commentary.model_used}</span>
                  </div>
                  <div className="card-body">
                    <div style={{ fontWeight: 700, marginBottom: 4 }}>{commentary.headline}</div>
                    <SimpleMarkdown text={commentary.summary_md} />
                  </div>
                </section>
              )}

              <section className="card">
                <div className="card-head">
                  <div>
                    <h2 className="card-title">Bảng Xếp Hạng {totalBotsCount} AI Bot — Vốn khởi điểm 10.000.000 cb</h2>
                    <div style={{ fontSize: 11.5, color: "#64748b", marginTop: 2 }}>
                      Bấm vào bất kỳ Bot AI nào bên dưới để xem <b>hôm nay đánh gì, đánh ra sao</b>, bảng dự đoán 27 giải &amp; lịch sử 15 kỳ gần nhất.
                    </div>
                  </div>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 4, alignItems: "center" }}>
                    {(
                      [
                        ["all", `Tất cả (${totalBotsCount})`],
                        ["youtube", "7 Bot YouTube Hybrid"],
                        ["core", "11 Bot Cơ Bản"],
                      ] as const
                    ).map(([gk, glbl]) => (
                      <button
                        key={gk}
                        type="button"
                        className={`btn btn-sm ${botGroupFilter === gk ? "btn-primary" : ""}`}
                        onClick={() => setBotGroupFilter(gk)}
                      >
                        {glbl}
                      </button>
                    ))}
                    <span style={{ color: "#cbd5e1", margin: "0 2px" }}>|</span>
                    {TARGET_TABS.map(([k, lbl]) => (
                      <button
                        key={k}
                        className={`btn btn-sm ${lbTarget === k ? "btn-primary" : ""}`}
                        onClick={() => handleTargetChange(k)}
                      >
                        {lbl}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="card-body" style={{ padding: 0, overflowX: "auto" }}>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th className="text-center">#</th>
                        <th>AI Bot &amp; Luật đi vốn (bấm để xem chi tiết)</th>
                        <th className="text-right">Tài sản (cb)</th>
                        <th className="text-right">ROI</th>
                        <th className="text-right">Max DD</th>
                        <th className="text-right">Trúng 30d / Tổng</th>
                        <th className="text-right">Ngày thường vs. Sự kiện</th>
                        <th>Trọng tài v3</th>
                      </tr>
                    </thead>
                    <tbody>
                      {filterByGroup(leaderboard?.agents || []).map((a: any) => (
                        <tr
                          key={a.agent_id}
                          className="clickable-row"
                          onClick={() => openBotDetail(a.agent_id, lbTarget)}
                        >
                          <td className="text-center">
                            <b>#{a.rank}</b>
                          </td>
                          <td>
                            <button
                              type="button"
                              className="bot-link-btn"
                              onClick={(e) => {
                                e.stopPropagation();
                                openBotDetail(a.agent_id, lbTarget);
                              }}
                            >
                              {a.display_name}
                            </button>{" "}
                            {String(a.agent_id || "").startsWith("bot_yt_") && (
                              <span className="badge badge-blue">YT RAG</span>
                            )}
                            <div style={{ fontSize: 11, color: "#64748b" }}>
                              {lbTarget === "lo2_nhay"
                                ? a.sizing_rule
                                : lbTarget === "de2"
                                ? "Đề 2 số: từ 100k cb (tự vay âm & tăng gỡ · 1k ăn 95k)"
                                : "3 càng Đề: từ 50k cb (tự vay âm & tăng gỡ · 1k ăn 900k)"}{" "}
                              ·{" "}
                              <span style={{ color: "#1d4ed8", fontWeight: 600 }}>
                                {lbTarget === "lo2_nhay"
                                  ? "Xem đánh Lô →"
                                  : lbTarget === "de2"
                                  ? "Xem đánh Đề →"
                                  : "Xem đánh 3 càng →"}
                              </span>
                            </div>
                          </td>
                          <td className={`text-right ${a.ending_cb < 0 ? "neg" : ""}`}>
                            {fmtCb(a.ending_cb)}
                            {a.ending_cb < 0 && (
                              <div>
                                <span className="badge badge-red">VAY ÂM</span>
                              </div>
                            )}
                          </td>
                          <td className={`text-right ${a.cumulative_roi >= 0 ? "pos" : "neg"}`}>
                            {fmtPct(a.cumulative_roi, true)}
                          </td>
                          <td className="text-right">{fmtPct(a.max_drawdown)}</td>
                          <td className="text-right">
                            {(a.hit_rate_30d * 100).toFixed(1)}% / {(a.hit_rate_all * 100).toFixed(1)}%
                          </td>
                          <td className="text-right">
                            {(a.normal_hit_rate * 100).toFixed(1)}% vs.{" "}
                            <b>{a.event_days_count > 0 ? `${(a.event_hit_rate * 100).toFixed(1)}%` : "—"}</b>
                            <div style={{ fontSize: 11, color: "#64748b" }}>
                              ({a.event_days_count}d SK · p={a.event_vs_normal_p.toFixed(2)})
                            </div>
                          </td>
                          <td>
                            <span className={`badge ${a.ending_cb < 0 ? "badge-red" : "badge-gray"}`}>
                              {a.referee_label}
                            </span>
                            <div style={{ fontSize: 11, color: "#64748b" }}>
                              w={a.v3_weight.toFixed(3)} · p={a.paired_pvalue_all.toFixed(3)}
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>

              <section className="card">
                <div className="card-head">
                  <h2 className="card-title">Đường cong Tài sản (NAV cb — 365 kỳ gần nhất, Top 7 Bot)</h2>
                </div>
                <div className="card-body" style={{ height: 340 }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={equityData?.series || []}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="draw_date" tick={{ fontSize: 11 }} minTickGap={30} />
                      <YAxis
                        tick={{ fontSize: 11 }}
                        tickFormatter={(v) => `${(Number(v) / 1_000_000).toFixed(1)}M`}
                      />
                      <Tooltip formatter={(val: any) => fmtCb(Number(val))} />
                      <Legend wrapperStyle={{ fontSize: 12 }} />
                      {topChartAgents.map((a: any, i: number) => (
                        <Line
                          key={a.agent_id}
                          type="monotone"
                          dataKey={a.agent_id}
                          name={a.display_name}
                          stroke={LINE_COLORS[i % LINE_COLORS.length]}
                          strokeWidth={a.agent_id === "bot_v4_kelly" || a.agent_id === "bot_e0_random" ? 2.2 : 1.5}
                          dot={false}
                          isAnimationActive={false}
                        />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </section>
            </>
          )}

          {/* TAB 3: SAFE 21-YEAR RULE BACKTEST LAB */}
          {tab === "lab" && (
            <section className="card">
              <div className="card-head">
                <h2 className="card-title">Phòng Backtest 21 Năm (2005–2026) — Safe JSON Rule DSL</h2>
              </div>
              <div className="card-body">
                <div style={{ display: "flex", gap: 6, marginBottom: 10 }}>
                  <input
                    className="input"
                    style={{ flex: 1 }}
                    value={nlText}
                    onChange={(e) => setNlText(e.target.value)}
                    placeholder="Gõ luật bằng tiếng Việt (vd: chọn các số gan trên 12 ngày và đuôi chẵn)..."
                  />
                  <button className="btn" disabled={btBusy} onClick={handleTranslateRule}>
                    Dịch sang Luật
                  </button>
                  <button className="btn btn-primary" disabled={btBusy} onClick={handleRunBacktest}>
                    {btBusy ? "Đang chạy..." : "Chạy Backtest"}
                  </button>
                </div>

                <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginBottom: 10 }}>
                  <select
                    className="select"
                    value={ruleSpec.target}
                    onChange={(e) => setRuleSpec({ ...ruleSpec, target: e.target.value })}
                  >
                    <option value="lo2_nhay">Lô 2 số (tính nháy)</option>
                    <option value="de2">Đề 2 số (G.ĐB)</option>
                  </select>
                  <select
                    className="select"
                    value={ruleSpec.payout_table}
                    onChange={(e) => setRuleSpec({ ...ruleSpec, payout_table: e.target.value })}
                  >
                    <option value="arena">Bảng Đấu Trường (Lô 27k ăn 99k · Đề 1k ăn 95k)</option>
                    <option value="near_fair">Bảng sát công bằng (Lô 27 ăn 99 · Đề 1 ăn 99)</option>
                    <option value="traditional">Bảng truyền thống (Lô 23 ăn 80 · Đề 1 ăn 70)</option>
                  </select>
                  <input
                    className="input num"
                    type="number"
                    style={{ width: 85 }}
                    value={ruleSpec.start_year}
                    onChange={(e) => setRuleSpec({ ...ruleSpec, start_year: Number(e.target.value) })}
                  />
                  <span style={{ alignSelf: "center" }}>đến</span>
                  <input
                    className="input num"
                    type="number"
                    style={{ width: 85 }}
                    value={ruleSpec.end_year}
                    onChange={(e) => setRuleSpec({ ...ruleSpec, end_year: Number(e.target.value) })}
                  />
                  <select
                    className="select"
                    value={ruleSpec.sort_by}
                    onChange={(e) => setRuleSpec({ ...ruleSpec, sort_by: e.target.value })}
                  >
                    {labFields.map((f) => (
                      <option key={f.name} value={f.name}>
                        Xếp theo: {f.name}
                      </option>
                    ))}
                  </select>
                </div>

                <div style={{ marginBottom: 12, fontSize: 12, color: "#475569" }}>
                  <b>Điều kiện hiện tại:</b>{" "}
                  {(ruleSpec.conditions || []).map((c: any, idx: number) => (
                    <span key={idx} className="badge badge-blue" style={{ marginRight: 6 }}>
                      {c.field} {c.op} {c.value}
                    </span>
                  ))}
                </div>

                {btResult && (
                  <>
                    <div className="kpi-grid">
                      <div className="kpi-box">
                        <div className="kpi-label">Vốn cuối (từ 10M cb)</div>
                        <div className="kpi-val">{fmtCb(btResult.ending_cb)}</div>
                      </div>
                      <div className="kpi-box">
                        <div className="kpi-label">Net ROI</div>
                        <div className={`kpi-val ${btResult.net_roi >= 0 ? "pos" : "neg"}`}>
                          {fmtPct(btResult.net_roi, true)}
                        </div>
                      </div>
                      <div className="kpi-box">
                        <div className="kpi-label">ROI bỏ top 1% thắng</div>
                        <div className={`kpi-val ${btResult.roi_drop_top1pct >= 0 ? "pos" : "neg"}`}>
                          {fmtPct(btResult.roi_drop_top1pct, true)}
                        </div>
                      </div>
                      <div className="kpi-box">
                        <div className="kpi-label">Max Drawdown</div>
                        <div className="kpi-val">{fmtPct(btResult.max_drawdown)}</div>
                      </div>
                      <div className="kpi-box">
                        <div className="kpi-label">Permutation p-value</div>
                        <div className="kpi-val">{btResult.permutation_p.toFixed(4)}</div>
                      </div>
                      <div className="kpi-box">
                        <div className="kpi-label">Số lệnh / Ngày</div>
                        <div className="kpi-val">
                          {btResult.n_bets.toLocaleString("vi-VN")} / {btResult.n_bet_days}d
                        </div>
                      </div>
                    </div>

                    <div className="event-item" style={{ marginBottom: 12 }}>
                      <b>Phán quyết Trọng tài v3:</b> {btResult.referee_verdict} (Nền lý thuyết EV:{" "}
                      {fmtPct(btResult.baseline_ev_fraction, true)}, Lift thực nghiệm: ×
                      {btResult.observed_lift.toFixed(3)})
                    </div>

                    <div style={{ height: 260 }}>
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={btResult.equity_curve || []}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                          <XAxis dataKey="draw_date" tick={{ fontSize: 11 }} minTickGap={25} />
                          <YAxis
                            tick={{ fontSize: 11 }}
                            tickFormatter={(v) => `${(Number(v) / 1_000_000).toFixed(1)}M`}
                          />
                          <Tooltip formatter={(val: any) => fmtCb(Number(val))} />
                          <Line type="monotone" dataKey="nav_cb" name="Vốn mô phỏng (cb)" stroke="#c81e1e" strokeWidth={2} dot={false} isAnimationActive={false} />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </>
                )}
              </div>
            </section>
          )}

          {/* TAB 4: SHA-256 AUDIT & 5-CAGE MONITOR */}
          {tab === "audit" && (
            <>
              <section className="card">
                <div className="card-head">
                  <h2 className="card-title">Lịch sử Khóa Mật Mã SHA-256 (Chứng minh không sửa lệnh)</h2>
                </div>
                <div className="card-body" style={{ padding: 0, overflowX: "auto" }}>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Ngày quay</th>
                        <th>Trạng thái</th>
                        <th>Giờ khóa</th>
                        <th>SHA-256 Hash</th>
                        <th>Kiểm chứng trên trình duyệt</th>
                      </tr>
                    </thead>
                    <tbody>
                      {commitList.map((c) => (
                        <tr key={c.draw_date}>
                          <td>
                            <b>{c.draw_date}</b>
                          </td>
                          <td>
                            <span className={`badge ${c.status === "REVEALED" ? "badge-green" : "badge-amber"}`}>
                              {c.status}
                            </span>
                          </td>
                          <td className="num">{c.committed_at}</td>
                          <td className="mono">{String(c.sha256_hash).slice(0, 24)}...</td>
                          <td>
                            <button className="btn btn-sm" onClick={() => handleVerifySha(c.draw_date)}>
                              Verify SHA-256
                            </button>
                            {verifyMsg[c.draw_date] && (
                              <div style={{ fontSize: 11, marginTop: 3, color: "#15803d" }}>
                                {verifyMsg[c.draw_date]}
                              </div>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>

              <section className="card">
                <div className="card-head">
                  <h2 className="card-title">Trạng thái Kiểm định 5 Lồng Cầu &amp; Cổng Cứng A5 (2005–2026)</h2>
                </div>
                <div className="card-body">
                  {cageMonitor?.gate_verdict && (
                    <div className="kpi-grid">
                      <div className="kpi-box">
                        <div className="kpi-label">Phán quyết Cổng cứng A5</div>
                        <div className="kpi-val neg">
                          {cageMonitor.gate_verdict.verdict} ({cageMonitor.gate_verdict.n_passed_strategies}/
                          {cageMonitor.gate_verdict.n_locked_strategies})
                        </div>
                      </div>
                      <div className="kpi-box">
                        <div className="kpi-label">Quét 3 càng 1.000 ô (BH-FDR)</div>
                        <div className="kpi-val">
                          {cageMonitor.a2_extended_scan?.three_digit_scan?.uniformity_bh_fdr_sig ?? 0} tín hiệu
                        </div>
                      </div>
                      <div className="kpi-box">
                        <div className="kpi-label">Quét 4.950 cặp Xiên 2 (BH-FDR)</div>
                        <div className="kpi-val">
                          {cageMonitor.a2_extended_scan?.pair_bridge_regime_b?.f3_xien2_bh_fdr_sig ?? 0} tín hiệu
                        </div>
                      </div>
                      <div className="kpi-box">
                        <div className="kpi-label">Quét 11.449 cầu 107×107</div>
                        <div className="kpi-val">
                          {cageMonitor.a2_extended_scan?.pair_bridge_regime_b?.f4_bridge_nhay_bh_fdr_sig ?? 0} tín hiệu
                        </div>
                      </div>
                    </div>
                  )}
                  <pre className="md-pre" style={{ fontSize: 12, color: "#334155", maxHeight: 360, overflowY: "auto" }}>
                    {cageMonitor?.deep_107_md || "Đang tải báo cáo 5 lồng cầu..."}
                  </pre>
                </div>
              </section>
            </>
          )}
        </div>

        {/* STICKY RIGHT COLUMN: AGENT CHATBOT TRA CỨU SỐ */}
        <aside className="card chat-panel">
          <div className="card-head">
            <h2 className="card-title">Agent Chatbot — Tra cứu Số &amp; Trọng tài v3</h2>
            <span className="badge badge-blue">Gemini 3</span>
          </div>

          <div className="chat-messages">
            {messages.map((m, idx) => (
              <div key={idx} className={`chat-msg ${m.role}`}>
                <SimpleMarkdown text={m.text} />

                {/* Render compact structured bot-match cards when present */}
                {m.cards?.map((card, cIdx) => {
                  if (card.type === "number_lookup" && card.data?.matches_2d) {
                    return (
                      <div key={cIdx} style={{ marginTop: 8 }}>
                        {card.data.matches_2d.map((item: any) => (
                          <div
                            key={item.number}
                            style={{
                              border: "1px solid #cbd5e1",
                              borderRadius: 4,
                              padding: 8,
                              marginTop: 6,
                              background: "#f8fafc",
                            }}
                          >
                            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                              <b>
                                Số <span style={{ color: "#c81e1e" }}>{item.number}</span>
                              </b>
                              <span className="badge badge-blue">
                                {item.consensus_lo2_count}/{item.total_bots} Bot trùng
                              </span>
                            </div>
                            <div style={{ fontSize: 11.5, color: "#475569", marginBottom: 6 }}>
                              Gan: <b>{item.dossier_21y.current_gap_days}d</b> (TB {item.dossier_21y.mean_gap_days}d, max{" "}
                              {item.dossier_21y.max_gap_21y}d) · 30d: <b>{item.dossier_21y.hits_last_30d}</b> nháy
                            </div>
                            {item.matching_bots_lo2.length > 0 ? (
                              <table className="data-table" style={{ fontSize: 11.5 }}>
                                <thead>
                                  <tr>
                                    <th>Bot</th>
                                    <th className="text-right">Điểm cb</th>
                                    <th className="text-right">Trúng 30d</th>
                                  </tr>
                                </thead>
                                <tbody>
                                  {item.matching_bots_lo2.map((b: any) => (
                                    <tr key={b.agent_id}>
                                      <td>
                                        <b>#{b.rank}</b> {b.display_name}
                                        <div style={{ fontSize: 10.5, color: "#64748b" }}>
                                          p={b.v3_pvalue.toFixed(3)} · {b.referee_label}
                                        </div>
                                      </td>
                                      <td className="text-right">{fmtShortCb(b.alloc_cb)}</td>
                                      <td className="text-right">{b.hit_rate_30d_pct.toFixed(1)}%</td>
                                    </tr>
                                  ))}
                                </tbody>
                              </table>
                            ) : (
                              <div style={{ fontSize: 11.5, color: "#64748b" }}>
                                Không có Bot nào chọn số này trong danh sách Lô hôm nay.
                              </div>
                            )}
                          </div>
                        ))}
                      </div>
                    );
                  }
                  return null;
                })}

                {m.model && m.role === "bot" && m.model !== "system" && (
                  <div style={{ fontSize: 10.5, color: "#94a3b8", marginTop: 4 }}>Nguồn trả lời: {m.model}</div>
                )}
              </div>
            ))}
            {chatBusy && <div className="chat-msg bot">Đang đối chiếu dữ liệu {totalBotsCount} Bot &amp; Trọng tài v3...</div>}
          </div>

          <div className="chat-chips">
            {["27, 68", "Top 5 AI dẫn đầu", "Backtest gan > 12 đuôi chẵn", "Giải thích p-value"].map((chip) => (
              <button key={chip} type="button" className="chip-btn" onClick={() => sendChat(chip)}>
                {chip}
              </button>
            ))}
          </div>

          <form
            className="chat-form"
            onSubmit={(e) => {
              e.preventDefault();
              sendChat();
            }}
          >
            <input
              className="input"
              placeholder="Nhập số bạn chọn (vd: 05, 27) hoặc hỏi..."
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
            />
            <button className="btn btn-primary" type="submit" disabled={chatBusy}>
              Gửi
            </button>
          </form>
        </aside>
      </main>

      {/* INTERACTIVE BOT DETAIL MODAL (When clicking any AI Bot in Leaderboard / Today) */}
      {botDetailOpen && (
        <div className="modal-backdrop" onClick={() => setBotDetailOpen(false)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <div>
                {botDetailLoading || !botDetail ? (
                  <h2 className="card-title">Đang tải hồ sơ AI Bot...</h2>
                ) : (
                  <>
                    <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 8 }}>
                      <h2 className="card-title" style={{ fontSize: 16 }}>
                        #{botDetail.profile.rank} {botDetail.profile.display_name}
                      </h2>
                      <span className="badge badge-red">{botDetail.profile.target_title}</span>
                      <span
                        className={`badge ${
                          botDetail.profile.ending_cb < 0
                            ? "badge-red"
                            : "badge-blue"
                        }`}
                      >
                        {botDetail.profile.referee_label}
                      </span>
                    </div>
                    <div style={{ fontSize: 12, color: "#475569", marginTop: 2 }}>
                      {botDetail.profile.category} · Luật đi vốn ({botDetail.profile.target_short_name}):{" "}
                      <b>{botDetail.profile.sizing_rule}</b>
                    </div>
                  </>
                )}
              </div>
              <div style={{ display: "flex", gap: 6 }}>
                {botDetail && !botDetailLoading && (
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => {
                      const nums = (botDetail.today?.picks || []).map((p: any) => p.number).join(", ");
                      setBotDetailOpen(false);
                      sendChat(
                        nums
                          ? `Đánh giá chi tiết ${botDetail.profile.display_name} mục ${botDetail.profile.target_short_name} với số ${nums} hôm nay`
                          : `Đánh giá hiệu suất ${botDetail.profile.display_name} trên bảng xếp hạng`
                      );
                    }}
                  >
                    Hỏi Chatbot về Bot này
                  </button>
                )}
                <button type="button" className="btn btn-primary btn-sm" onClick={() => setBotDetailOpen(false)}>
                  Đóng ✕
                </button>
              </div>
            </div>

            <div className="modal-body">
              {botDetailLoading || !botDetail ? (
                <div style={{ padding: 20, textAlign: "center", color: "#64748b" }}>
                  Đang nạp dữ liệu đánh hôm nay, bảng dự đoán 27 giải &amp; lịch sử 15 kỳ...
                </div>
              ) : (
                <>
                  {/* 3 SEPARATED PREDICTION MODE TABS INSIDE MODAL */}
                  <div className="bot-switcher" style={{ marginBottom: 12 }}>
                    {TARGET_TABS.map(([tk, lbl]) => {
                      const ts = botDetail.targets_summary?.[tk];
                      const isActive = botDetail.active_target === tk;
                      return (
                        <button
                          key={tk}
                          type="button"
                          className={`bot-tab ${isActive ? "active" : ""}`}
                          onClick={() => openBotDetail(botDetail.profile.agent_id, tk)}
                        >
                          <span>{lbl}</span>
                          {ts && (
                            <span className="tab-sub">
                              #{ts.rank} ({ts.cumulative_roi_pct >= 0 ? "+" : ""}
                              {ts.cumulative_roi_pct.toFixed(0)}%)
                            </span>
                          )}
                        </button>
                      );
                    })}
                  </div>

                  {/* KPI Summary strictly for active target */}
                  <div className="kpi-grid">
                    <div className="kpi-box">
                      <div className="kpi-label">{botDetail.profile.asset_label}</div>
                      <div className="kpi-val">{fmtCb(botDetail.profile.ending_cb)}</div>
                      <div className={botDetail.profile.cumulative_roi_pct >= 0 ? "pos" : "neg"} style={{ fontSize: 12 }}>
                        {botDetail.profile.cumulative_roi_pct >= 0 ? "+" : ""}
                        {botDetail.profile.cumulative_roi_pct.toFixed(2)}% (Hạng #{botDetail.profile.rank})
                      </div>
                    </div>
                    <div className="kpi-box">
                      <div className="kpi-label">Max Drawdown ({botDetail.profile.target_short_name})</div>
                      <div className="kpi-val">{botDetail.profile.max_drawdown_pct.toFixed(2)}%</div>
                      <div style={{ fontSize: 11.5, color: "#64748b" }}>{botDetail.profile.payout_label}</div>
                    </div>
                    <div className="kpi-box">
                      <div className="kpi-label">Tỷ lệ trúng 30d / Tổng</div>
                      <div className="kpi-val">
                        {botDetail.profile.hit_rate_30d_pct.toFixed(1)}% / {botDetail.profile.hit_rate_all_pct.toFixed(1)}%
                      </div>
                      <div style={{ fontSize: 11.5, color: "#64748b" }}>{botDetail.profile.baseline_note}</div>
                    </div>
                    {botDetail.active_target === "lo2_nhay" ? (
                      <>
                        <div className="kpi-box">
                          <div className="kpi-label">Ngày thường vs. Sự kiện</div>
                          <div className="kpi-val">
                            {botDetail.profile.normal_hit_rate_pct.toFixed(1)}% vs.{" "}
                            {botDetail.profile.event_days_count > 0 ? `${botDetail.profile.event_hit_rate_pct.toFixed(1)}%` : "—"}
                          </div>
                          <div style={{ fontSize: 11.5, color: "#64748b" }}>
                            {botDetail.profile.event_days_count} ngày SK · Fisher p={botDetail.profile.event_vs_normal_p.toFixed(2)}
                          </div>
                        </div>
                        <div className="kpi-box">
                          <div className="kpi-label">Trọng tài v3 (w / p-value)</div>
                          <div className="kpi-val">p = {botDetail.profile.paired_pvalue_all.toFixed(3)}</div>
                          <div style={{ fontSize: 11.5, color: "#64748b" }}>Trọng số EG: {botDetail.profile.v3_weight.toFixed(3)}</div>
                        </div>
                      </>
                    ) : (
                      <div className="kpi-box">
                        <div className="kpi-label">Phạm vi &amp; Cách xét trúng</div>
                        <div className="kpi-val">
                          {botDetail.active_target === "de2" ? "2 số cuối G.ĐB" : "3 số cuối G.ĐB"}
                        </div>
                        <div style={{ fontSize: 11.5, color: "#64748b" }}>
                          {botDetail.active_target === "de2" ? "100 số (00–99) · 1k ăn 95k" : "1.000 số (000–999) · 1k ăn 900k"}
                        </div>
                      </div>
                    )}
                  </div>

                  {/* Strategy & Scientific Note */}
                  <div className="event-item" style={{ marginBottom: 12 }}>
                    <div>
                      <b>Nguyên lý chiến thuật:</b> {botDetail.profile.description}
                    </div>
                    <div style={{ marginTop: 4, color: "#b45309" }}>
                      <b>Ghi chú khoa học / Rủi ro:</b> {botDetail.profile.weakness_note}
                    </div>
                  </div>

                  {/* SECTION 1: TODAY'S EXACT BETS & HOW IT BETS (STRICTLY FOR ACTIVE TARGET) */}
                  <div className="card">
                    <div className="card-head">
                      <h3 className="card-title">
                        1. Hôm nay đánh {botDetail.today.target_short_name} gì &amp; đánh ra sao ({botDetail.today.weekday_vi},{" "}
                        {botDetail.today.draw_date} · Đài {STATION_LABELS[botDetail.today.station] || botDetail.today.station})
                      </h3>
                      {botDetail.today.is_event_surge ? (
                        <span className="badge badge-amber">KÍCH HOẠT SỰ KIỆN: {botDetail.today.event_tags}</span>
                      ) : (
                        <span className="badge badge-gray">
                          Tổng giải ngân {botDetail.today.target_short_name}: {fmtCb(botDetail.today.total_alloc_cb)} (
                          {botDetail.today.alloc_pct_of_nav}% NAV)
                        </span>
                      )}
                    </div>
                    <div className="card-body">
                      {botDetail.today.picks_hidden ? (
                        <div>
                          <b>Chế độ COMMIT_REVEAL đang bật:</b> lệnh hôm nay được ẩn sau mã băm{" "}
                          <code className="mono">{botDetail.today.sha256_hash}</code> đến 18:35.
                        </div>
                      ) : (
                        <>
                          <div className="event-item" style={{ marginBottom: 10, background: "#fef2f2", borderColor: "#fecaca" }}>
                            <b>Cách đánh {botDetail.today.target_short_name} hôm nay:</b> {botDetail.today.how_it_bets_today}
                          </div>

                          {(botDetail.today.picks || []).length > 0 ? (
                            <table className="data-table">
                              <thead>
                                <tr>
                                  <th className="text-center">{botDetail.today.number_col_label}</th>
                                  <th className="text-right">Phân bổ (cb)</th>
                                  <th className="text-right">% Quỹ {botDetail.today.target_short_name}</th>
                                  <th className="text-right">P(ước lượng)</th>
                                  <th>Lý do Bot chọn số này</th>
                                </tr>
                              </thead>
                              <tbody>
                                {(botDetail.today.picks || []).map((p: any, idx: number) => (
                                  <tr key={idx}>
                                    <td className="text-center">
                                      <button
                                        type="button"
                                        className="num-pill"
                                        onClick={() => {
                                          setBotDetailOpen(false);
                                          sendChat(`Kiểm tra số ${p.number} hôm nay`);
                                        }}
                                      >
                                        {p.number}
                                      </button>
                                    </td>
                                    <td className="text-right">
                                      <b>{fmtCb(p.alloc_cb)}</b>
                                      {botDetail.active_target === "lo2_nhay" && p.points > 0 && (
                                        <div style={{ fontSize: 11, color: "#64748b" }}>
                                          {p.points} điểm (27k/đ)
                                        </div>
                                      )}
                                    </td>
                                    <td className="text-right">{p.pct_of_nav.toFixed(2)}%</td>
                                    <td className="text-right">
                                      {botDetail.active_target === "de3"
                                        ? `${(p.prob_est * 100).toFixed(2)}%`
                                        : `${(p.prob_est * 100).toFixed(2)}%`}
                                    </td>
                                    <td>{p.reasoning}</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          ) : (
                            <div style={{ fontSize: 13, color: "#475569" }}>
                              Không phát sinh lệnh giải ngân {botDetail.today.target_short_name} cho kỳ {botDetail.today.draw_date}.
                            </div>
                          )}
                        </>
                      )}
                    </div>
                  </div>

                  {/* SECTION 2: THIS BOT'S FULL 27-PRIZE PREDICTED BOARD (HIGHLIGHT MATCHES ACTIVE TARGET) */}
                  {!botDetail.today.picks_hidden && botDetail.today.predicted_board && (
                    <div className="card">
                      <div className="card-head">
                        <h3 className="card-title">
                          2. Bảng Kết Quả Dự Đoán 27 Giải của {botDetail.profile.display_name} ({botDetail.today.draw_date})
                        </h3>
                        <span className="badge badge-red">
                          {botDetail.active_target === "lo2_nhay"
                            ? "Ô viền đỏ = Số Lô 2 số Bot đánh"
                            : botDetail.active_target === "de2"
                            ? "Ô viền đỏ = G.ĐB (gạch chân 2 số cuối đánh Đề)"
                            : "Ô viền đỏ = G.ĐB (gạch chân 3 số cuối đánh 3 càng)"}
                        </span>
                      </div>
                      <div className="card-body">
                        <XsmbBoardTable
                          prizes={botDetail.today.predicted_board.prizes}
                          headsTable={botDetail.today.predicted_board.heads_table}
                          highlightNumbers={botDetail.today.predicted_board.highlighted_lo2 || []}
                          highlightMode={botDetail.today.predicted_board.highlight_mode || "lo2"}
                          compact
                          onNumberClick={(num) => {
                            setBotDetailOpen(false);
                            sendChat(`Kiểm tra số ${num} hôm nay`);
                          }}
                        />
                      </div>
                    </div>
                  )}

                  {/* SECTION 3: RECENT 15-DAY REAL SETTLED PERFORMANCE STRICTLY FOR ACTIVE TARGET */}
                  <div className="card" style={{ marginBottom: 0 }}>
                    <div className="card-head">
                      <h3 className="card-title">
                        3. Thực chiến {botDetail.today.target_short_name} gần đây ({botDetail.recent_history.length} kỳ đã xổ gần nhất)
                      </h3>
                      <span className="badge badge-green">
                        {botDetail.active_target === "lo2_nhay"
                          ? "Xanh = Trúng nháy · Xám = Trượt"
                          : "Xanh = Trúng G.ĐB · Xám = Trượt"}
                      </span>
                    </div>
                    <div className="card-body" style={{ padding: 0, overflowX: "auto" }}>
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>Ngày quay</th>
                            <th>
                              {botDetail.active_target === "lo2_nhay"
                                ? "Các số Lô 2 số đã đánh & Kết quả nháy"
                                : botDetail.active_target === "de2"
                                ? "Số Đề 2 số G.ĐB đã đánh & Kết quả"
                                : "Số 3 càng G.ĐB đã đánh & Kết quả"}
                            </th>
                            <th className="text-right">Tổng đặt (cb)</th>
                            <th className="text-right">Lãi/Lỗ ngày</th>
                            <th className="text-right">Vốn {botDetail.today.target_short_name} cuối kỳ</th>
                          </tr>
                        </thead>
                        <tbody>
                          {botDetail.recent_history.map((h: any) => (
                            <tr key={h.draw_date}>
                              <td className="num">
                                <b>{h.draw_date}</b>
                                {h.is_event_surge && (
                                  <div>
                                    <span className="badge badge-amber">Sự kiện</span>
                                  </div>
                                )}
                              </td>
                              <td>
                                {h.picks.length === 0 ? (
                                  <span style={{ color: "#64748b", fontSize: 12 }}>Đứng ngoài (0 cb)</span>
                                ) : (
                                  h.picks.map((p: any, pi: number) => (
                                    <span
                                      key={pi}
                                      className={`hist-pill ${p.hit_count > 0 ? "hit" : ""}`}
                                      title={`Đặt ${fmtCb(p.alloc_cb)} · Lãi/Lỗ ${p.net_pnl_cb >= 0 ? "+" : ""}${fmtCb(p.net_pnl_cb)}`}
                                    >
                                      {p.number}
                                      {p.hit_count > 0 ? ` ×${p.hit_count}` : ""}
                                    </span>
                                  ))
                                )}
                              </td>
                              <td className="text-right">{fmtCb(h.total_staked_cb)}</td>
                              <td className={`text-right ${h.daily_pnl_cb > 0 ? "pos" : h.daily_pnl_cb < 0 ? "neg" : ""}`}>
                                {h.daily_pnl_cb > 0 ? "+" : ""}
                                {fmtCb(h.daily_pnl_cb)}
                              </td>
                              <td className="text-right">{fmtCb(h.ending_cb)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
