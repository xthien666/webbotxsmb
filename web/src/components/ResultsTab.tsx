import React from "react";
import { fmtCb, fmtShortCb } from "../api";
import {
  BotGroupFilter,
  ComparePreset,
  STATION_LABELS,
  TARGET_TABS,
  TargetKind,
  filterBotsByGroup,
} from "../types";
import { PredictedBoardsPanel } from "./PredictedBoardsPanel";
import { XsmbBoardTable } from "./XsmbBoardTable";

interface ResultsTabProps {
  recentDates: any[];
  selectedDate: string;
  onDateChange: (d: string) => void;
  drawResult: any;
  predBoards: any;
  selectedPredBotId: string;
  setSelectedPredBotId: (id: string) => void;
  predViewMode: "single" | "compare";
  setPredViewMode: (m: "single" | "compare") => void;
  comparePreset: ComparePreset;
  setComparePreset: (p: ComparePreset) => void;
  todayData: any;
  todayTarget: TargetKind;
  onTodayTargetChange: (t: TargetKind) => void;
  botGroupFilter: BotGroupFilter;
  setBotGroupFilter: (g: BotGroupFilter) => void;
  totalBotsCount: number;
  evTitle: string;
  setEvTitle: (s: string) => void;
  evDetail: string;
  setEvDetail: (s: string) => void;
  evBusy: boolean;
  onAddCustomEvent: (e: React.FormEvent) => void;
  openBotDetail: (agentId: string, target?: TargetKind) => void;
  sendChat: (msg: string) => void;
}

export function ResultsTab({
  recentDates,
  selectedDate,
  onDateChange,
  drawResult,
  predBoards,
  selectedPredBotId,
  setSelectedPredBotId,
  predViewMode,
  setPredViewMode,
  comparePreset,
  setComparePreset,
  todayData,
  todayTarget,
  onTodayTargetChange,
  botGroupFilter,
  setBotGroupFilter,
  totalBotsCount,
  evTitle,
  setEvTitle,
  evDetail,
  setEvDetail,
  evBusy,
  onAddCustomEvent,
  openBotDetail,
  sendChat,
}: ResultsTabProps) {
  const walletColLabel: Record<TargetKind, string> = {
    lo2_nhay: "Vốn Lô (cb) / ROI",
    de2: "Vốn Đề (cb) / ROI",
    de3: "Vốn 3C (cb) / ROI",
    de_dan: "Vốn Dàn Đề (cb) / ROI",
    xien: "Vốn Xiên (cb) / ROI",
  };
  const picksColLabel: Record<TargetKind, string> = {
    lo2_nhay: "Lô 2 số chọn hôm nay (00–99 · điểm & cb)",
    de2: "Đề 2 số G.ĐB chọn hôm nay (00–99 · 1k ăn 95k)",
    de3: "3 càng Đề G.ĐB chọn hôm nay (000–999 · 1k ăn 900k)",
    de_dan: "Dàn Đề 8–20 số hôm nay (1k/số ăn 95k)",
    xien: "Vé Xiên 2 (1 ăn 17) & Xiên 3 (1 ăn 65) hôm nay",
  };

  return (
    <>
      <section className="card">
        <div className="card-head">
          <h2 className="card-title">
            Kết Quả XSMB — {drawResult ? `${drawResult.weekday_vi}, ngày ${drawResult.draw_date}` : "Đang tải..."}
            {drawResult ? ` (Đài ${STATION_LABELS[drawResult.station] || drawResult.station})` : ""}
          </h2>
          <select className="select num" value={selectedDate} onChange={(e) => onDateChange(e.target.value)}>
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

      <PredictedBoardsPanel
        predBoards={predBoards}
        selectedPredBotId={selectedPredBotId}
        setSelectedPredBotId={setSelectedPredBotId}
        predViewMode={predViewMode}
        setPredViewMode={setPredViewMode}
        comparePreset={comparePreset}
        setComparePreset={setComparePreset}
        openBotDetail={openBotDetail}
        onNumberClick={(num2) => sendChat(`Kiểm tra số ${num2} hôm nay`)}
      />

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
                <form onSubmit={onAddCustomEvent} style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 10 }}>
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
                  Hôm nay {totalBotsCount} AI Bot chọn số gì ({todayData.draw_date}) — 5 Ví Tách Biệt
                </h2>
                <div style={{ fontSize: 11.5, color: "#64748b", marginTop: 2 }}>
                  Bấm tên Bot để xem chi tiết cách đánh, trạng thái khung &amp; lịch sử; bấm số để tra cứu Chatbot.
                </div>
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 4, alignItems: "center" }}>
                {(
                  [
                    ["all", `Tất cả (${totalBotsCount})`],
                    ["youtube", "7 Bot YouTube"],
                    ["core", `Cơ Bản & Tự Học (${Math.max(0, totalBotsCount - 7)})`],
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
                    onClick={() => onTodayTargetChange(k)}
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
                      <th className="text-right">{walletColLabel[todayTarget]}</th>
                      <th>{picksColLabel[todayTarget]}</th>
                      <th className="text-right">Trúng 30d</th>
                      <th>Đánh giá / Trọng tài v3</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filterBotsByGroup(todayData.bots || [], botGroupFilter).map((b: any) => {
                      const activeList: any[] = b.active_picks || [];
                      const isInDebt = Number(b.ending_cb) < 0;
                      const isYtBot = String(b.agent_id || "").startsWith("bot_yt_");
                      const isMeta = b.agent_id === "bot_meta_adaptive";
                      const isV2All = b.agent_id === "bot_meta_v2all";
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
                            {isMeta && <span className="badge badge-green">Tự Học v1</span>}
                            {isV2All && <span className="badge badge-red">v2All 5 Ví</span>}
                            {b.frame_badge && (
                              <div style={{ marginTop: 2 }}>
                                <span className="badge badge-amber">{b.frame_badge}</span>
                              </div>
                            )}
                            <div style={{ fontSize: 11, color: "#64748b", marginTop: 2 }}>
                              {b.never_won_in_window ? (
                                <span className="badge badge-gray">Chưa thắng ({b.window_total_days || 365}k)</span>
                              ) : b.days_since_last_win === 0 && b.last_win_date ? (
                                <span className="badge badge-green">★ Vừa thắng {b.last_win_date} (0 ngày)</span>
                              ) : b.last_win_date ? (
                                <span className="badge badge-amber">
                                  Thắng gần nhất {b.last_win_date} · {b.days_since_last_win} ngày chưa thắng
                                </span>
                              ) : null}{" "}
                              {b.total_win_days > 0 && (
                                <span style={{ marginLeft: 3 }}>({b.total_win_days} ngày thắng)</span>
                              )}
                            </div>
                            <div style={{ fontSize: 11, color: "#64748b" }}>
                              {b.category} · <span style={{ color: "#1d4ed8" }}>Xem chi tiết →</span>
                            </div>
                          </td>
                          <td className="text-right">
                            <div className={isInDebt ? "neg" : ""}>{fmtCb(b.ending_cb)}</div>
                            <div className={b.cumulative_roi_pct >= 0 ? "pos" : "neg"}>
                              {isInDebt && (
                                <span className="badge badge-red" style={{ marginRight: 4 }}>
                                  VAY ÂM
                                </span>
                              )}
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
                                    const qNum = String(p.number).split("-")[0];
                                    sendChat(`Kiểm tra số ${qNum} hôm nay`);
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
                            <span className={`badge ${isInDebt ? "badge-red" : "badge-gray"}`}>{b.referee_label}</span>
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
  );
}
