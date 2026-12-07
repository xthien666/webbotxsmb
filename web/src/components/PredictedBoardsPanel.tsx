import React from "react";
import { fmtShortCb } from "../api";
import { ComparePreset, STATION_LABELS, TargetKind } from "../types";
import { XsmbBoardTable } from "./XsmbBoardTable";

interface PredictedBoardsPanelProps {
  predBoards: any;
  selectedPredBotId: string;
  setSelectedPredBotId: (id: string) => void;
  predViewMode: "single" | "compare";
  setPredViewMode: (m: "single" | "compare") => void;
  comparePreset: ComparePreset;
  setComparePreset: (p: ComparePreset) => void;
  openBotDetail: (agentId: string, target?: TargetKind) => void;
  onNumberClick: (num: string) => void;
}

export function PredictedBoardsPanel({
  predBoards,
  selectedPredBotId,
  setSelectedPredBotId,
  predViewMode,
  setPredViewMode,
  comparePreset,
  setComparePreset,
  openBotDetail,
  onNumberClick,
}: PredictedBoardsPanelProps) {
  if (!predBoards) return null;

  const allPredList: any[] = [
    ...(predBoards.consensus_board ? [predBoards.consensus_board] : []),
    ...(predBoards.boards || []),
  ];
  const activePredBoard =
    allPredList.find((b) => b.agent_id === selectedPredBotId) || allPredList[0] || null;
  const compareBoardsList: any[] =
    comparePreset === "top4"
      ? allPredList.slice(0, 4)
      : comparePreset === "yt7"
      ? allPredList.filter(
          (b) => b.agent_id === "consensus_top_ai" || String(b.agent_id).startsWith("bot_yt_")
        )
      : comparePreset === "top6"
      ? allPredList.slice(0, 7)
      : allPredList;

  return (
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
                          ? "VAY ÂM"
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
                        <span className={`badge ${activePredBoard.ending_cb < 0 ? "badge-red" : "badge-gray"}`}>
                          {activePredBoard.referee_label}
                        </span>
                      </>
                    )}
                    <div style={{ color: "#475569", marginTop: 3 }}>
                      {activePredBoard.summary_note} (Ô viền đỏ là các số Lô Bot chọn đánh — bấm vào bất kỳ giải nào để hỏi Chatbot)
                    </div>
                  </div>
                  {activePredBoard.agent_id !== "consensus_top_ai" && (
                    <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                      <button type="button" className="btn btn-sm" onClick={() => openBotDetail(activePredBoard.agent_id, "lo2_nhay")}>
                        Lô
                      </button>
                      <button type="button" className="btn btn-sm" onClick={() => openBotDetail(activePredBoard.agent_id, "de2")}>
                        Đề
                      </button>
                      <button type="button" className="btn btn-sm" onClick={() => openBotDetail(activePredBoard.agent_id, "de3")}>
                        3 càng
                      </button>
                      <button type="button" className="btn btn-sm" onClick={() => openBotDetail(activePredBoard.agent_id, "de_dan")}>
                        Dàn Đề
                      </button>
                      <button type="button" className="btn btn-sm" onClick={() => openBotDetail(activePredBoard.agent_id, "xien")}>
                        Xiên 2/3
                      </button>
                    </div>
                  )}
                </div>

                <XsmbBoardTable
                  prizes={activePredBoard.prizes}
                  headsTable={activePredBoard.heads_table}
                  highlightNumbers={activePredBoard.highlighted_lo2 || []}
                  onNumberClick={onNumberClick}
                />
              </>
            )}
          </>
        ) : (
          <>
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
                          <button type="button" className="bot-link-btn" onClick={() => openBotDetail(b.agent_id)}>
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
                        <button type="button" className="btn btn-sm" onClick={() => openBotDetail(b.agent_id)}>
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
                        onNumberClick={onNumberClick}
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
  );
}
