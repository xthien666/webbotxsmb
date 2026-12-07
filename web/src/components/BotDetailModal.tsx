import React from "react";
import { fmtCb, fmtShortCb } from "../api";
import { STATION_LABELS, TARGET_TABS, TargetKind } from "../types";
import { XsmbBoardTable } from "./XsmbBoardTable";

interface BotDetailModalProps {
  open: boolean;
  loading: boolean;
  botDetail: any;
  onClose: () => void;
  onSwitchTarget: (agentId: string, target: TargetKind) => void;
  sendChat: (msg: string) => void;
}

export function BotDetailModal({
  open,
  loading,
  botDetail,
  onClose,
  onSwitchTarget,
  sendChat,
}: BotDetailModalProps) {
  if (!open) return null;

  const rt = botDetail?.profile?.runtime_state || {};
  const hasFrame = rt && typeof rt.frame === "object" && rt.frame && "num" in rt.frame;
  const isMetaBot = botDetail?.profile?.agent_id === "bot_meta_adaptive";
  const isV2AllBot = botDetail?.profile?.agent_id === "bot_meta_v2all";
  const wt = botDetail?.win_tracker || {};
  const winArchive: any[] = botDetail?.win_days_archive || [];
  const winEvBreakdown: any[] = botDetail?.win_event_breakdown || [];

  const scopeTitle: Record<TargetKind, [string, string]> = {
    lo2_nhay: ["27 giải (00–99)", "1đ = 27k ăn 99k/nháy"],
    de2: ["2 số cuối G.ĐB", "100 số (00–99) · 1k ăn 95k"],
    de3: ["3 số cuối G.ĐB", "1.000 số (000–999) · 1k ăn 900k"],
    de_dan: ["Dàn Đề 8–20 số", "Trúng 2 số cuối G.ĐB ăn 95×"],
    xien: ["Xiên 2 & Xiên 3", "Xiên 2 ăn 17× · Xiên 3 ăn 65×"],
  };
  const actTarget: TargetKind = botDetail?.active_target || "lo2_nhay";
  const v2TargetPeers: any[] = (rt.target_top_peers && rt.target_top_peers[actTarget]) || [];
  const v2TargetPlaybooks: any[] = (rt.high_profit_playbooks && rt.high_profit_playbooks[actTarget]) || [];

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-head">
          <div>
            {loading || !botDetail ? (
              <h2 className="card-title">Đang tải hồ sơ AI Bot...</h2>
            ) : (
              <>
                <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 8 }}>
                  <h2 className="card-title" style={{ fontSize: 16 }}>
                    #{botDetail.profile.rank} {botDetail.profile.display_name}
                  </h2>
                  <span className="badge badge-red">{botDetail.profile.target_title}</span>
                  <span className={`badge ${botDetail.profile.ending_cb < 0 ? "badge-red" : "badge-blue"}`}>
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
            {botDetail && !loading && (
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  const nums = (botDetail.today?.picks || []).slice(0, 6).map((p: any) => p.number).join(", ");
                  onClose();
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
            <button type="button" className="btn btn-primary btn-sm" onClick={onClose}>
              Đóng ✕
            </button>
          </div>
        </div>

        <div className="modal-body">
          {loading || !botDetail ? (
            <div style={{ padding: 20, textAlign: "center", color: "#64748b" }}>
              Đang nạp dữ liệu đánh hôm nay, nhật ký ngày thắng &amp; lịch sử 15 kỳ...
            </div>
          ) : (
            <>
              {/* 5 SEPARATED TARGET WALLET TABS WITH DROUGHT STATUS */}
              <div className="bot-switcher" style={{ marginBottom: 12 }}>
                {TARGET_TABS.map(([tk, lbl]) => {
                  const ts = botDetail.targets_summary?.[tk];
                  const isActive = actTarget === tk;
                  const droughtTxt = !ts
                    ? ""
                    : ts.never_won_in_window
                    ? " · 0 thắng"
                    : ts.days_since_last_win === 0
                    ? " · ★ Vừa thắng"
                    : ` · ${ts.days_since_last_win}n chưa thắng`;
                  return (
                    <button
                      key={tk}
                      type="button"
                      className={`bot-tab ${isActive ? "active" : ""}`}
                      onClick={() => onSwitchTarget(botDetail.profile.agent_id, tk)}
                    >
                      <span>{lbl}</span>
                      {ts && (
                        <span className="tab-sub">
                          #{ts.rank} ({ts.cumulative_roi_pct >= 0 ? "+" : ""}
                          {ts.cumulative_roi_pct.toFixed(0)}%{droughtTxt})
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>

              {/* KPI SUMMARY FOR ACTIVE WALLET */}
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
                  <div className="kpi-label">Ngày thắng gần nhất &amp; Chưa thắng</div>
                  <div className="kpi-val" style={{ fontSize: 16 }}>
                    {wt.never_won_in_window
                      ? `Chưa thắng (${wt.window_total_days || 365}k)`
                      : wt.days_since_last_win === 0
                      ? "★ Vừa thắng (0 ngày)"
                      : `${wt.days_since_last_win} ngày chưa thắng`}
                  </div>
                  <div style={{ fontSize: 11.5, color: "#64748b" }}>
                    {wt.last_win_date ? `Gần nhất: ${wt.last_win_date}` : "Chưa có ngày thắng"} ·{" "}
                    <b>{wt.total_win_days || 0}</b> ngày thắng
                    {wt.best_win_pnl_cb > 0 ? ` · Đỉnh +${fmtShortCb(wt.best_win_pnl_cb)}` : ""}
                  </div>
                </div>
                <div className="kpi-box">
                  <div className="kpi-label">Tỷ lệ trúng 30d / Tổng</div>
                  <div className="kpi-val">
                    {botDetail.profile.hit_rate_30d_pct.toFixed(1)}% / {botDetail.profile.hit_rate_all_pct.toFixed(1)}%
                  </div>
                  <div style={{ fontSize: 11.5, color: "#64748b" }}>{botDetail.profile.baseline_note}</div>
                </div>
                {actTarget === "lo2_nhay" ? (
                  <div className="kpi-box">
                    <div className="kpi-label">Trọng tài v3 &amp; Sự kiện</div>
                    <div className="kpi-val">p = {botDetail.profile.paired_pvalue_all.toFixed(3)}</div>
                    <div style={{ fontSize: 11.5, color: "#64748b" }}>
                      w={botDetail.profile.v3_weight.toFixed(3)} · SK{" "}
                      {botDetail.profile.event_days_count > 0 ? `${botDetail.profile.event_hit_rate_pct.toFixed(1)}%` : "—"} (p=
                      {botDetail.profile.event_vs_normal_p.toFixed(2)})
                    </div>
                  </div>
                ) : (
                  <div className="kpi-box">
                    <div className="kpi-label">Phạm vi &amp; Max DD</div>
                    <div className="kpi-val">{scopeTitle[actTarget][0]}</div>
                    <div style={{ fontSize: 11.5, color: "#64748b" }}>
                      {scopeTitle[actTarget][1]} · DD {botDetail.profile.max_drawdown_pct.toFixed(1)}%
                    </div>
                  </div>
                )}
              </div>

              {/* PERSISTENT MULTI-DAY FRAME CARD (YouTube Frame Bots) */}
              {hasFrame && (
                <div className="event-item" style={{ marginBottom: 12, background: "#fffbeb", borderColor: "#fde68a" }}>
                  <b>Trạng thái Khung Nhiều Ngày (lưu trực tiếp trong SQLite `bot_runtime_state`):</b> Đang nuôi số{" "}
                  <span className="badge badge-red">{String(rt.frame.num).padStart(2, "0")}</span> —{" "}
                  <b>
                    Ngày {rt.frame.day}/{rt.frame.max_days}
                  </b>
                  {rt.frame.started_date ? ` (bắt đầu từ ${rt.frame.started_date})` : ""}.
                  {(rt.frame_history || []).length > 0 && (
                    <div style={{ fontSize: 11.5, color: "#78350f", marginTop: 4 }}>
                      Khung gần đây:{" "}
                      {rt.frame_history.slice(0, 4).map((fh: any, i: number) => (
                        <span key={i} style={{ marginRight: 8 }}>
                          {fh.num} ({fh.days_held}N · {fh.result === "HIT" ? "NỔ" : "HẾT KHUNG"})
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {/* CONTROLLED SELF-LEARNING MEMORY CARD (Bot #19 Meta-Adaptive v1 — UNCHANGED) */}
              {isMetaBot && (
                <div className="event-item" style={{ marginBottom: 12, background: "#f0fdf4", borderColor: "#bbf7d0" }}>
                  <div>
                    <b>Nhật ký Tự Học Có Kiểm Soát v1 (Meta-Bandit · đã quan sát {rt.days_observed || 0} kỳ):</b>
                  </div>
                  {(rt.top_learned_peers || []).length > 0 && (
                    <div style={{ marginTop: 4, fontSize: 12 }}>
                      <b>Nhóm Bot đang được ưu tiên trọng số:</b>{" "}
                      {rt.top_learned_peers.map((p: any, i: number) => (
                        <span key={i} className="badge badge-green" style={{ marginRight: 5 }}>
                          {p.display_name} ({p.ewma_hit_rate_pct}%)
                        </span>
                      ))}
                    </div>
                  )}
                  {(rt.recent_lessons || []).length > 0 && (
                    <div style={{ marginTop: 6, fontSize: 11.5, color: "#14532d" }}>
                      {rt.recent_lessons.slice(0, 3).map((l: any, i: number) => (
                        <div key={i}>• {l.lesson}</div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {/* SELF-LEARNING v2All PLAYBOOK CARD (Bot #20 — 5 Wallets × High-Profit Win-Days & Events) */}
              {isV2AllBot && (
                <div className="event-item" style={{ marginBottom: 12, background: "#eff6ff", borderColor: "#bfdbfe" }}>
                  <div>
                    <b>
                      Sổ Tay Tự Học v2All — Học Ngày Thắng Lãi Cao &amp; Sự Kiện ({botDetail.profile.target_short_name} · đã quan sát{" "}
                      {rt.days_observed || 0} kỳ):
                    </b>
                  </div>
                  {v2TargetPeers.length > 0 && (
                    <div style={{ marginTop: 5, fontSize: 12 }}>
                      <b>Top Bot đồng nghiệp có ngày thắng lãi cao ở mục {botDetail.profile.target_short_name}:</b>{" "}
                      {v2TargetPeers.map((p: any, i: number) => (
                        <span key={i} className="badge badge-blue" style={{ marginRight: 5, marginTop: 2 }}>
                          {p.display_name} ({p.big_wins} lãi lớn · +{fmtShortCb(p.total_win_pnl_cb)})
                        </span>
                      ))}
                    </div>
                  )}
                  {v2TargetPlaybooks.length > 0 && (
                    <div style={{ marginTop: 6, fontSize: 11.5, color: "#1e3a8a" }}>
                      <b>Sổ tay ngày thắng lãi lớn gần đây Bot v2All đã học ({botDetail.profile.target_short_name}):</b>
                      {v2TargetPlaybooks.slice(0, 4).map((pb: any, i: number) => (
                        <div key={i} style={{ marginTop: 3 }}>
                          • <b>{pb.draw_date}</b> — <b>{pb.display_name}</b> lãi{" "}
                          <span className="pos">+{fmtCb(pb.pnl_cb)}</span> (+{pb.roi_day_pct}%) · Trúng:{" "}
                          <b>{(pb.winning_picks || []).join(", ")}</b>
                          {(pb.events || []).length > 0 && (
                            <>
                              {" "}· Sự kiện: <span className="badge badge-amber">{pb.events.join(", ")}</span>
                            </>
                          )}
                          {pb.method_note && <div style={{ color: "#475569", paddingLeft: 10 }}>Lý do: {pb.method_note}</div>}
                        </div>
                      ))}
                    </div>
                  )}
                  {(rt.recent_lessons || []).length > 0 && (
                    <div style={{ marginTop: 6, fontSize: 11.5, color: "#1e40af", borderTop: "1px dashed #93c5fd", paddingTop: 5 }}>
                      <b>Bài học gần nhất (tất cả 5 ví):</b>
                      {rt.recent_lessons.slice(0, 3).map((l: any, i: number) => (
                        <div key={i}>• {l.lesson}</div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {/* Strategy & Scientific Note */}
              <div className="event-item" style={{ marginBottom: 12 }}>
                <div>
                  <b>Nguyên lý chiến thuật:</b> {botDetail.profile.description}
                </div>
                <div style={{ marginTop: 4, color: "#b45309" }}>
                  <b>Ghi chú khoa học / Rủi ro:</b> {botDetail.profile.weakness_note}
                </div>
              </div>

              {/* SECTION 1: TODAY'S EXACT BETS */}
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
                                      onClose();
                                      sendChat(`Kiểm tra số ${String(p.number).split("-")[0]} hôm nay`);
                                    }}
                                  >
                                    {p.number}
                                  </button>
                                </td>
                                <td className="text-right">
                                  <b>{fmtCb(p.alloc_cb)}</b>
                                  {actTarget === "lo2_nhay" && p.points > 0 && (
                                    <div style={{ fontSize: 11, color: "#64748b" }}>{p.points} điểm (27k/đ)</div>
                                  )}
                                </td>
                                <td className="text-right">{p.pct_of_nav.toFixed(2)}%</td>
                                <td className="text-right">{(p.prob_est * 100).toFixed(2)}%</td>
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

              {/* SECTION 2: PREDICTED 27-PRIZE BOARD */}
              {!botDetail.today.picks_hidden && botDetail.today.predicted_board && (
                <div className="card">
                  <div className="card-head">
                    <h3 className="card-title">
                      2. Bảng Kết Quả Dự Đoán 27 Giải của {botDetail.profile.display_name} ({botDetail.today.draw_date})
                    </h3>
                    <span className="badge badge-red">
                      {actTarget === "lo2_nhay"
                        ? "Ô viền đỏ = Số Lô 2 số Bot đánh"
                        : actTarget === "xien"
                        ? "Ô viền đỏ = Các số nằm trong vé Xiên 2/3"
                        : actTarget === "de3"
                        ? "Ô viền đỏ = G.ĐB (gạch chân 3 số cuối đánh 3 càng)"
                        : "Ô viền đỏ = G.ĐB (gạch chân 2 số cuối đánh Đề / Dàn Đề)"}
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
                        onClose();
                        sendChat(`Kiểm tra số ${num} hôm nay`);
                      }}
                    />
                  </div>
                </div>
              )}

              {/* SECTION 3: MARKED WINNING DAYS & TRIGGERING EVENTS ARCHIVE (FULL 365 DAYS) */}
              <div className="card">
                <div className="card-head">
                  <div>
                    <h3 className="card-title">
                      3. Nhật ký Ngày Thắng Đã Đánh Dấu &amp; Sự Kiện Tác Động — {botDetail.today.target_short_name} ({winArchive.length} ngày thắng)
                    </h3>
                    <div style={{ fontSize: 11.5, color: "#64748b", marginTop: 2 }}>
                      {wt.never_won_in_window
                        ? `Chưa có ngày thắng trong ${wt.window_total_days || 365} kỳ gần nhất.`
                        : `Ngày thắng gần nhất: ${wt.last_win_date} (cách ${wt.days_since_last_win} ngày chưa thắng · trung bình ${wt.avg_days_between_wins || "—"} ngày/lần thắng).`}
                    </div>
                  </div>
                  {wt.best_win_pnl_cb > 0 && (
                    <span className="badge badge-green">
                      Kỷ lục lãi: +{fmtCb(wt.best_win_pnl_cb)} ({wt.best_win_date})
                    </span>
                  )}
                </div>
                <div className="card-body" style={{ padding: winArchive.length > 0 ? 0 : 12, overflowX: "auto" }}>
                  {winEvBreakdown.length > 0 && (
                    <div style={{ padding: "8px 12px", borderBottom: "1px solid #e2e8f0", background: "#f8fafc", fontSize: 11.5 }}>
                      <b>Sự kiện đi kèm các ngày thắng:</b>{" "}
                      {winEvBreakdown.slice(0, 6).map((eb: any, i: number) => (
                        <span key={i} className="badge badge-amber" style={{ marginRight: 5 }} title={eb.title}>
                          {eb.event_code}: {eb.win_count} lần (+{fmtShortCb(eb.total_pnl_cb)})
                        </span>
                      ))}
                    </div>
                  )}
                  {winArchive.length === 0 ? (
                    <div style={{ fontSize: 12.5, color: "#64748b" }}>
                      Chưa ghi nhận ngày thắng nào ở ví {botDetail.today.target_short_name} trong cửa sổ {wt.window_total_days || 365} kỳ.
                    </div>
                  ) : (
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Ngày thắng &amp; Chờ</th>
                          <th>Số/vé trúng &amp; Bộ đã đánh</th>
                          <th>Cách soi / Lý do đánh hôm đó</th>
                          <th>Sự kiện EVT_* tác động</th>
                          <th className="text-right">Lãi ròng (cb)</th>
                        </tr>
                      </thead>
                      <tbody>
                        {winArchive.slice(0, 20).map((w: any, idx: number) => (
                          <tr key={`${w.draw_date}-${idx}`}>
                            <td className="num">
                              <b>{w.draw_date}</b>
                              <div style={{ fontSize: 11, color: "#64748b" }}>ĐB: {w.actual_gdb || "—"}</div>
                              <span className="badge badge-amber">Chờ {w.days_gap_before_win} ngày</span>
                            </td>
                            <td>
                              <div>
                                {(w.winning_picks || []).map((wp: string, i: number) => (
                                  <span key={i} className="hist-pill hit">
                                    {wp}
                                  </span>
                                ))}
                              </div>
                              {(w.all_picks || []).length > 1 && (
                                <div style={{ fontSize: 11, color: "#64748b", marginTop: 2 }}>
                                  Đã đánh: {(w.all_picks || []).slice(0, 10).join(", ")}
                                  {(w.all_picks || []).length > 10 ? "..." : ""}
                                </div>
                              )}
                            </td>
                            <td style={{ fontSize: 12, maxWidth: 260 }}>{w.reasoning_summary || "—"}</td>
                            <td style={{ maxWidth: 200 }}>
                              {(w.active_events || []).length === 0 ? (
                                <span className="badge badge-gray">Ngày thường</span>
                              ) : (
                                (w.active_events || []).slice(0, 4).map((ev: any, i: number) => (
                                  <div key={i} style={{ marginBottom: 2 }}>
                                    <span className="badge badge-amber" title={ev.detail || ev.title}>
                                      {ev.code}
                                    </span>
                                  </div>
                                ))
                              )}
                            </td>
                            <td className="text-right pos">
                              <b>+{fmtCb(w.net_pnl_cb)}</b>
                              <div style={{ fontSize: 11, color: "#15803d" }}>+{Number(w.roi_day_pct || 0).toFixed(0)}%</div>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                </div>
              </div>

              {/* SECTION 4: RECENT 15-DAY REAL SETTLED PERFORMANCE */}
              <div className="card" style={{ marginBottom: 0 }}>
                <div className="card-head">
                  <h3 className="card-title">
                    4. Thực chiến {botDetail.today.target_short_name} gần đây ({botDetail.recent_history.length} kỳ đã xổ gần nhất)
                  </h3>
                  <span className="badge badge-green">
                    {actTarget === "lo2_nhay"
                      ? "Xanh = Trúng nháy · Xám = Trượt"
                      : actTarget === "xien"
                      ? "Xanh = Nổ đủ Xiên · Xám = Trượt"
                      : "Xanh = Trúng G.ĐB · Xám = Trượt"}
                  </span>
                </div>
                <div className="card-body" style={{ padding: 0, overflowX: "auto" }}>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Ngày quay</th>
                        <th>Các số / vé {botDetail.today.target_short_name} đã đánh &amp; Kết quả</th>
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
                              <span style={{ color: "#64748b", fontSize: 12 }}>—</span>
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
  );
}
