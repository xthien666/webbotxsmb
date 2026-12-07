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
import { apiGet, fmtCb, fmtPct, fmtShortCb } from "../api";
import {
  BotGroupFilter,
  LINE_COLORS,
  TARGET_TABS,
  TargetKind,
  filterBotsByGroup,
} from "../types";
import { SimpleMarkdown } from "./SimpleMarkdown";

interface LeaderboardTabProps {
  commentary: any;
  leaderboard: any;
  equityData: any;
  lbTarget: TargetKind;
  onTargetChange: (t: TargetKind) => void;
  botGroupFilter: BotGroupFilter;
  setBotGroupFilter: (g: BotGroupFilter) => void;
  totalBotsCount: number;
  openBotDetail: (agentId: string, target?: TargetKind) => void;
}

const TARGET_LABEL_MAP: Record<string, string> = {
  lo2_nhay: "Lô 2 số",
  de2: "Đề 2 số",
  de3: "3 càng",
  de_dan: "Dàn Đề",
  xien: "Xiên 2/3",
};

export default function LeaderboardTab({
  commentary,
  leaderboard,
  equityData,
  lbTarget,
  onTargetChange,
  botGroupFilter,
  setBotGroupFilter,
  totalBotsCount,
  openBotDetail,
}: LeaderboardTabProps) {
  const filteredAgents = filterBotsByGroup(leaderboard?.agents || [], botGroupFilter);
  const topChartAgents = filteredAgents.slice(0, 7);

  // Cross-bot searchable Win-Day & Event Journal state
  const [winTarget, setWinTarget] = useState<string>(lbTarget);
  const [winAgentId, setWinAgentId] = useState<string>("");
  const [winEventCode, setWinEventCode] = useState<string>("");
  const [onlyBigWins, setOnlyBigWins] = useState<boolean>(false);
  const [winData, setWinData] = useState<any>(null);
  const [winLoading, setWinLoading] = useState<boolean>(false);

  useEffect(() => {
    setWinTarget(lbTarget);
  }, [lbTarget]);

  useEffect(() => {
    let active = true;
    async function loadWinDays() {
      setWinLoading(true);
      try {
        const params = new URLSearchParams({ target: winTarget, limit: "50" });
        if (winAgentId) params.set("agent_id", winAgentId);
        if (winEventCode) params.set("event_code", winEventCode);
        if (onlyBigWins) params.set("only_big_wins", "true");
        const resp = await apiGet<any>(`/api/v1/arena/win-days?${params.toString()}`);
        if (active) setWinData(resp);
      } catch (e) {
        console.error(e);
      } finally {
        if (active) setWinLoading(false);
      }
    }
    loadWinDays();
    return () => {
      active = false;
    };
  }, [winTarget, winAgentId, winEventCode, onlyBigWins]);

  const subRuleByTarget = (a: any): string => {
    if (lbTarget === "lo2_nhay") return a.sizing_rule;
    if (lbTarget === "de2") return "Đề 2 số: từ 100k cb (tự vay âm & tăng gỡ · 1k ăn 95k)";
    if (lbTarget === "de3") return "3 càng Đề: từ 50k cb (tự vay âm & tăng gỡ · 1k ăn 900k)";
    if (lbTarget === "de_dan") return "Dàn Đề 8–20 số: ~240k cb chia đều (1k/số ăn 95k · tự vay âm)";
    return "Xiên 2 (1 ăn 17) & Xiên 3 (1 ăn 65): ~160k cb (tự vay âm & gỡ)";
  };

  const actionLinkByTarget: Record<TargetKind, string> = {
    lo2_nhay: "Xem đánh Lô →",
    de2: "Xem đánh Đề →",
    de3: "Xem đánh 3 càng →",
    de_dan: "Xem Dàn Đề →",
    xien: "Xem vé Xiên →",
  };

  return (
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
            <h2 className="card-title">Bảng Xếp Hạng {totalBotsCount} AI Bot — Vốn khởi điểm 10.000.000 cb / ví</h2>
            <div style={{ fontSize: 11.5, color: "#64748b", marginTop: 2 }}>
              Bấm vào bất kỳ Bot AI nào bên dưới để xem <b>hôm nay đánh gì</b>, <b>nhật ký ngày thắng &amp; sự kiện tác động</b>, và lịch sử 15 kỳ.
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
                className={`btn btn-sm ${lbTarget === k ? "btn-primary" : ""}`}
                onClick={() => onTargetChange(k)}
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
                <th>Ngày thắng &amp; Chưa thắng</th>
                <th className="text-right">Trúng 30d / Tổng</th>
                <th>Trọng tài v3</th>
              </tr>
            </thead>
            <tbody>
              {filteredAgents.map((a: any) => (
                <tr key={a.agent_id} className="clickable-row" onClick={() => openBotDetail(a.agent_id, lbTarget)}>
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
                    {String(a.agent_id || "").startsWith("bot_yt_") && <span className="badge badge-blue">YT RAG</span>}
                    {a.agent_id === "bot_meta_adaptive" && <span className="badge badge-green">Tự Học v1</span>}
                    {a.agent_id === "bot_meta_v2all" && <span className="badge badge-red">v2All 5 Ví</span>}
                    <div style={{ fontSize: 11, color: "#64748b" }}>
                      {subRuleByTarget(a)} ·{" "}
                      <span style={{ color: "#1d4ed8", fontWeight: 600 }}>{actionLinkByTarget[lbTarget]}</span>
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
                    <div style={{ fontSize: 11, color: "#64748b" }}>DD {fmtPct(a.max_drawdown)}</div>
                  </td>
                  <td>
                    {a.never_won_in_window ? (
                      <span className="badge badge-gray">Chưa thắng ({a.window_total_days || 365}k)</span>
                    ) : a.days_since_last_win === 0 && a.last_win_date ? (
                      <span className="badge badge-green">★ {a.last_win_date} (0 ngày)</span>
                    ) : (
                      <>
                        <span className="badge badge-amber">{a.days_since_last_win} ngày chưa thắng</span>
                        <div style={{ fontSize: 11, color: "#475569", marginTop: 2 }}>
                          Gần nhất: <b>{a.last_win_date || "—"}</b>
                        </div>
                      </>
                    )}
                    <div style={{ fontSize: 11, color: "#64748b", marginTop: 1 }}>
                      {a.total_win_days || 0} ngày thắng
                      {a.best_win_pnl_cb > 0 ? ` · Đỉnh +${fmtShortCb(a.best_win_pnl_cb)}` : ""}
                    </div>
                  </td>
                  <td className="text-right">
                    {(a.hit_rate_30d * 100).toFixed(1)}% / {(a.hit_rate_all * 100).toFixed(1)}%
                    {lbTarget === "lo2_nhay" && (
                      <div style={{ fontSize: 11, color: "#64748b" }}>
                        SK: {a.event_days_count > 0 ? `${(a.event_hit_rate * 100).toFixed(1)}%` : "—"} (p=
                        {a.event_vs_normal_p.toFixed(2)})
                      </div>
                    )}
                  </td>
                  <td>
                    <span className={`badge ${a.ending_cb < 0 ? "badge-red" : "badge-gray"}`}>{a.referee_label}</span>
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
              <YAxis tick={{ fontSize: 11 }} tickFormatter={(v) => `${(Number(v) / 1_000_000).toFixed(1)}M`} />
              <Tooltip formatter={(val: any) => fmtCb(Number(val))} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              {topChartAgents.map((a: any, i: number) => (
                <Line
                  key={a.agent_id}
                  type="monotone"
                  dataKey={a.agent_id}
                  name={a.display_name}
                  stroke={LINE_COLORS[i % LINE_COLORS.length]}
                  strokeWidth={
                    a.agent_id === "bot_meta_v2all" ||
                    a.agent_id === "bot_meta_adaptive" ||
                    a.agent_id === "bot_e0_random"
                      ? 2.2
                      : 1.5
                  }
                  dot={false}
                  isAnimationActive={false}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
      </section>

      {/* CROSS-BOT SEARCHABLE WIN-DAY & EVENT JOURNAL */}
      <section className="card">
        <div className="card-head">
          <div>
            <h2 className="card-title">
              Tra Cứu Ngày Thắng &amp; Sự Kiện Tác Động (365 kỳ · {TARGET_LABEL_MAP[winTarget] || "Tất cả 5 ví"})
            </h2>
            <div style={{ fontSize: 11.5, color: "#64748b", marginTop: 2 }}>
              Đánh dấu mọi ngày thắng của 20 Bot — tra cứu số đã dự đoán, cách soi cầu hôm đó, số ngày chờ trước khi thắng &amp; sự kiện <code>EVT_*</code> kích hoạt.
            </div>
          </div>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 6, alignItems: "center" }}>
            <select
              className="select"
              value={winTarget}
              onChange={(e) => setWinTarget(e.target.value)}
            >
              <option value="all">Tất cả 5 ví</option>
              {TARGET_TABS.map(([k, lbl]) => (
                <option key={k} value={k}>
                  {lbl}
                </option>
              ))}
            </select>
            <select
              className="select"
              value={winAgentId}
              onChange={(e) => setWinAgentId(e.target.value)}
            >
              <option value="">Tất cả {totalBotsCount} Bot</option>
              {(leaderboard?.agents || []).map((ag: any) => (
                <option key={ag.agent_id} value={ag.agent_id}>
                  {ag.display_name}
                </option>
              ))}
            </select>
            <label style={{ fontSize: 12, display: "flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={onlyBigWins}
                onChange={(e) => setOnlyBigWins(e.target.checked)}
              />
              Chỉ ngày lãi lớn
            </label>
          </div>
        </div>
        <div className="card-body">
          {/* Event breakdown filter pills */}
          {(winData?.event_win_breakdown || []).length > 0 && (
            <div style={{ marginBottom: 10 }}>
              <div style={{ fontSize: 11.5, color: "#475569", marginBottom: 4 }}>
                <b>Sự kiện xuất hiện nhiều nhất trong các ngày thắng</b> (bấm để lọc — lưu ý: tần suất cao có thể do sự kiện đó vốn hay xuất hiện):
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
                <button
                  type="button"
                  className={`btn btn-sm ${winEventCode === "" ? "btn-primary" : ""}`}
                  onClick={() => setWinEventCode("")}
                >
                  Tất cả sự kiện
                </button>
                {(winData.event_win_breakdown || []).slice(0, 8).map((eb: any) => (
                  <button
                    key={eb.event_code}
                    type="button"
                    className={`btn btn-sm ${winEventCode === eb.event_code ? "btn-primary" : ""}`}
                    onClick={() =>
                      setWinEventCode(winEventCode === eb.event_code ? "" : eb.event_code)
                    }
                    title={`${eb.title} — Tổng lãi: +${fmtCb(eb.total_pnl_cb)}`}
                  >
                    {eb.event_code} ({eb.win_count} thắng · {eb.big_win_count} lãi lớn)
                  </button>
                ))}
              </div>
            </div>
          )}

          {winLoading ? (
            <div style={{ padding: 14, color: "#64748b", fontSize: 13 }}>Đang tải nhật ký ngày thắng...</div>
          ) : (winData?.win_days || []).length === 0 ? (
            <div style={{ padding: 14, color: "#64748b", fontSize: 13 }}>
              Không tìm thấy ngày thắng nào khớp bộ lọc hiện tại.
            </div>
          ) : (
            <div style={{ overflowX: "auto" }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Ngày thắng &amp; Chờ</th>
                    <th>AI Bot &amp; Ví</th>
                    <th>Trúng / Dự đoán hôm đó</th>
                    <th>Cách đánh / Lý do dự đoán</th>
                    <th>Sự kiện EVT_* tác động</th>
                    <th className="text-right">Lãi ròng (cb)</th>
                  </tr>
                </thead>
                <tbody>
                  {(winData.win_days || []).map((w: any, idx: number) => (
                    <tr
                      key={`${w.draw_date}-${w.agent_id}-${w.target_kind}-${idx}`}
                      className="clickable-row"
                      onClick={() => openBotDetail(w.agent_id, w.target_kind as TargetKind)}
                    >
                      <td className="num">
                        <b>{w.draw_date}</b>
                        <div style={{ fontSize: 11, color: "#64748b" }}>ĐB: {w.actual_gdb || "—"}</div>
                        <span className="badge badge-amber">Chờ {w.days_gap_before_win} ngày</span>
                      </td>
                      <td>
                        <div style={{ fontWeight: 700 }}>{w.display_name || w.agent_id}</div>
                        <span className={`badge ${w.is_big_win ? "badge-red" : "badge-blue"}`}>
                          {TARGET_LABEL_MAP[w.target_kind] || w.target_kind}
                          {w.is_big_win ? " · Lãi lớn" : ""}
                        </span>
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
                            Bộ đánh: {(w.all_picks || []).slice(0, 10).join(", ")}
                            {(w.all_picks || []).length > 10 ? "..." : ""}
                          </div>
                        )}
                      </td>
                      <td style={{ fontSize: 12, maxWidth: 260 }}>{w.reasoning_summary || "—"}</td>
                      <td style={{ maxWidth: 220 }}>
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
                        <div style={{ fontSize: 10.5, color: "#64748b" }}>Đặt {fmtShortCb(w.stake_cb)}</div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </section>
    </>
  );
}
