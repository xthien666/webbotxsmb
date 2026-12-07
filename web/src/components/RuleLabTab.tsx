import React from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fmtCb, fmtPct } from "../api";

interface RuleLabTabProps {
  labFields: any[];
  nlText: string;
  setNlText: (s: string) => void;
  ruleSpec: any;
  setRuleSpec: (r: any) => void;
  btResult: any;
  btBusy: boolean;
  onTranslateRule: () => void;
  onRunBacktest: () => void;
}

export default function RuleLabTab({
  labFields,
  nlText,
  setNlText,
  ruleSpec,
  setRuleSpec,
  btResult,
  btBusy,
  onTranslateRule,
  onRunBacktest,
}: RuleLabTabProps) {
  return (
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
          <button className="btn" disabled={btBusy} onClick={onTranslateRule}>
            Dịch sang Luật
          </button>
          <button className="btn btn-primary" disabled={btBusy} onClick={onRunBacktest}>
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
                <div className={`kpi-val ${btResult.net_roi >= 0 ? "pos" : "neg"}`}>{fmtPct(btResult.net_roi, true)}</div>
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
              {fmtPct(btResult.baseline_ev_fraction, true)}, Lift thực nghiệm: ×{btResult.observed_lift.toFixed(3)})
            </div>

            <div style={{ height: 260 }}>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={btResult.equity_curve || []}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="draw_date" tick={{ fontSize: 11 }} minTickGap={25} />
                  <YAxis tick={{ fontSize: 11 }} tickFormatter={(v) => `${(Number(v) / 1_000_000).toFixed(1)}M`} />
                  <Tooltip formatter={(val: any) => fmtCb(Number(val))} />
                  <Line type="monotone" dataKey="nav_cb" name="Vốn mô phỏng (cb)" stroke="#c81e1e" strokeWidth={2} dot={false} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </>
        )}
      </div>
    </section>
  );
}
