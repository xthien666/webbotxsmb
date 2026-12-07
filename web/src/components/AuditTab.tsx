import React from "react";

interface AuditTabProps {
  commitList: any[];
  verifyMsg: Record<string, string>;
  onVerifySha: (drawDate: string) => void;
  cageMonitor: any;
  pipelineStatus: any;
  pipeBusy: boolean;
  onRunAutoCommit: () => void;
  onRunAutoSettle: () => void;
}

export function AuditTab({
  commitList,
  verifyMsg,
  onVerifySha,
  cageMonitor,
  pipelineStatus,
  pipeBusy,
  onRunAutoCommit,
  onRunAutoSettle,
}: AuditTabProps) {
  return (
    <>
      <section className="card">
        <div className="card-head">
          <h2 className="card-title">Tự Động Hóa Hàng Ngày (Zero-Touch Pipeline · 17:00 Commit / 18:35 Settle)</h2>
          <div style={{ display: "flex", gap: 6 }}>
            <button className="btn btn-sm" disabled={pipeBusy} onClick={onRunAutoCommit}>
              {pipeBusy ? "Đang chạy..." : "Chạy Auto-Commit"}
            </button>
            <button className="btn btn-primary btn-sm" disabled={pipeBusy} onClick={onRunAutoSettle}>
              {pipeBusy ? "Đang chạy..." : "Chạy Auto-Settle"}
            </button>
          </div>
        </div>
        <div className="card-body">
          <div className="kpi-grid">
            <div className="kpi-box">
              <div className="kpi-label">Lịch tự động (UTC+7)</div>
              <div className="kpi-val" style={{ fontSize: 13 }}>
                {pipelineStatus?.schedule_hint || "17:00 Commit · 18:35 Settle"}
              </div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Kỳ đã chấm gần nhất</div>
              <div className="kpi-val" style={{ fontSize: 14 }}>
                {pipelineStatus?.latest_settled_date || "—"}
              </div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Kỳ đang khóa SHA-256</div>
              <div className="kpi-val" style={{ fontSize: 14 }}>
                {pipelineStatus?.latest_commitment
                  ? `${pipelineStatus.latest_commitment.draw_date} (${pipelineStatus.latest_commitment.status})`
                  : "—"}
              </div>
            </div>
            <div className="kpi-box">
              <div className="kpi-label">Trạng thái khung / Tự học (SQLite)</div>
              <div className="kpi-val" style={{ fontSize: 14 }}>
                {pipelineStatus?.active_runtime_states ?? 0} bot lưu trạng thái
              </div>
            </div>
          </div>

          <div className="event-item" style={{ marginBottom: 10 }}>
            <div>
              <b>Cài lịch Windows Task Scheduler (1 lần):</b>{" "}
              <code className="mono">{pipelineStatus?.windows_install_cmd || "powershell -ExecutionPolicy Bypass -File scripts\\install_windows_scheduler.ps1"}</code>
            </div>
            <div style={{ marginTop: 4 }}>
              <b>Hoặc chạy tiến trình nền UTC+7:</b>{" "}
              <code className="mono">{pipelineStatus?.daemon_cmd || "python -m src.cli arena-auto-daemon"}</code>
            </div>
          </div>

          {(pipelineStatus?.runs || []).length > 0 && (
            <table className="data-table">
              <thead>
                <tr>
                  <th>Thời điểm</th>
                  <th>Tác vụ</th>
                  <th>Ngày quay</th>
                  <th>Trạng thái</th>
                </tr>
              </thead>
              <tbody>
                {pipelineStatus.runs.slice(0, 8).map((r: any) => (
                  <tr key={r.id}>
                    <td className="num">{r.run_at}</td>
                    <td>
                      <b>{r.job_name}</b>
                    </td>
                    <td className="num">{r.draw_date || "—"}</td>
                    <td>
                      <span
                        className={`badge ${
                          r.status === "SUCCESS"
                            ? "badge-green"
                            : String(r.status).startsWith("SKIPPED")
                            ? "badge-gray"
                            : "badge-amber"
                        }`}
                      >
                        {r.status}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </section>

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
                    <button className="btn btn-sm" onClick={() => onVerifySha(c.draw_date)}>
                      Verify SHA-256
                    </button>
                    {verifyMsg[c.draw_date] && (
                      <div style={{ fontSize: 11, marginTop: 3, color: "#15803d" }}>{verifyMsg[c.draw_date]}</div>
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
  );
}
