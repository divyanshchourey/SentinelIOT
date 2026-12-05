import { useEffect, useState } from "react";
import { api } from "./api";

type ReportsProps = {
  role: string;
};

type Incident = {
  id: string;
  title: string;
  severity: string;
  status: string;
  device_id?: string;
  created_at: string;
};

type ReportFormat = "pdf" | "md" | "ml-csv" | "security-csv" | "assessment-pdf";

const buttonStyle = {
  background: "#17263c",
  color: "#dbeafe",
  border: "1px solid #334155",
  borderRadius: "8px",
  padding: "10px 16px",
  cursor: "pointer",
};

const disabledButtonStyle = {
  ...buttonStyle,
  opacity: 0.5,
  cursor: "not-allowed",
};

const primaryButtonStyle = {
  ...buttonStyle,
  background: "#2563eb",
  border: "1px solid #3b82f6",
  color: "#ffffff",
};

function saveReport(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");

  anchor.href = url;
  anchor.download = filename;

  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();

  window.setTimeout(() => {
    URL.revokeObjectURL(url);
  }, 1000);
}

export function Reports({ role }: ReportsProps) {
  const [startDate, setStartDate] = useState("");
  const [endDate, setEndDate] = useState("");

  const [incidentSeverity, setIncidentSeverity] = useState("");
  const [incidentStatus, setIncidentStatus] = useState("");
  const [predictedClass, setPredictedClass] = useState("");
  const [modelAgreement, setModelAgreement] = useState("");
  const [alertType, setAlertType] = useState("");
  const [alertSeverity, setAlertSeverity] = useState("");
  const [alertIncidentId, setAlertIncidentId] = useState("");
  const [incidents, setIncidents] = useState<Incident[]>([]);
  const [selectedIncident, setSelectedIncident] = useState("");

  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState("");
  const [refreshKey, setRefreshKey] = useState(0);

  const [downloading, setDownloading] =
    useState<ReportFormat | null>(null);

  const [success, setSuccess] = useState("");
  const [error, setError] = useState("");

  const canExportRestricted =
    role === "admin" || role === "analyst";

  const invalidRange = Boolean(
    startDate && endDate && startDate > endDate
  );

  const invalidIncidentId = alertIncidentId !== "" &&
    !/^[A-Za-z0-9_-]{1,100}$/.test(alertIncidentId);
  const invalidDates = invalidRange || endDate === "9999-12-31";
  const dateParams = () => {
    const params = new URLSearchParams();
    if (startDate) params.set("start_date", startDate);
    if (endDate) params.set("end_date", endDate);
    return params;
  };
  const incidentParams = dateParams();
  if (incidentSeverity) incidentParams.set("severity", incidentSeverity);
  if (incidentStatus) incidentParams.set("status", incidentStatus);
  const incidentQuery = incidentParams.toString();
  const [loadedQuery, setLoadedQuery] = useState<string | null>(null);

  // ===================================================
  // LOAD INCIDENTS
  // ===================================================

  useEffect(() => {
    const controller = new AbortController();

    if (invalidDates) {
      setIncidents([]);
      setLoadedQuery(null);
      setLoading(false);
      setLoadError("");
      return () => controller.abort();
    }
    async function loadIncidents() {
      setLoading(true);
      setLoadError("");

      try {
        const data = await api("/incidents" + (incidentQuery ? `?${incidentQuery}` : ""), {
          signal: controller.signal,
        });

        if (!Array.isArray(data)) {
          throw new Error("Invalid incident response");
        }

        if (!controller.signal.aborted) {
          setIncidents(data);
          setLoadedQuery(incidentQuery);
          setSelectedIncident((id) => data.some((row: Incident) => row.id === id) ? id : "");
        }
      } catch (err) {
        if (!controller.signal.aborted) {
          setLoadError(
            err instanceof Error
              ? err.message
              : "Failed to load incidents"
          );
        }
      } finally {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      }
    }

    loadIncidents();

    return () => controller.abort();
  }, [refreshKey, incidentQuery, invalidDates]);

  // ===================================================
  // INCIDENT DATE FILTERING
  // ===================================================

  const filteredIncidents = invalidDates || loadedQuery !== incidentQuery || loadError ? [] : incidents;

  const selected = filteredIncidents.find(
    (incident) => incident.id === selectedIncident
  );

  // ===================================================
  // INCIDENT PDF AND MARKDOWN DOWNLOAD
  // ===================================================

  async function downloadReport(format: "pdf" | "md") {
    if (!selected || downloading || invalidDates || loading || loadError) {
      return;
    }

    if (format === "pdf" && !canExportRestricted) {
      setError("Your role cannot export PDF reports.");
      return;
    }

    setDownloading(format);
    setError("");
    setSuccess("");

    try {
      const id = encodeURIComponent(selected.id);

      const endpoint =
        format === "pdf"
          ? `/incidents/${id}/report/pdf`
          : `/incidents/${id}/report`;

      const response: Response = await api(
        endpoint,
        { raw: true }
      );

      const blob = await response.blob();

      if (blob.size === 0) {
        throw new Error("The generated report is empty.");
      }

      if (
        format === "pdf" &&
        !blob.type.startsWith("application/pdf")
      ) {
        throw new Error("Invalid PDF response received.");
      }

      const safeId = selected.id
        .replace(/[^a-zA-Z0-9_-]/g, "_")
        .slice(0, 100);

      const filename = `incident-${safeId}.${format}`;

      saveReport(blob, filename);

      setSuccess(`Download initiated: ${filename}`);

    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Report download failed."
      );
    } finally {
      setDownloading(null);
    }
  }

  // ===================================================
  // ML PREDICTION CSV DOWNLOAD
  // ===================================================

  async function downloadMLCSV() {
    if (downloading || invalidDates) {
      return;
    }

    if (!canExportRestricted) {
      setError(
        "Your role cannot export ML prediction reports."
      );
      return;
    }

    setDownloading("ml-csv");
    setError("");
    setSuccess("");

    try {
      const params = new URLSearchParams();

      if (startDate) {
        params.set("start_date", startDate);
      }

      if (endDate) {
        params.set("end_date", endDate);
      }

      if (predictedClass) params.set("predicted_class", predictedClass);
      if (modelAgreement) params.set("model_agreement", modelAgreement);

      const query = params.toString();

      const endpoint =
        "/reports/ml-predictions/csv" +
        (query ? `?${query}` : "");

      const response: Response = await api(
        endpoint,
        { raw: true }
      );

      const blob = await response.blob();

      if (blob.size === 0) {
        throw new Error("The generated CSV is empty.");
      }

      if (!blob.type.startsWith("text/csv")) {
        throw new Error("Invalid CSV response received.");
      }

      const timestamp = new Date()
        .toISOString()
        .slice(0, 19)
        .replace(/[-:]/g, "")
        .replace("T", "_");

      const filename =
        `sentinelot-ml-predictions-${timestamp}.csv`;

      saveReport(blob, filename);

      setSuccess(`Download initiated: ${filename}`);

    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "ML CSV download failed."
      );
    } finally {
      setDownloading(null);
    }
  }

  async function downloadSecurityCSV() {
    if (downloading || invalidDates || invalidIncidentId) {
      return;
    }

    if (!canExportRestricted) {
      setError(
        "Your role cannot export security alert reports."
      );
      return;
    }

    setDownloading("security-csv");
    setError("");
    setSuccess("");

    try {
      const params = new URLSearchParams();

      if (startDate) {
        params.set("start_date", startDate);
      }

      if (endDate) {
        params.set("end_date", endDate);
      }

      if (alertType) params.set("alert_type", alertType);
      if (alertSeverity) params.set("severity", alertSeverity);
      if (alertIncidentId) params.set("incident_id", alertIncidentId);

      const query = params.toString();

      const endpoint =
        "/reports/security-alerts/csv" +
        (query ? `?${query}` : "");

      const response: Response = await api(
        endpoint,
        { raw: true }
      );

      const blob = await response.blob();

      if (blob.size === 0) {
        throw new Error("The generated CSV is empty.");
      }

      if (!blob.type.startsWith("text/csv")) {
        throw new Error("Invalid CSV response received.");
      }

      const timestamp = new Date()
        .toISOString()
        .slice(0, 19)
        .replace(/[-:]/g, "")
        .replace("T", "_");

      const filename =
        `sentinelot-security-alerts-${timestamp}.csv`;

      saveReport(blob, filename);

      setSuccess(`Download initiated: ${filename}`);

    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Security alert CSV download failed."
      );
    } finally {
      setDownloading(null);
    }
  }

  // ===================================================
  // SECURITY ASSESSMENT PDF DOWNLOAD
  // ===================================================

  async function downloadAssessmentPDF() {
    if (downloading || !canExportRestricted) return;
    setDownloading("assessment-pdf");
    setError("");
    setSuccess("");
    try {
      const response: Response = await api("/reports/security-assessment/pdf", { raw: true });
      const blob = await response.blob();
      if (!blob.size || !blob.type.startsWith("application/pdf")) {
        throw new Error("Invalid or empty PDF response received.");
      }
      const timestamp = new Date().toISOString().slice(0, 19).replace(/[-:]/g, "").replace("T", "_");
      const filename = `sentinelot-security-assessment-${timestamp}.pdf`;
      saveReport(blob, filename);
      setSuccess(`Download initiated: ${filename}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Security assessment download failed.");
    } finally {
      setDownloading(null);
    }
  }

  const assessmentDisabled = !canExportRestricted || downloading !== null;

  const downloadDisabled =
    !selected ||
    loading ||
    Boolean(loadError) ||
    invalidDates ||
    downloading !== null;

  const csvDisabled =
    !canExportRestricted ||
    invalidDates ||
    downloading !== null;

  const filterStyle = { width: "100%", boxSizing: "border-box" as const, padding: "10px", background: "#0f172a", color: "#e2e8f0", border: "1px solid #334155", borderRadius: "8px" };
  function filterSelect(label: string, value: string, setter: (value: string) => void, options: string[], incident = false) {
    return <label style={{ display: "grid", gap: "6px", marginBottom: "12px" }}>
      {label}
      <select style={filterStyle} value={value} disabled={downloading !== null} onChange={(e) => {
        setter(e.target.value);
        if (incident) setSelectedIncident("");
        setSuccess(""); setError("");
      }}>
        <option value="">All</option>
        {options.map((option) => <option key={option} value={option}>{option}</option>)}
      </select>
    </label>;
  }

  // ===================================================
  // REPORTS DASHBOARD
  // ===================================================

  return (
    <div className="reports-page">

      <div className="reports-header">
        <div>
          <h2>Reports &amp; Exports</h2>
          <p>
            Generate and export SentinelOT security
            monitoring reports.
          </p>
        </div>

        <span className="reports-role">
          {role.toUpperCase()}
        </span>
      </div>

      <div className="reports-notice">
        <strong>Reporting information</strong>
        <p>
          ML predictions are experimental observations
          and must not be interpreted as confirmed attacks.
        </p>
      </div>

      {/* REPORT FILTERS */}

      <section className="reports-filter">
        <h3>Report Filters</h3>

        <div className="reports-filter-grid">
          <label>
            Start Date (UTC)
            <input
              type="date"
              value={startDate}
              max={endDate || undefined}
              disabled={downloading !== null}
              onChange={(e) => {
                setStartDate(e.target.value);
                setSelectedIncident("");
                setSuccess("");
                setError("");
              }}
            />
          </label>

          <label>
            End Date (UTC)
            <input
              type="date"
              value={endDate}
              min={startDate || undefined}
              disabled={downloading !== null}
              onChange={(e) => {
                setEndDate(e.target.value);
                setSelectedIncident("");
                setSuccess("");
                setError("");
              }}
            />
          </label>

          <button
            disabled={downloading !== null}
            style={
              downloading
                ? disabledButtonStyle
                : buttonStyle
            }
            onClick={() => {
              setStartDate("");
              setEndDate("");
              setIncidentSeverity("");
              setIncidentStatus("");
              setPredictedClass("");
              setModelAgreement("");
              setAlertType("");
              setAlertSeverity("");
              setAlertIncidentId("");
              setSelectedIncident("");
              setSuccess("");
              setError("");
            }}
          >
            Reset Filters
          </button>
        </div>

        <p style={{ fontSize: "13px" }}>
          Incident and CSV report filters use inclusive UTC calendar dates. Incident dates refer to creation time. The Security Assessment is all-time.
        </p>

        <p style={{ fontSize: "13px" }}>
          Leave both dates empty to include all available
          records, subject to export limits.
        </p>

        {endDate === "9999-12-31" && <p role="alert" style={{ color: "#f87171" }}>End date is outside the supported range.</p>}
        {invalidRange && (
          <p role="alert" style={{ color: "#f87171" }}>
            Start date must not exceed end date.
          </p>
        )}
      </section>

      {/* DOWNLOAD FEEDBACK */}

      {success && (
        <div
          role="status"
          style={{
            padding: "14px",
            borderRadius: "8px",
            background: "rgba(34,197,94,0.08)",
            border: "1px solid #166534",
            color: "#86efac",
            marginBottom: "16px",
          }}
        >
          {success}
        </div>
      )}

      {error && (
        <div
          role="alert"
          style={{
            padding: "14px",
            borderRadius: "8px",
            background: "rgba(239,68,68,0.08)",
            border: "1px solid #991b1b",
            color: "#fca5a5",
            marginBottom: "16px",
          }}
        >
          {error}
        </div>
      )}

      <div className="reports-grid">

        {/* INCIDENT REPORTS */}

        <section className="report-card">

          <div className="report-icon">
            {"\u{1F4CB}"}
          </div>

          <h3>Incident Reports</h3>

          <p>
            Incident details, investigation notes,
            evidence and resolution status.
          </p>
          {filterSelect("Incident severity", incidentSeverity, setIncidentSeverity, ["low", "medium", "high"], true)}
          {filterSelect("Incident status", incidentStatus, setIncidentStatus, ["open", "investigating", "resolved"], true)}

          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              gap: "12px",
              marginTop: "18px",
              marginBottom: "10px",
            }}
          >
            <strong>Select Incident</strong>

            <button
              style={
                loading || downloading
                  ? disabledButtonStyle
                  : buttonStyle
              }
              disabled={
                loading || downloading !== null
              }
              onClick={() =>
                setRefreshKey((value) => value + 1)
              }
            >
              Refresh
            </button>
          </div>

          {loadError && (
            <p
              role="alert"
              style={{ color: "#f87171" }}
            >
              {loadError}
            </p>
          )}

          <select
            aria-label="Select incident"
            value={selectedIncident}
            disabled={
              loading ||
              Boolean(loadError) ||
              invalidDates ||
              downloading !== null
            }
            onChange={(e) => {
              setSelectedIncident(e.target.value);
              setSuccess("");
              setError("");
            }}
            style={{
              width: "100%",
              padding: "12px",
              background: "#0f172a",
              color: "#e2e8f0",
              border: "1px solid #334155",
              borderRadius: "8px",
              marginBottom: "12px",
            }}
          >
            <option value="">
              {loading
                ? "Loading incidents..."
                  : filteredIncidents.length === 0 ? "No matching incidents" : "Choose an incident"}
            </option>

            {filteredIncidents.map((incident) => (
              <option
                key={incident.id}
                value={incident.id}
              >
                {incident.id} - {incident.title}
                {" ("}{incident.status}{")"}
              </option>
            ))}
          </select>

          {!loading && !loadError && (
            <p style={{ fontSize: "13px" }}>
              {filteredIncidents.length} incident(s)
              matching (maximum 200).
            </p>
          )}

          {selected && (
            <div
              style={{
                background: "#0f172a",
                border: "1px solid #334155",
                borderRadius: "8px",
                padding: "14px",
                marginBottom: "16px",
                lineHeight: "1.8",
                overflowWrap: "anywhere",
              }}
            >
              <div>
                <strong>Incident ID: </strong>
                {selected.id}
              </div>

              <div>
                <strong>Severity: </strong>
                {selected.severity.toUpperCase()}
              </div>

              <div>
                <strong>Status: </strong>
                {selected.status}
              </div>

              <div>
                <strong>Device: </strong>
                {selected.device_id || "Not available"}
              </div>

              <div>
                <strong>Created (UTC): </strong>
                {new Date(
                  selected.created_at
                ).toISOString()}
              </div>
            </div>
          )}

          {!canExportRestricted && (
            <p
              style={{
                color: "#fbbf24",
                fontSize: "13px",
              }}
            >
              PDF exports require administrator
              or analyst permissions.
            </p>
          )}

          <div
            className="report-card-footer"
            style={{ flexWrap: "wrap", gap: "10px" }}
          >
            <span className="report-format">
              PDF / Markdown
            </span>

            <div
              style={{
                display: "flex",
                flexWrap: "wrap",
                gap: "8px",
              }}
            >
              <button
                disabled={downloadDisabled}
                style={
                  downloadDisabled
                    ? disabledButtonStyle
                    : buttonStyle
                }
                onClick={() => downloadReport("md")}
              >
                {downloading === "md"
                  ? "Downloading..."
                  : "Markdown"}
              </button>

              <button
                disabled={
                  downloadDisabled || !canExportRestricted
                }
                onClick={() => downloadReport("pdf")}
                style={
                  downloadDisabled || !canExportRestricted
                    ? disabledButtonStyle
                    : primaryButtonStyle
                }
              >
                {downloading === "pdf"
                  ? "Generating..."
                  : "Download PDF"}
              </button>
            </div>
          </div>
        </section>

        {/* ML PREDICTION REPORTS */}

        <section className="report-card">

          <div className="report-icon">
            {"\u{1F9E0}"}
          </div>

          <h3>ML Prediction Reports</h3>

          <p>
            Export predicted classes, confidence scores,
            anomaly scores, model agreement and SHAP
            explanations.
          </p>
          {filterSelect("Predicted class", predictedClass, setPredictedClass, ["Benign", "DDoS", "DoS", "Mirai", "Reconnaissance", "Spoofing", "Web-based", "BruteForce"])}
          {filterSelect("Model agreement", modelAgreement, setModelAgreement, ["Both suspicious", "XGBoost only", "Isolation Forest only", "Both benign"])}

          <div
            style={{
              background: "#0f172a",
              border: "1px solid #334155",
              borderRadius: "8px",
              padding: "14px",
              marginTop: "18px",
              marginBottom: "16px",
              lineHeight: "1.8",
              overflowWrap: "anywhere",
            }}
          >
            <div>
              <strong>Data source: </strong>
              PostgreSQL
            </div>

            <div>
              <strong>Export format: </strong>
              CSV (18 columns)
            </div>

            <div>
              <strong>Maximum records: </strong>
              50,000
            </div>

            <div>
              <strong>Start date: </strong>
              {startDate || "All dates"}
            </div>

            <div>
              <strong>End date: </strong>
              {endDate || "All dates"}
            </div>

            <div>
              <strong>Timezone: </strong>
              UTC
            </div>

            <div>
              <strong>Classification: </strong>
              <span style={{ color: "#fbbf24" }}>
                Experimental
              </span>
            </div>
          </div>

          {!canExportRestricted && (
            <p
              style={{
                color: "#fbbf24",
                fontSize: "13px",
              }}
            >
              CSV exports require administrator
              or analyst permissions.
            </p>
          )}

          <div
            className="report-card-footer"
            style={{ flexWrap: "wrap", gap: "10px" }}
          >
            <span className="report-format">
              CSV
            </span>

            <button
              disabled={csvDisabled}
              style={
                csvDisabled
                  ? disabledButtonStyle
                  : primaryButtonStyle
              }
              onClick={downloadMLCSV}
            >
              {downloading === "ml-csv"
                ? "Generating CSV..."
                : "Download CSV"}
            </button>
          </div>

        </section>

        {/* SECURITY ALERT REPORTS */}

        <section className="report-card">

          <div className="report-icon">
            {"\u{1F6E1}\uFE0F"}
          </div>

          <h3>Security Alert Reports</h3>

          <p>
            Export general security alerts and independent
            brute-force detection evidence. Experimental ML
            predictions are excluded.
          </p>
          {filterSelect("Alert type", alertType, setAlertType, ["general", "bruteforce"])}
          {filterSelect("Alert severity", alertSeverity, setAlertSeverity, ["low", "medium", "high"])}
          <label style={{ display: "grid", gap: "6px", marginBottom: "12px" }}>
            Incident ID (optional)
            <input style={filterStyle} value={alertIncidentId} maxLength={100} disabled={downloading !== null} aria-invalid={invalidIncidentId} onChange={(e) => { setAlertIncidentId(e.target.value); setSuccess(""); setError(""); }} />
          </label>
          {invalidIncidentId && <p role="alert" style={{ color: "#f87171" }}>Use only letters, numbers, underscores and hyphens.</p>}

          <div
            style={{
              background: "#0f172a",
              border: "1px solid #334155",
              borderRadius: "8px",
              padding: "14px",
              marginTop: "18px",
              marginBottom: "16px",
              lineHeight: "1.8",
              overflowWrap: "anywhere",
            }}
          >
            <div>
              <strong>Data source: </strong>
              PostgreSQL
            </div>

            <div>
              <strong>Export format: </strong>
              CSV (18 columns)
            </div>

            <div>
              <strong>Maximum records: </strong>
              50,000 combined
            </div>

            <div>
              <strong>Start date: </strong>
              {startDate || "All dates"}
            </div>

            <div>
              <strong>End date: </strong>
              {endDate || "All dates"}
            </div>

            <div>
              <strong>Timezone: </strong>
              UTC
            </div>

            <div>
              <strong>Alert sources: </strong>
              General and brute-force
            </div>
          </div>

          {!canExportRestricted && (
            <p
              style={{
                color: "#fbbf24",
                fontSize: "13px",
              }}
            >
              CSV exports require administrator
              or analyst permissions.
            </p>
          )}

          <div
            className="report-card-footer"
            style={{ flexWrap: "wrap", gap: "10px" }}
          >
            <span className="report-format">
              CSV
            </span>

            <button
              disabled={csvDisabled || invalidIncidentId}
              style={
                csvDisabled || invalidIncidentId
                  ? disabledButtonStyle
                  : primaryButtonStyle
              }
              onClick={downloadSecurityCSV}
            >
              {downloading === "security-csv"
                ? "Generating CSV..."
                : "Download CSV"}
            </button>
          </div>

        </section>

        {/* SECURITY ASSESSMENT */}
        <section className="report-card">
          <div className="report-icon">{"\u{1F4CA}"}</div>
          <h3>Security Assessment</h3>
          <p>Consolidated overview of incidents, security alerts and experimental ML monitoring.</p>
          <div style={{ background: "#0f172a", border: "1px solid #334155", borderRadius: "8px", padding: "14px", marginTop: "18px", marginBottom: "16px", lineHeight: "1.8" }}>
            <div><strong>Data source: </strong>PostgreSQL</div>
            <div><strong>Scope: </strong>All stored records</div>
            <div><strong>Export format: </strong>PDF</div>
            <div><strong>Contents: </strong>Incident status, alert severity, ML classes and model agreement</div>
          </div>
          <p style={{ fontSize: "13px" }}>This all-time assessment is independent of the report filters above.</p>
          {!canExportRestricted && <p style={{ color: "#fbbf24", fontSize: "13px" }}>PDF exports require administrator or analyst permissions.</p>}
          <div className="report-card-footer" style={{ flexWrap: "wrap", gap: "10px" }}>
            <span className="report-format">PDF</span>
            <button disabled={assessmentDisabled} style={assessmentDisabled ? disabledButtonStyle : primaryButtonStyle} onClick={downloadAssessmentPDF}>
              {downloading === "assessment-pdf" ? "Generating PDF..." : "Download PDF"}
            </button>
          </div>
        </section>
      </div>

      {/* REPORT HISTORY */}

      <section className="reports-history">
        <h3>Report Generation History</h3>

        <p>
          Report generation history will become available
          after history integration. Administrators can
          currently verify PDF, ML CSV and security alert CSV report generation
          in the Audit log.
        </p>

        <table>
          <thead>
            <tr>
              <th>Report Type</th>
              <th>Generated By</th>
              <th>Timestamp</th>
              <th>Format</th>
              <th>Status</th>
            </tr>
          </thead>

          <tbody>
            <tr>
              <td colSpan={5}>
                Report history integration pending.
              </td>
            </tr>
          </tbody>
        </table>
      </section>

    </div>
  );
}
