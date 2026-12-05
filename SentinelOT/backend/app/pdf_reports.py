from io import BytesIO
from datetime import datetime, timezone
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import (
    getSampleStyleSheet,
    ParagraphStyle
)
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.units import mm

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable
)


# =====================================================
# SENTINELOT PDF THEME
# =====================================================

NAVY = colors.HexColor("#142D4E")
BLUE = colors.HexColor("#2563EB")
SLATE = colors.HexColor("#475569")
LIGHT = colors.HexColor("#F1F5F9")
BORDER = colors.HexColor("#CBD5E1")
DARK = colors.HexColor("#0F172A")


def safe_text(value):
    if value is None:
        return "Not available"

    return escape(str(value)).replace("\n", "<br/>")


def format_datetime(value):
    if value is None:
        return "Not available"

    if isinstance(value, datetime):
        return value.isoformat()

    return str(value)


# =====================================================
# DOCUMENT STYLES
# =====================================================

def create_styles():

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="SentinelBrand",
        fontName="Helvetica-Bold",
        fontSize=25,
        leading=30,
        textColor=NAVY,
        spaceAfter=5
    ))

    styles.add(ParagraphStyle(
        name="SentinelSubtitle",
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=SLATE,
        spaceAfter=12
    ))

    styles.add(ParagraphStyle(
        name="SentinelTitle",
        fontName="Helvetica-Bold",
        fontSize=19,
        leading=24,
        textColor=NAVY,
        spaceBefore=12,
        spaceAfter=14
    ))

    styles.add(ParagraphStyle(
        name="SentinelSection",
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=BLUE,
        spaceBefore=16,
        spaceAfter=9,
        keepWithNext=True
    ))

    styles.add(ParagraphStyle(
        name="SentinelBody",
        fontName="Helvetica",
        fontSize=10,
        leading=15,
        textColor=DARK,
        alignment=TA_LEFT,
        spaceAfter=8,
        splitLongWords=True
    ))

    styles.add(ParagraphStyle(
        name="SentinelSmall",
        fontName="Helvetica",
        fontSize=8,
        leading=12,
        textColor=SLATE,
        spaceAfter=5
    ))

    styles.add(ParagraphStyle(
        name="SentinelLabel",
        fontName="Helvetica-Bold",
        fontSize=9,
        leading=13,
        textColor=NAVY
    ))

    styles.add(ParagraphStyle(
        name="SentinelWarning",
        fontName="Helvetica",
        fontSize=9,
        leading=14,
        textColor=colors.HexColor("#92400E"),
        backColor=colors.HexColor("#FFF7ED"),
        borderPadding=10,
        spaceBefore=15,
        spaceAfter=10
    ))

    return styles


# =====================================================
# PAGE HEADER AND FOOTER
# =====================================================

def draw_page(canvas, doc):

    canvas.saveState()

    width, height = A4

    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)

    canvas.line(
        18 * mm,
        height - 15 * mm,
        width - 18 * mm,
        height - 15 * mm
    )

    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(SLATE)

    canvas.drawString(
        18 * mm,
        height - 11 * mm,
        "SentinelOT | Security Operations"
    )

    canvas.drawRightString(
        width - 18 * mm,
        height - 11 * mm,
        "CONFIDENTIAL"
    )

    canvas.line(
        18 * mm,
        17 * mm,
        width - 18 * mm,
        17 * mm
    )

    canvas.drawString(
        18 * mm,
        11 * mm,
        "SentinelOT - Internal Security Report"
    )

    canvas.drawRightString(
        width - 18 * mm,
        11 * mm,
        f"Page {doc.page}"
    )

    canvas.restoreState()


# =====================================================
# INFORMATION TABLE
# =====================================================

def information_table(rows, styles):

    data = []

    for label, value in rows:

        data.append([
            Paragraph(
                safe_text(label),
                styles["SentinelLabel"]
            ),
            Paragraph(
                safe_text(value),
                styles["SentinelBody"]
            )
        ])

    table = Table(
        data,
        colWidths=[42 * mm, 132 * mm],
        hAlign="LEFT"
    )

    table.setStyle(TableStyle([

        ("BACKGROUND", (0, 0), (0, -1), LIGHT),

        ("VALIGN", (0, 0), (-1, -1), "TOP"),

        ("GRID", (0, 0), (-1, -1),
         0.4, BORDER),

        ("LEFTPADDING", (0, 0), (-1, -1), 10),

        ("RIGHTPADDING", (0, 0), (-1, -1), 10),

        ("TOPPADDING", (0, 0), (-1, -1), 8),

        ("BOTTOMPADDING", (0, 0), (-1, -1), 8)

    ]))

    return table


# =====================================================
# INCIDENT PDF GENERATOR
# =====================================================

def generate_incident_pdf(
    incident,
    alerts,
    notes,
    audit_history,
    generated_by,
    bruteforce_alerts=None
):
    bruteforce_alerts = bruteforce_alerts or []

    buffer = BytesIO()

    styles = create_styles()

    generated_at = datetime.now(
        timezone.utc
    ).isoformat()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=23 * mm,
        bottomMargin=24 * mm,
        title="SentinelOT Incident Investigation Report",
        author="SentinelOT",
        subject="Security Incident Investigation"
    )

    story = []

    # -------------------------------------------------
    # REPORT HEADER
    # -------------------------------------------------

    story.append(Paragraph(
        "SentinelOT",
        styles["SentinelBrand"]
    ))

    story.append(Paragraph(
        "Operational Technology Security Monitoring",
        styles["SentinelSubtitle"]
    ))

    story.append(HRFlowable(
        width="100%",
        thickness=2,
        color=NAVY
    ))

    story.append(Paragraph(
        "Incident Investigation Report",
        styles["SentinelTitle"]
    ))

    story.append(Paragraph(
        f"Generated at: {safe_text(generated_at)}",
        styles["SentinelSmall"]
    ))

    story.append(Paragraph(
        f"Generated by: {safe_text(generated_by)}",
        styles["SentinelSmall"]
    ))

    story.append(Spacer(1, 8))

    # -------------------------------------------------
    # INCIDENT OVERVIEW
    # -------------------------------------------------

    story.append(Paragraph(
        "01. Incident Overview",
        styles["SentinelSection"]
    ))

    story.append(information_table([

        ("Incident ID", incident.id),

        ("Title", incident.title),

        ("Affected Device", incident.device_id),

        ("Severity", incident.severity),

        ("Status", incident.status),

        (
            "Assigned Analyst",
            incident.assignee or "Unassigned"
        ),

        (
            "Opened",
            format_datetime(incident.created_at)
        ),

        (
            "Resolved",
            format_datetime(incident.resolved_at)
            if incident.resolved_at
            else "Not resolved"
        )

    ], styles))

    # -------------------------------------------------
    # DETECTION EVIDENCE
    # -------------------------------------------------

    story.append(Paragraph(
        "02. Detection Evidence",
        styles["SentinelSection"]
    ))

    story.append(information_table([
        ("Total associated alerts", len(alerts) + len(bruteforce_alerts)),
        ("General alerts", len(alerts)),
        ("Brute-force alerts", len(bruteforce_alerts)),
    ], styles))

    if not alerts and not bruteforce_alerts:
        story.append(Paragraph(
            "No associated detection alerts recorded.",
            styles["SentinelBody"]
        ))

    for index, alert in enumerate(alerts, 1):
        story.append(Paragraph(
            f"<b>General Detection {index}</b>",
            styles["SentinelBody"]
        ))
        story.append(information_table([
            ("Event ID", alert.event_id),
            ("Timestamp", format_datetime(alert.ts)),
            ("Device", alert.device_id),
            ("Model", alert.model_name),
            ("Predicted class", alert.predicted_class),
            ("Score", alert.score),
            ("Severity", alert.severity),
        ], styles))
        story.append(Paragraph(
            "Explanation: " + safe_text(alert.explanation),
            styles["SentinelBody"]
        ))
        story.append(Spacer(1, 8))

    for index, alert in enumerate(bruteforce_alerts, 1):
        story.append(Paragraph(
            f"<b>Brute-Force Detection {index}</b>",
            styles["SentinelBody"]
        ))
        story.append(information_table([
            ("Event ID", alert.event_id),
            ("Timestamp", format_datetime(alert.ts)),
            ("Source IP", alert.source_ip),
            ("Destination IP", alert.destination_ip),
            ("Failed attempts", alert.failed_attempts),
            ("Detection threshold", alert.threshold),
            ("Window (seconds)", alert.window_seconds),
            ("Detector", alert.detector),
            ("Severity", alert.severity),
            ("Status", alert.status),
        ], styles))
        story.append(Spacer(1, 8))

    # -------------------------------------------------
    # INVESTIGATION NOTES
    # -------------------------------------------------

    story.append(Paragraph(
        "03. Investigation Notes",
        styles["SentinelSection"]
    ))

    if not notes:

        story.append(Paragraph(
            "No investigation notes recorded.",
            styles["SentinelBody"]
        ))

    for note in notes:

        story.append(Paragraph(
            f"<b>{safe_text(note.author)}</b>"
            f" | {safe_text(format_datetime(note.ts))}",
            styles["SentinelSmall"]
        ))

        story.append(Paragraph(
            safe_text(note.text),
            styles["SentinelBody"]
        ))

    # -------------------------------------------------
    # AUDIT HISTORY
    # -------------------------------------------------

    story.append(Paragraph(
        "04. Incident Audit Trail",
        styles["SentinelSection"]
    ))

    if not audit_history:

        story.append(Paragraph(
            "No audit history recorded.",
            styles["SentinelBody"]
        ))

    for entry in audit_history:

        story.append(Paragraph(
            f"<b>{safe_text(entry.action)}</b>",
            styles["SentinelBody"]
        ))

        story.append(Paragraph(
            f"Timestamp: "
            f"{safe_text(format_datetime(entry.ts))}"
            f"<br/>Actor: {safe_text(entry.actor)}"
            f"<br/>Details: {safe_text(entry.detail)}",
            styles["SentinelSmall"]
        ))

    # -------------------------------------------------
    # REPORT DISCLAIMER
    # -------------------------------------------------

    story.append(Paragraph(
        "05. Important Disclaimer",
        styles["SentinelSection"]
    ))

    story.append(Paragraph(
        "An anomaly is a deviation from a learned "
        "baseline. It does not confirm an attack. "
        "Experimental ML observations require "
        "independent investigation and validation "
        "before being classified as confirmed "
        "security incidents.",
        styles["SentinelWarning"]
    ))

    # -------------------------------------------------
    # BUILD PDF
    # -------------------------------------------------

    doc.build(
        story,
        onFirstPage=draw_page,
        onLaterPages=draw_page
    )

    pdf_bytes = buffer.getvalue()

    buffer.close()

    return pdf_bytes


def generate_security_assessment_pdf(summary, generated_by):

    buffer = BytesIO()
    styles = create_styles()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=23 * mm,
        bottomMargin=24 * mm,
        title="SentinelOT Security Assessment",
        author="SentinelOT",
    )

    story = [
        Paragraph("SentinelOT", styles["SentinelBrand"]),
        Paragraph(
            "Operational Technology Security Monitoring",
            styles["SentinelSubtitle"],
        ),
        HRFlowable(width="100%", thickness=2, color=NAVY),
        Paragraph(
            "Consolidated Security Assessment",
            styles["SentinelTitle"],
        ),
        Paragraph(
            f"Generated by: {safe_text(generated_by)}",
            styles["SentinelSmall"],
        ),
        Paragraph(
            f"Generated at: {datetime.now(timezone.utc).isoformat()}",
            styles["SentinelSmall"],
        ),
        Paragraph(
            "Scope: All stored database records",
            styles["SentinelSmall"],
        ),
    ]

    def section(title, rows):
        story.append(
            Paragraph(title, styles["SentinelSection"])
        )
        story.append(information_table(rows, styles))

    section("01. Executive Security Summary", [
        ("Total incidents", summary["total_incidents"]),
        ("Total security alerts", summary["total_alerts"]),
        ("General alerts", summary["general_alerts"]),
        ("Brute-force alerts", summary["bruteforce_alerts"]),
        ("Experimental predictions", summary["total_predictions"]),
    ])

    section("02. Incident Status", [
        (status.capitalize(), summary["incident_status"].get(status, 0))
        for status in ["open", "investigating", "resolved"]
    ])

    section("03. Security Alert Severity", [
        (severity.capitalize(), summary["alert_severity"].get(severity, 0))
        for severity in ["low", "medium", "high"]
    ])

    section("04. Experimental ML Predictions", [
        (label, summary["predicted_classes"].get(label, 0))
        for label in [
            "Benign", "DDoS", "DoS", "Mirai",
            "Reconnaissance", "Spoofing",
            "Web-based", "BruteForce",
        ]
    ])

    section("05. Hybrid Model Agreement", [
        (label, summary["model_agreement"].get(label, 0))
        for label in [
            "Both suspicious",
            "XGBoost only",
            "Isolation Forest only",
            "Both benign",
        ]
    ])

    story.append(Paragraph(
        "06. Security Findings and Limitations",
        styles["SentinelSection"],
    ))

    findings = [
        "Security alert records and experimental ML "
        "predictions are reported separately.",

        "Independent brute-force detections provide "
        "rule-based security evidence.",

        "Stored alerts may include controlled laboratory "
        "tests and synthetic validation records.",

        "Experimental ML classifications do not establish "
        "confirmed attacks or live detection accuracy.",

        "Model agreement indicates review priority, "
        "not proof of malicious activity.",
    ]

    for finding in findings:
        story.append(Paragraph(
            safe_text(finding),
            styles["SentinelBody"],
        ))

    story.append(Paragraph(
        "This assessment summarizes stored monitoring "
        "records and does not certify that the monitored "
        "network is secure.",
        styles["SentinelWarning"],
    ))

    doc.build(
        story,
        onFirstPage=draw_page,
        onLaterPages=draw_page,
    )

    result = buffer.getvalue()
    buffer.close()

    return result
