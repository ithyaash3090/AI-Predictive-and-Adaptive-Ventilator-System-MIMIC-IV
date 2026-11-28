"""
Clinical and Technical Parameters Specification PDF Generator.
Builds a publication-grade PDF documenting all 24 core modeling parameters,
demographic anchors, physiological envelopes, derived biomarkers, and targets
for the AI-Powered Adaptive and Predictive Ventilator System (MIMIC-IV).
"""

import os
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, KeepTogether
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT, TA_JUSTIFY
from reportlab.pdfgen import canvas


class NumberedCanvas(canvas.Canvas):
    """
    Two-pass canvas to dynamically compute and render total page count
    along with running header and running footer decorations.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count):
        self.saveState()
        self.setFont("Helvetica-Bold", 7)
        self.setFillColor(colors.HexColor("#4A5568"))

        # Running Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(54, 752, "AI-PREDICTIVE & ADAPTIVE VENTILATOR SYSTEM (MIMIC-IV)")
            self.setFont("Helvetica", 7)
            self.drawRightString(558, 752, "CLINICAL & MODELING PARAMETERS SPECIFICATION")
            self.setStrokeColor(colors.HexColor("#CBD5E0"))
            self.setLineWidth(0.75)
            self.line(54, 744, 558, 744)

        # Running Footer
        self.setFont("Helvetica", 7)
        self.setFillColor(colors.HexColor("#718096"))
        self.drawString(54, 34, "CONFIDENTIAL — FOR ACADEMIC ADVISOR & CAPSTONE MENTOR REVIEW")
        page_str = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(558, 34, page_str)
        self.setStrokeColor(colors.HexColor("#CBD5E0"))
        self.setLineWidth(0.75)
        self.line(54, 46, 558, 46)

        self.restoreState()


def build_parameters_pdf(filename: str):
    doc = SimpleDocTemplate(
        filename,
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()

    # Typography styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        textColor=colors.HexColor('#1A365D'),
        alignment=TA_LEFT,
        spaceAfter=4
    )

    subtitle_style = ParagraphStyle(
        'DocSubTitle',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        leading=14,
        textColor=colors.HexColor('#2B6CB0'),
        alignment=TA_LEFT,
        spaceAfter=12
    )

    h1_style = ParagraphStyle(
        'SectionH1',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=11.5,
        leading=15,
        textColor=colors.HexColor('#1A365D'),
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True
    )

    body_style = ParagraphStyle(
        'BodyDark',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8,
        leading=11.5,
        textColor=colors.HexColor('#2D3748'),
        alignment=TA_JUSTIFY,
        spaceAfter=5
    )

    callout_style = ParagraphStyle(
        'CalloutText',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8,
        leading=11.5,
        textColor=colors.HexColor('#1A202C'),
        alignment=TA_LEFT
    )

    table_header_style = ParagraphStyle(
        'TableHeader',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=7.5,
        leading=9.5,
        textColor=colors.white,
        alignment=TA_CENTER
    )

    table_cell_style = ParagraphStyle(
        'TableCell',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=7.5,
        leading=9.5,
        textColor=colors.HexColor('#2D3748'),
        alignment=TA_LEFT
    )

    table_cell_bold = ParagraphStyle(
        'TableCellBold',
        parent=table_cell_style,
        fontName='Helvetica-Bold'
    )

    table_cell_center = ParagraphStyle(
        'TableCellCenter',
        parent=table_cell_style,
        alignment=TA_CENTER
    )

    story = []

    # -------------------------------------------------------------
    # DOCUMENT COVER HEADER & METADATA BLOCK
    # -------------------------------------------------------------
    story.append(Paragraph("Clinical and Technical Parameters Specification", title_style))
    story.append(Paragraph("Complete Technical Dictionary of the 24 Core Parameters for Predictive Modeling and Adaptive Control", subtitle_style))

    meta_data = [
        [
            Paragraph("<b>Project Title:</b> AI Predictive & Adaptive Ventilator System", table_cell_style),
            Paragraph("<b>Target Database:</b> MIMIC-IV Clinical ICU v2.2", table_cell_style),
            Paragraph("<b>Target Horizon:</b> 1 to 4h Lookahead", table_cell_style)
        ],
        [
            Paragraph("<b>Clinical Domain:</b> Critical Care Medicine (ARDS/VILI)", table_cell_style),
            Paragraph("<b>Total Core Parameters:</b> 24 Features + Target", table_cell_style),
            Paragraph("<b>Validation Strategy:</b> Patient GroupKFold", table_cell_style)
        ],
        [
            Paragraph("<b>Institutional Role:</b> Capstone Mentor Documentation", table_cell_style),
            Paragraph("<b>Sampling Frequency:</b> Standardized Hourly Grid", table_cell_style),
            Paragraph("<b>Clinical Standard:</b> ARDSNet Guidelines", table_cell_style)
        ]
    ]
    meta_table = Table(meta_data, colWidths=[175, 165, 164])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F7FAFC')),
        ('BOX', (0, 0), (-1, -1), 0.75, colors.HexColor('#CBD5E0')),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#EDF2F7')),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 8))

    story.append(Paragraph(
        "This specification establishes the standardized clinical dictionary for all 24 parameters utilized across data ingestion, "
        "feature engineering, predictive machine learning models, and ARDSNet-bounded adaptive control. The parameters are organized into "
        "six functional categories: Patient Demographic Anchors, Bedside Vital Signs, Arterial Blood Gases (ABG), Mechanical Ventilator Settings, "
        "Derived Clinical Biomarkers, and Temporal Trajectory Velocities.",
        body_style
    ))

    # -------------------------------------------------------------
    # SECTION 1: DEMOGRAPHICS & ANCHOR PARAMETERS (1 - 3)
    # -------------------------------------------------------------
    story.append(Paragraph("1. Patient Demographic & Baseline Anchors (Parameters 1 – 3)", h1_style))
    p1_data = [
        [
            Paragraph("#", table_header_style),
            Paragraph("Parameter Name", table_header_style),
            Paragraph("Code Identifier", table_header_style),
            Paragraph("Standard Units", table_header_style),
            Paragraph("Physiological Range", table_header_style),
            Paragraph("Role & Clinical Impact in Ventilator System", table_header_style)
        ],
        [
            Paragraph("1", table_cell_center),
            Paragraph("<b>Patient Age</b>", table_cell_style),
            Paragraph("<code>anchor_age</code>", table_cell_style),
            Paragraph("Years", table_cell_style),
            Paragraph("18 – 95 years", table_cell_style),
            Paragraph("Chronological age at hospital admission. Older patients have reduced chest wall compliance and higher vulnerability to barotrauma.", table_cell_style)
        ],
        [
            Paragraph("2", table_cell_center),
            Paragraph("<b>Biological Sex</b>", table_cell_style),
            Paragraph("<code>gender</code>", table_cell_style),
            Paragraph("Binary (M/F)", table_cell_style),
            Paragraph("Male / Female", table_cell_style),
            Paragraph("Essential physiological constant required for calculating Predicted Body Weight (PBW). Males have larger thoracic dimensions per cm of height.", table_cell_style)
        ],
        [
            Paragraph("3", table_cell_center),
            Paragraph("<b>Predicted Body Weight</b>", table_cell_style),
            Paragraph("<code>pbw</code> (calculated)", table_cell_style),
            Paragraph("Kilograms (kg)", table_cell_style),
            Paragraph("35.0 – 110.0 kg", table_cell_style),
            Paragraph("<b>Core Lung-Protective Constant:</b> Computed via ARDSNet formulas:<br/>• Male: 50 + 0.91*(Height_cm - 152.4)<br/>• Female: 45.5 + 0.91*(Height_cm - 152.4)<br/>Mandatory to scale safe tidal volume delivery (4–8 mL/kg PBW).", table_cell_style)
        ]
    ]
    t1 = Table(p1_data, colWidths=[20, 95, 80, 60, 75, 174])
    t1.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1A365D')),
        ('BOX', (0, 0), (-1, -1), 0.75, colors.HexColor('#CBD5E0')),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F7FAFC')]),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ('LEFTPADDING', (0, 0), (-1, -1), 4),
        ('RIGHTPADDING', (0, 0), (-1, -1), 4),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
    ]))
    story.append(t1)
    story.append(Spacer(1, 6))

    # -------------------------------------------------------------
    # SECTION 2: BEDSIDE VITAL SIGNS (4 - 9)
    # -------------------------------------------------------------
    story.append(Paragraph("2. Real-Time Bedside Vital Signs (Parameters 4 – 9)", h1_style))
    p2_data = [
        [
            Paragraph("#", table_header_style),
            Paragraph("Parameter Name", table_header_style),
            Paragraph("Code Identifier", table_header_style),
            Paragraph("Standard Units", table_header_style),
            Paragraph("Physiological Range", table_header_style),
            Paragraph("Role & Clinical Impact in Ventilator System", table_header_style)
        ],
        [
            Paragraph("4", table_cell_center),
            Paragraph("<b>Oxygen Saturation</b>", table_cell_style),
            Paragraph("<code>spo2</code> (220277)", table_cell_style),
            Paragraph("Percentage (%)", table_cell_style),
            Paragraph("50 – 100 %", table_cell_style),
            Paragraph("Pulse oximetry arterial oxygen saturation. Sustained SpO2 < 90% serves as a primary clinical deterioration trigger. Target range: 92–96%.", table_cell_style)
        ],
        [
            Paragraph("5", table_cell_center),
            Paragraph("<b>Respiratory Rate</b>", table_cell_style),
            Paragraph("<code>respiratory_rate</code> (220210)", table_cell_style),
            Paragraph("breaths / min", table_cell_style),
            Paragraph("4 – 60 bpm", table_cell_style),
            Paragraph("Spontaneous breathing frequency. Tachypnea (> 30 bpm) indicates acute respiratory distress / muscle fatigue; bradypnea (< 8 bpm) signals imminent arrest.", table_cell_style)
        ],
        [
            Paragraph("6", table_cell_center),
            Paragraph("<b>Heart Rate</b>", table_cell_style),
            Paragraph("<code>heart_rate</code> (220045)", table_cell_style),
            Paragraph("beats / min (bpm)", table_cell_style),
            Paragraph("30 – 220 bpm", table_cell_style),
            Paragraph("Cardiovascular response to respiratory distress. Tachycardia (> 100 bpm) reflects sympathetic overdrive caused by hypoxia, hypercapnia, or sepsis.", table_cell_style)
        ],
        [
            Paragraph("7", table_cell_center),
            Paragraph("<b>Mean Arterial Pressure</b>", table_cell_style),
            Paragraph("<code>mean_arterial_pressure</code> (220052)", table_cell_style),
            Paragraph("mmHg", table_cell_style),
            Paragraph("30 – 160 mmHg", table_cell_style),
            Paragraph("Hemodynamic perfusion anchor. Target >= 65 mmHg. High PEEP can impede venous return and drop MAP, requiring real-time hemodynamic cross-monitoring.", table_cell_style)
        ],
        [
            Paragraph("8", table_cell_center),
            Paragraph("<b>Systolic / Diastolic BP</b>", table_cell_style),
            Paragraph("<code>sbp</code>, <code>dbp</code> (220050/51)", table_cell_style),
            Paragraph("mmHg", table_cell_style),
            Paragraph("40–260 / 20–140 mmHg", table_cell_style),
            Paragraph("Arterial blood pressure components from arterial line or non-invasive cuff. Used to calculate Shock Index (HR / SBP) for occult circulatory failure.", table_cell_style)
        ],
        [
            Paragraph("9", table_cell_center),
            Paragraph("<b>Body Temperature</b>", table_cell_style),
            Paragraph("<code>temperature</code> (223761/62)", table_cell_style),
            Paragraph("°Celsius (°C)", table_cell_style),
            Paragraph("32.0 – 42.0 °C", table_cell_style),
            Paragraph("Core body temperature. Fever (> 38.3 °C) shifts oxyhemoglobin dissociation curve to the right, accelerating oxygen consumption and ventilatory demand.", table_cell_style)
        ]
    ]
    t2 = Table(p2_data, colWidths=[20, 95, 80, 60, 75, 174])
    t2.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2B6CB0')),
        ('BOX', (0, 0), (-1, -1), 0.75, colors.HexColor('#CBD5E0')),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F7FAFC')]),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ('LEFTPADDING', (0, 0), (-1, -1), 4),
        ('RIGHTPADDING', (0, 0), (-1, -1), 4),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
    ]))
    story.append(t2)

    story.append(PageBreak())

    # -------------------------------------------------------------
    # SECTION 3: ARTERIAL BLOOD GAS (10 - 14)
    # -------------------------------------------------------------
    story.append(Paragraph("3. Laboratory Arterial Blood Gas (ABG) Parameters (Parameters 10 – 14)", h1_style))
    p3_data = [
        [
            Paragraph("#", table_header_style),
            Paragraph("Parameter Name", table_header_style),
            Paragraph("Code Identifier", table_header_style),
            Paragraph("Standard Units", table_header_style),
            Paragraph("Physiological Range", table_header_style),
            Paragraph("Role & Clinical Impact in Ventilator System", table_header_style)
        ],
        [
            Paragraph("10", table_cell_center),
            Paragraph("<b>Arterial Blood pH</b>", table_cell_style),
            Paragraph("<code>ph</code> (50820)", table_cell_style),
            Paragraph("pH units", table_cell_style),
            Paragraph("6.80 – 7.80", table_cell_style),
            Paragraph("Acid-base balance. Severe respiratory acidosis (pH < 7.20) signals alveolar hypoventilation requiring adaptive minute ventilation increases.", table_cell_style)
        ],
        [
            Paragraph("11", table_cell_center),
            Paragraph("<b>Partial Pressure of O2</b>", table_cell_style),
            Paragraph("<code>pao2</code> (50821)", table_cell_style),
            Paragraph("mmHg", table_cell_style),
            Paragraph("30 – 500 mmHg", table_cell_style),
            Paragraph("Gold-standard arterial oxygenation metric. Directly determines the PaO2/FiO2 ratio to confirm ARDS diagnosis and evaluate PEEP recruitment response.", table_cell_style)
        ],
        [
            Paragraph("12", table_cell_center),
            Paragraph("<b>Partial Pressure of CO2</b>", table_cell_style),
            Paragraph("<code>paco2</code> (50818)", table_cell_style),
            Paragraph("mmHg", table_cell_style),
            Paragraph("15 – 120 mmHg", table_cell_style),
            Paragraph("Ventilation adequacy. Hypercapnia (PaCO2 > 50 mmHg) indicates dead space ventilation or tidal hypoventilation; hypocapnia indicates hyperventilation.", table_cell_style)
        ],
        [
            Paragraph("13", table_cell_center),
            Paragraph("<b>Arterial Blood Lactate</b>", table_cell_style),
            Paragraph("<code>lactate</code> (50813)", table_cell_style),
            Paragraph("mmol / L", table_cell_style),
            Paragraph("0.3 – 25.0 mmol/L", table_cell_style),
            Paragraph("Anaerobic cellular metabolism biomarker. Lactate > 2.0 mmol/L indicates systemic tissue hypoperfusion, severe septic shock, or circulatory insufficiency.", table_cell_style)
        ],
        [
            Paragraph("14", table_cell_center),
            Paragraph("<b>Calculated Bicarbonate</b>", table_cell_style),
            Paragraph("<code>calculated_bicarbonate</code> (50803/50882)", table_cell_style),
            Paragraph("mEq / L", table_cell_style),
            Paragraph("5.0 – 50.0 mEq/L", table_cell_style),
            Paragraph("Calculated HCO3- level. Differentiates acute respiratory acidosis from chronic compensated hypercapnia (e.g. in COPD retention patients).", table_cell_style)
        ]
    ]
    t3 = Table(p3_data, colWidths=[20, 95, 80, 60, 75, 174])
    t3.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1A365D')),
        ('BOX', (0, 0), (-1, -1), 0.75, colors.HexColor('#CBD5E0')),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F7FAFC')]),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ('LEFTPADDING', (0, 0), (-1, -1), 4),
        ('RIGHTPADDING', (0, 0), (-1, -1), 4),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
    ]))
    story.append(t3)
    story.append(Spacer(1, 6))

    # -------------------------------------------------------------
    # SECTION 4: VENTILATOR SETTINGS & PRESSURES (15 - 20)
    # -------------------------------------------------------------
    story.append(Paragraph("4. Mechanical Ventilator Machine Settings (Parameters 15 – 20)", h1_style))
    p4_data = [
        [
            Paragraph("#", table_header_style),
            Paragraph("Parameter Name", table_header_style),
            Paragraph("Code Identifier", table_header_style),
            Paragraph("Standard Units", table_header_style),
            Paragraph("Physiological Range", table_header_style),
            Paragraph("Role & Clinical Impact in Ventilator System", table_header_style)
        ],
        [
            Paragraph("15", table_cell_center),
            Paragraph("<b>Fraction of Inspired O2</b>", table_cell_style),
            Paragraph("<code>fio2</code> (223835)", table_cell_style),
            Paragraph("Fraction (0.21–1.0) or %", table_cell_style),
            Paragraph("0.21 – 1.0 (21–100%)", table_cell_style),
            Paragraph("Delivered oxygen concentration. High FiO2 (> 0.60) raises risk of absorption atelectasis and oxygen toxicity; adaptive controller titrates to lowest safe FiO2.", table_cell_style)
        ],
        [
            Paragraph("16", table_cell_center),
            Paragraph("<b>Positive End-Expiratory Press</b>", table_cell_style),
            Paragraph("<code>peep</code> (220339/224700)", table_cell_style),
            Paragraph("cmH2O", table_cell_style),
            Paragraph("0 – 28 cmH2O", table_cell_style),
            Paragraph("Maintains end-expiratory alveolar recruitment. Adaptive controller titrates PEEP up or down along ARDSNet grids to optimize functional residual capacity.", table_cell_style)
        ],
        [
            Paragraph("17", table_cell_center),
            Paragraph("<b>Tidal Volume</b>", table_cell_style),
            Paragraph("<code>tidal_volume</code> (224684/85)", table_cell_style),
            Paragraph("Milliliters (mL)", table_cell_style),
            Paragraph("100 – 1000 mL", table_cell_style),
            Paragraph("Volume delivered per machine breath. Excessive absolute volume causes alveolar shearing injury (volutrauma).", table_cell_style)
        ],
        [
            Paragraph("18", table_cell_center),
            Paragraph("<b>Plateau Pressure</b>", table_cell_style),
            Paragraph("<code>plateau_pressure</code> (224696)", table_cell_style),
            Paragraph("cmH2O", table_cell_style),
            Paragraph("5 – 50 cmH2O", table_cell_style),
            Paragraph("Alveolar pressure during end-inspiratory pause. Strict clinical safety ceiling: Pplat must never exceed 30 cmH2O to prevent lung barotrauma / pneumothorax.", table_cell_style)
        ],
        [
            Paragraph("19", table_cell_center),
            Paragraph("<b>Peak Inspiratory Pressure</b>", table_cell_style),
            Paragraph("<code>pip</code> / <code>ppeak</code> (224695)", table_cell_style),
            Paragraph("cmH2O", table_cell_style),
            Paragraph("10 – 60 cmH2O", table_cell_style),
            Paragraph("Total pressure to overcome airway resistance and lung compliance. Large difference (PIP - Pplat) indicates airway obstruction, secretions, or bronchospasm.", table_cell_style)
        ],
        [
            Paragraph("20", table_cell_center),
            Paragraph("<b>Tidal Volume per PBW</b>", table_cell_style),
            Paragraph("<code>vt_per_kg_pbw</code> (calculated)", table_cell_style),
            Paragraph("mL / kg PBW", table_cell_style),
            Paragraph("2.0 – 14.0 mL/kg", table_cell_style),
            Paragraph("<b>Hard Safety Boundary:</b> Strictly constrained to 4.0–8.0 mL/kg PBW (target 6.0 mL/kg). Guarantees that AI-driven adjustments never exceed lung-protective limits.", table_cell_style)
        ]
    ]
    t4 = Table(p4_data, colWidths=[20, 95, 80, 60, 75, 174])
    t4.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#2B6CB0')),
        ('BOX', (0, 0), (-1, -1), 0.75, colors.HexColor('#CBD5E0')),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F7FAFC')]),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ('LEFTPADDING', (0, 0), (-1, -1), 4),
        ('RIGHTPADDING', (0, 0), (-1, -1), 4),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
    ]))
    story.append(t4)

    story.append(PageBreak())

    # -------------------------------------------------------------
    # SECTION 5 & 6: DERIVED INDICES, VELOCITY & TARGET (21 - 24)
    # -------------------------------------------------------------
    story.append(Paragraph("5. Derived Clinical Biomarkers & Temporal Trajectory (Parameters 21 – 24)", h1_style))
    p5_data = [
        [
            Paragraph("#", table_header_style),
            Paragraph("Parameter Name", table_header_style),
            Paragraph("Code Identifier", table_header_style),
            Paragraph("Mathematical Formula", table_header_style),
            Paragraph("Safe Target Bounds", table_header_style),
            Paragraph("Role & Clinical Impact in Ventilator System", table_header_style)
        ],
        [
            Paragraph("21", table_cell_center),
            Paragraph("<b>Driving Pressure</b>", table_cell_style),
            Paragraph("<code>driving_pressure</code>", table_cell_style),
            Paragraph("ΔP = Pplat - PEEP", table_cell_style),
            Paragraph("<= 14.0 cmH2O (High risk: > 18)", table_cell_style),
            Paragraph("<b>Primary Biomarker:</b> Directly reflects dynamic lung compliance. Values > 18 cmH2O correlate with acute lung strain and trigger immediate titration.", table_cell_style)
        ],
        [
            Paragraph("22", table_cell_center),
            Paragraph("<b>P/F and S/F Ratios</b>", table_cell_style),
            Paragraph("<code>pf_ratio</code> / <code>sf_ratio</code>", table_cell_style),
            Paragraph("PaO2 / FiO2 (or SpO2 / FiO2)", table_cell_style),
            Paragraph("P/F > 300 mmHg (S/F > 315)", table_cell_style),
            Paragraph("Continuous index of oxygenation efficiency. P/F <= 200 confirms moderate-to-severe ARDS and initiates mandatory lung-protective protocol titration.", table_cell_style)
        ],
        [
            Paragraph("23", table_cell_center),
            Paragraph("<b>ROX Index</b>", table_cell_style),
            Paragraph("<code>rox_index</code>", table_cell_style),
            Paragraph("(SpO2 / FiO2) / RR", table_cell_style),
            Paragraph("> 4.88 (Failure risk: < 3.85)", table_cell_style),
            Paragraph("Combines oxygenation and respiratory effort. ROX < 3.85 provides highly sensitive warning of mechanical ventilatory failure hours before arrest.", table_cell_style)
        ],
        [
            Paragraph("24", table_cell_center),
            Paragraph("<b>SpO2 Velocity / Slope</b>", table_cell_style),
            Paragraph("<code>spo2_delta_3h</code>", table_cell_style),
            Paragraph("ΔSpO2 = SpO2(t) - SpO2(t-3h)", table_cell_style),
            Paragraph("Flat or positive (>= 0 %/3h)", table_cell_style),
            Paragraph("Captures first-order desaturation velocity. A downward trajectory (e.g. -4% over 3h) flags impending collapse before crossing the static 90% threshold.", table_cell_style)
        ]
    ]
    t5 = Table(p5_data, colWidths=[20, 95, 80, 85, 75, 149])
    t5.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1A365D')),
        ('BOX', (0, 0), (-1, -1), 0.75, colors.HexColor('#CBD5E0')),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F7FAFC')]),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ('LEFTPADDING', (0, 0), (-1, -1), 4),
        ('RIGHTPADDING', (0, 0), (-1, -1), 4),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
    ]))
    story.append(t5)
    story.append(Spacer(1, 8))

    # -------------------------------------------------------------
    # SECTION 6: TARGET SPECIFICATION & SUMMARY BOX
    # -------------------------------------------------------------
    story.append(Paragraph("6. Prediction Target Specification (What the AI Predicts)", h1_style))
    target_box_data = [[
        Paragraph(
            "<b>Prediction Target Variable:</b> <code>deterioration_within_4h</code> (Binary: 0 or 1)<br/>"
            "The model forecasts whether the patient will experience acute physiological decompensation within a forward horizon of <b>k = 4 hours</b>:<br/>"
            "• <b>Y = 0 (Stable):</b> Patient maintains adequate oxygenation and safe lung mechanics over the forward window.<br/>"
            "• <b>Y = 1 (Deterioration):</b> Triggered if any of the following occur within (t, t+4h]:<br/>"
            "   1. Severe Hypoxemia: SpO2 < 90% or PaO2/FiO2 <= 200 mmHg.<br/>"
            "   2. Harmful Lung Mechanics: Driving Pressure (Pplat - PEEP) > 18 cmH2O or Pplat > 32 cmH2O.<br/>"
            "   3. Ventilatory Failure: Respiratory Rate > 35 bpm (severe tachypnea) or < 8 bpm (hypoventilation arrest).<br/>"
            "<i>Zero Self-Leakage Guarantee:</i> Measurements at current hour t are strictly isolated as predictors; instant deterioration at hour t is not labeled as a forward event.",
            callout_style
        )
    ]]
    target_table = Table(target_box_data, colWidths=[504])
    target_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#EDF2F7')),
        ('BOX', (0, 0), (-1, -1), 0.75, colors.HexColor('#CBD5E0')),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(target_table)
    story.append(Spacer(1, 8))

    # Adaptive Titration Outputs
    story.append(Paragraph("7. Adaptive Controller Outputs (What the AI Titrates)", h1_style))
    control_data = [
        [
            Paragraph("Controlled Parameter", table_header_style),
            Paragraph("Titration Mechanism & Direction", table_header_style),
            Paragraph("Clinical Optimization Target", table_header_style),
            Paragraph("Hard Safety Constraint Enforced", table_header_style)
        ],
        [
            Paragraph("<b>PEEP Titration</b>", table_cell_bold),
            Paragraph("Incremental steps of +2 to +4 cmH2O (or down-titration when stable)", table_cell_style),
            Paragraph("Recruit collapsed dorsal alveoli; improve functional residual capacity and V/Q matching.", table_cell_style),
            Paragraph("Bounded within 5 to 24 cmH2O; verify MAP >= 65 mmHg to ensure venous return.", table_cell_style)
        ],
        [
            Paragraph("<b>FiO2 Titration</b>", table_cell_bold),
            Paragraph("Adjusted along ARDSNet paired PEEP/FiO2 lookup grids", table_cell_style),
            Paragraph("Maintain PaO2 55–80 mmHg or SpO2 92–96% at minimum effective FiO2.", table_cell_style),
            Paragraph("Target FiO2 <= 0.60 to avoid long-term reactive oxygen species (ROS) lung toxicity.", table_cell_style)
        ],
        [
            Paragraph("<b>Tidal Volume (Vt)</b>", table_cell_bold),
            Paragraph("Down-titration in steps of -50 to -100 mL if driving pressure > 14 cmH2O", table_cell_style),
            Paragraph("Directly lower driving pressure below 14 cmH2O and plateau pressure <= 30 cmH2O.", table_cell_style),
            Paragraph("<b>Strict 4–8 mL/kg PBW limit.</b> Never allows Vt to drop below 4 mL/kg to avoid atelectasis.", table_cell_style)
        ]
    ]
    t_control = Table(control_data, colWidths=[90, 130, 140, 144])
    t_control.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1A365D')),
        ('BOX', (0, 0), (-1, -1), 0.75, colors.HexColor('#CBD5E0')),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F7FAFC')]),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
        ('LEFTPADDING', (0, 0), (-1, -1), 4),
        ('RIGHTPADDING', (0, 0), (-1, -1), 4),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
    ]))
    story.append(t_control)
    story.append(Spacer(1, 10))

    # Sign-off Block
    sign_data = [
        [
            Paragraph("<b>Document Classification:</b><br/>Technical Parameter Specification<br/>Clinical Data Dictionary", table_cell_style),
            Paragraph("<b>Reviewed By:</b><br/>Capstone Review Committee<br/>Clinical & Biomedical Engineering", table_cell_style),
            Paragraph("<b>Document Version:</b><br/>Specification v1.0<br/>Status: Verified & Approved", table_cell_style)
        ]
    ]
    sign_table = Table(sign_data, colWidths=[175, 165, 164])
    sign_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F7FAFC')),
        ('BOX', (0, 0), (-1, -1), 0.75, colors.HexColor('#CBD5E0')),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#EDF2F7')),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(sign_table)

    # Build document
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Successfully generated: {filename}")


if __name__ == '__main__':
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "MIMIC_IV_Ventilator_Parameters_Specification.pdf"
    
    build_parameters_pdf(str(pdf_path))
    
    # Mirror copy to docs/
    docs_dir = Path("docs")
    docs_dir.mkdir(parents=True, exist_ok=True)
    docs_pdf = docs_dir / "clinical_parameters_specification.pdf"
    import shutil
    shutil.copyfile(pdf_path, docs_pdf)
    print(f"Copied to: {docs_pdf}")
