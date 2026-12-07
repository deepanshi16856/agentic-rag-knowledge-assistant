"""Generate two small synthetic PDFs so the project can be demoed and evaluated offline.

The content is fictional. For a meaningful evaluation, use your own documents and
write your own question set (see eval/testset.json for the format).
"""

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT = Path(__file__).resolve().parent.parent / "data" / "samples"

DOCS = {
    "acme_leave_policy.pdf": [
        ("Acme Corp Leave Policy", [
            "Full-time employees receive 24 days of paid annual leave per calendar year. Leave accrues monthly at a rate of 2 days per month. Up to 10 unused days may be carried over into the next year; any balance above that expires on 31 March.",
            "Sick leave: employees are entitled to 12 days of paid sick leave per year. A medical certificate is required for absences longer than 3 consecutive working days. Unused sick leave does not carry over.",
            "Parental leave: primary caregivers receive 26 weeks of fully paid leave. Secondary caregivers receive 4 weeks of fully paid leave. Parental leave must begin within 6 months of the birth or adoption.",
        ]),
        ("Requesting Leave", [
            "Leave requests are submitted through the HR portal at least 14 days in advance for absences of 5 days or more. Shorter absences need 2 working days of notice. Managers must approve or decline within 3 working days.",
            "Public holidays are not deducted from annual leave. If a public holiday falls during an approved leave period, the leave balance is credited back automatically.",
        ]),
    ],
    "acme_remote_work_security.pdf": [
        ("Remote Work Guidelines", [
            "Employees may work remotely up to 3 days per week with manager approval. Core collaboration hours are 10:00 to 16:00 in the employee's local time zone, and everyone must be reachable on the team chat during those hours.",
            "The company provides a one-time home office allowance of 500 USD for a desk, chair or monitor. Receipts must be submitted within 60 days of purchase. Internet reimbursement is capped at 40 USD per month.",
        ]),
        ("Security Requirements", [
            "All company laptops must use full-disk encryption and automatic screen lock after 5 minutes of inactivity. Personal devices must not be used to store customer data.",
            "Employees must connect through the corporate VPN when accessing internal systems from public or home networks. Multi-factor authentication is mandatory for every company account.",
            "Security incidents, including lost devices and suspected phishing, must be reported to the security team within 1 hour of discovery using the incident hotline or the security portal.",
        ]),
    ],
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    for filename, sections in DOCS.items():
        story = []
        for i, (heading, paragraphs) in enumerate(sections):
            if i:
                story.append(PageBreak())
            story.append(Paragraph(heading, styles["Heading1"]))
            for p in paragraphs:
                story += [Paragraph(p, styles["BodyText"]), Spacer(1, 10)]
        SimpleDocTemplate(str(OUT / filename), pagesize=A4).build(story)
        print("wrote", OUT / filename)


if __name__ == "__main__":
    main()
