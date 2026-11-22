# Loan Predictor: Business Requirements

## 1. Problem and Users

This tool is designed for credit officers at commercial banks and microfinance institutions in Nigeria. It also includes a simplified self-service screen for loan applicants to check their chances before spending time and money traveling to a physical branch.

The tool assists with the initial qualification decision: whether an applicant has the capacity to repay a loan, and what maximum amount they can handle responsibly.

Why this matters today:
In Nigerian retail banking, loan underwriting is heavily manual and slow. While exact turnaround times vary across institutions, my working assumption to verify with lenders is that applicants often wait several days or even weeks for an initial response. Underwriters have to sift through physical documents, bank statements, salary slips, and guarantor forms. Officers must evaluate multiple income streams against informal family obligations and rising living costs. Because officers handle many files under monthly volume pressure, decisions can be inconsistent and prone to fatigue. When replies take too long, borrowers miss urgent business opportunities or turn to aggressive digital lenders with punitive daily interest rates.

## 2. Success and Scope

How to know it worked:

1. Turnaround time: Reduce initial screening time from an assumed 3 to 5 business days down to under two minutes for an initial recommendation.
2. Decision consistency: Achieve at least 85 percent agreement with experienced credit officers on historical application reviews once lender data is accessible. (Note: Initial development uses a benchmark public loan dataset; calibrating this to Nigerian borrower profiles requires partnering with a local lender for historical records).
3. Risk control: Maintain a default rate below the institution's target risk ceiling (such as 5 percent) on approved loans, once deployed with a lender.

What the project will not do:

1. It will not transfer funds, disburse cash, or connect to payment switches.
2. It will not collect or store sensitive identity documents like passports, national identity numbers, or biometric data.
3. It will not make the final legal approval for large loans without human credit officer sign-off.

## 3. Feature Brain-Dump

Core evaluation:
- Form to enter applicant income, partner income, family size, and requested loan terms.
- Option to select property location (urban, semi-urban, rural) and home ownership status.
- Field to record verified credit history or previous repayment track record.
- Immediate recommendation display: Approved, Declined, or Needs Senior Review.
- Plain-language explanation of the main factors behind each recommendation (such as high debt relative to monthly income or lack of prior credit history).

Borrower pre-screening:
- Dedicated public calculator where applicants enter rough income and desired loan amount to see an eligibility preview without creating an account.
- Prominent advisory notice on all public calculator results stating that results are indicative only, not a formal offer or loan approval.
- Request volume limiter on the public tool to prevent automated probing intended to reverse-engineer credit rules.
- Interactive slider tool that lets borrowers test how changing repayment months or loan size affects their affordability.
- Estimated monthly repayment calculation based on a lender-configurable annual interest rate (with current Nigerian market references around 19 percent for prime borrowers and up to about 33 percent as the banks' average maximum rate as of September 2026).

Safety, governance, and integrations:
- Clear error notices for incomplete or invalid entries (such as negative earnings or zero repayment months) so bad data never produces a decision.
- Policy warning alerts when a requested loan amount exceeds safe debt-to-income limits.
- System integration interface so existing bank core software can submit applications and receive recommendations automatically.
- Permanent decision log storing every assessment, timestamp, and input values so credit committees have a clear audit trail.
- Staff access controls so only authenticated loan officers can view internal scoring rules and past logs.
- Data protection compliance aligning with the Nigeria Data Protection Act (NDPA 2023), including clear applicant consent before processing financial information, keyed HMAC IP pseudonymisation (non-reversible without server key), and defined 90-day decision log retention periods.
- Automated testing suite verifying that calculations behave reliably across hundreds of sample borrower scenarios.
- Printable summary report for loan officers to attach to formal credit committee review files.
- Note-taking section for officers to record non-salary context, such as seasonal trade or verified family support.


## 4. Priority Order (Version 1 Scope)

Because an operational software prototype already exists with working endpoints, basic validation, and initial tests, items below are marked with their current development status: **Exists**, **Partial**, or **New**. This focuses remaining effort strictly on operational gaps.

### Must-Have (Non-negotiable for a safe, functioning system)
These items are essential for the tool to produce a valid, defensible recommendation. If any of these are removed, the system cannot function safely.
- Standard borrower intake capture (applicant income, co-applicant income, requested loan principal, repayment term, credit track record, dependents, property location). *Status: Exists (intake form and payload structure in place).*
- Input validation and boundary rejection (blocking negative earnings, zero loan terms, or nonsensical entries, and explicitly rejecting missing required fields like credit history rather than silently defaulting to 1). *Status: Partial (core validation active; runtime default of credit history to 1 to be replaced with 400 rejection in Phase 1).*
- Core qualification recommendation engine (producing a clear Approved, Declined, or Needs Senior Review status). *Status: Partial (serving uncalibrated Random Forest; calibrated wrapper has leakage and will be cleanly retrained and re-measured on the deployed wrapper in Phase 1 to support the Needs Senior Review band).*
- Plain-language decision factor breakdown (displaying the top reasons behind the verdict, such as high leverage or clean repayment history). *Status: Partial (UI surfaces rule-of-thumb indicators; real model feature attributions/explanations deferred to Phase 2).*
- Policy threshold alerts (warning flags when requested borrowing exceeds safe debt-to-income limits). *Status: Exists (warning detection active).*
- System integration interface (standard communication protocol allowing external applications to submit records and receive recommendations). *Status: Exists (interactive API specification already generated).*
- Automated safety test suite (running automated verification across diverse borrower profiles to ensure the assessment logic does not crash). *Status: Exists (suite in place, edge cases being expanded).*
- Automated model-quality regression gate (an automated check that evaluates any retrained model on the fixed test set and fails if the false-approval rate rises more than 6 percentage points above baseline or recall falls more than 2 percentage points). *Status: Partial (thresholds measured on the raw Random Forest across 5 seeds; will be re-measured on the deployed wrapper after recalibration, with automated pipeline hook to complete).*

### Should-Have (Important operational features, but the core engine can function if deferred)
- Permanent decision audit log (recording every assessment with timestamps, inputs, and recommendations for credit committee review; keyed HMAC IP pseudonymisation active). *Status: Partial (database logging active with keyed HMAC IP pseudonymisation and runtime defaults warning flags; 90-day retention purge formalised for Phase 2 implementation).*
- Role-based staff access controls (protecting internal loan officer assessment screens from public tampering). *Status: Partial (admin routes key-protected; staff login not built).*
- Dedicated public pre-screening calculator with mandatory advisory disclaimer ("indicative only, not an offer") and usage limits. *Status: Partial (simulator interface exists, disclaimer and request limiting to add).*
- Interactive affordability slider allowing applicants and officers to test how adjusting term length or loan size affects the verdict. *Status: Exists (client-side slider active).*

### Could-Have (Valuable additions if development runs ahead of schedule)
- Configurable monthly repayment estimator based on current Nigerian interest benchmarks (around 19 percent for prime borrowers and up to about 33 percent as the banks' average maximum rate as of September 2026). *Status: New.*
- Printable one-page summary sheet formatted for credit committee review binders. *Status: New.*
- Pre-loaded training profiles representing typical applicant archetypes for staff onboarding. *Status: Exists (test presets functional).*

### Not in Version 1 (Explicitly excluded to protect the five-week deadline)
- Live automated integration with Nigerian commercial credit bureaus (such as CRC or FirstCentral). This requires corporate commercial licensing, legal clearance, and formal NDPA audit.
- Freeform officer note-taking fields for qualitative context (can be captured in the bank's existing physical or electronic file for now).
- Multi-formula comparative analysis dashboard (adds unnecessary cognitive burden to version 1).
- Direct loan disbursement or automated bank account verification.

## 5. Timeframes & Delivery Schedule

### Realistic Time Budget & Availability
- Available time: approximately 10 protected hours per week (1 hour in the morning, 1 hour after classes and dinner on select weekdays, and 4 to 5 hours across the weekend).
- Total available time across the remaining 5 weeks (through December 19 offboarding): approximately 50 working hours.
- Scope boundary on hours: These 50 protected hours cover only the Loan Predictor API gaps. Other programme commitments (including concept self-scoring, mentor assignments, daily DSA problem solving, and academic coursework) must be protected separately within the broader weekly routine. With a 5-hour contingency buffer included, the schedule is tight and requires strict execution discipline.

### Estimated Effort for Remaining Gaps
Because the core tool already exists, hours reflect only the work needed to close the must-have and should-have gaps:
- Model-quality regression gate automation in CI: 5 hours
- Environment dependency pinning (scikit-learn version freeze): 1 hour
- Edge-case boundary validation and strict missing-field rejection: 8 hours
- Decision factor explanation contract and policy alerts refinement: 5 hours
- Public pre-screening calculator with disclaimer and request limiter: 8 hours
- Permanent audit log retention and staff access controls: 8 hours
- Documentation, offboarding slide deck, and live demo rehearsal: 10 hours
- Contingency buffer: 5 hours
- Total remaining effort: 50 hours.

### Phased Delivery Plan
- **Phase 1: Model Quality Gate, Dependency Pinning & Validation Hardening (Nov 16 to Nov 27, 2026, ~14 hours)**
  - Pin deployment environment dependencies (scikit-learn version freeze) to eliminate unpickling warnings (1 hour).
  - Recalibrate the model on a dedicated split and automate the CI quality regression gate (false-approval and recall thresholds) on the deployed wrapper (5 hours, recognized schedule risk).
  - Finalize input boundary checks, remove runtime defaults (specifically credit history defaulting to 1), and enforce strict rejection of missing required fields, expanding automated safety tests (8 hours).
- **Phase 2: Decision Transparency, Pre-screening & Audit Governance (Nov 30 to Dec 11, 2026, ~21 hours)**
  - Formalize the decision factor explanation payload contract and policy alerts (5 hours).
  - Implement the public calculator advisory disclaimer and request volume limiter (8 hours).
  - Formalize the permanent decision log, data retention rules (90-day automated purge), model-driven explainability (XAI attributions), and staff access boundaries for the internal underwriting view (8 hours).
- **Phase 3: Demo Polish, Documentation & Rehearsal (Dec 14 to Dec 19, 2026, ~15 hours)**
  - Verify all end-to-end flows in production.
  - Prepare the offboarding presentation deck, document known constraints, and rehearse the live walk-through for the December 19 offboarding demo (10 hours).
  - Protect final contingency buffer (5 hours).

### Deliverable for the December 19 Offboarding Demo
- A working underwriting simulator demonstrating real-time loan qualification.
- An automated check that blocks any model that regresses from the baseline (failing if false approvals rise or recall drops beyond natural variation).
- Instant, plain-language explanations of why a loan was approved or declined.
- Interactive sliders showing how changing loan term or principal alters borrower risk.
- An automated test report demonstrating zero crashes across extreme edge cases.

## 6. Data Sources & Provenance Analysis

### Four Specific Data Inquiries

1. **Where does the training data come from?**
   Version 1 uses the public Kaggle/Analytics Vidhya loan benchmark dataset consisting of 614 historical retail loan applications.
2. **Where does the data come from during operational use, and who enters it?**
   Data is entered directly by the branch loan officer during a borrower interview, or submitted by the applicant through the public pre-screening web form. In an enterprise bank setting, it can be passed automatically by core banking software through the system integration interface.
3. **Where does the "approved" or "defaulted" label come from, and who decided it?**
   In the training dataset, the label is assumed to represent historical credit decisions made by the credit committee or underwriters of the financial institution that originally compiled the benchmark records, as the public dataset description does not name the specific approving committee. In production use, the tool outputs an indicative recommendation only; the final legal decision remains with the bank's human loan officer or credit committee.
4. **Where do interest rates come from?**
   Interest rates are not predicted by the system. They are entered as institutional configuration parameters based on published Central Bank of Nigeria (CBN) reference rates. In September 2026, the CBN policy rate was 23 percent, with commercial banks reporting an average prime lending rate of approximately 19 percent and an average maximum lending rate of roughly 33 percent.

### Evaluation of Potential Data Sources

#### Option 1: Public Benchmark Dataset (Current Source)
- **What it provides:** 614 historical loan records across 13 columns (1 loan tracking identifier, 11 applicant and loan attributes including income, co-applicant income, loan amount, term, credit history, dependents, marital status, education, and property area, and 1 historical loan status). Missing values (present across 7 fields, including 50 missing credit history entries and 22 missing loan amounts) were handled during training through mode and median imputation. At operational prediction time, incomplete requests will be rejected as validation errors rather than silently imputed (Phase 1).
- **What it lacks:** It originates from an international retail lending institution (India) and does not reflect Nigerian economic realities, such as Naira denominations, local inflation, fuel price shocks, informal trading income, or Nigerian property titling.
- **Cost:** Free.
- **Data Protection (NDPA 2023):** Likely not personal data under the NDPA because it is an anonymized public research dataset, subject to confirming its specific open-data license terms.
- **Feasibility in 5 weeks:** 100 percent. The data is already formatted, with missing values handled by training-time imputation.

#### Option 2: Partnership with a Nigerian Commercial Bank or Microfinance Institution
- **What it provides:** Authentic Nigerian borrower repayment records, local default outcomes, and Naira-denominated cash flows.
- **What it lacks:** Accessibility. Financial institutions treat credit data as highly sensitive proprietary information.
- **Cost:** Free in direct fees, but high legal, time, and administrative costs.
- **Data Protection (NDPA 2023):** Strictly applies. Requires explicit customer consent, formal data encryption, and potential compliance filings with the Nigeria Data Protection Commission (NDPC), to verify with NDPC guidance.
- **Feasibility in 5 weeks:** Estimated at under 10 percent. Institutional approval and data-sharing agreements routinely take several months.

#### Option 3: Primary Field Survey of Local Micro-Borrowers and Cooperative Societies
- **What it provides:** Authentic self-reported income, family size, and borrowing patterns from local traders and salaried workers in Ogun and Lagos states.
- **What it lacks:** Verified long-term default outcomes. Applicants can report their income, but a short survey cannot verify whether they actually defaulted on a twelve-month loan. Sample size would also be small (50 to 100 records).
- **Cost:** Estimated at ₦20,000 to ₦40,000 for survey logistics and transport.
- **Data Protection (NDPA 2023):** Applies. Requires written informed consent disclosures explaining how collected answers are stored and evaluated.
- **Feasibility in 5 weeks:** Estimated at around 40 percent. Feasible to collect within two weeks, but insufficient on its own to train a reliable scoring model due to lack of verified repayment histories.

### Honest Statement of Claims for Version 1

- **What Version 1 CAN claim:** It is a working, verified end-to-end technical demonstration of an explainable underwriting system. It demonstrates the workflow and method of automated credit evaluation, enforces debt-to-income limits, explains primary risk drivers in plain language, and aims for a production response time target of under two seconds (to be measured under load).
- **What Version 1 CANNOT claim:** It cannot claim to be calibrated to Nigerian borrowers, nor can it claim that its historical approval weights reflect Nigerian default probabilities. Until retrained on verified loan performance records from a licensed Nigerian financial institution, its outputs must be treated as indicative demonstrations of methodology rather than an active Nigerian credit policy.
