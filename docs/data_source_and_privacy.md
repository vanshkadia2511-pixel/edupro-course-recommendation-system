# Data Source and Privacy

## Data provenance

The public repository contains PII-free CSV exports derived from EduPro course-platform data:

- 3,000 learner identifiers
- 60 courses
- 10,000 transactions
- 60 anonymized teachers

The project documentation describes the platform data as synthetic. This should be stated as a project description unless an authoritative source export proves otherwise.

## Source layout

- Public usable data: `data/raw/`
- PII-free processed data: `data/processed/`
- Private original Excel exports: `datasets/`
- Generated evidence: `reports/`

The `datasets/` directory is excluded by `.gitignore` and must remain out of Git, public releases and screenshots.

## Privacy boundaries

Public processing excludes:

- `UserName`
- `Email`
- Teacher names
- Payment-method fields
- Other PII-bearing source fields

The public app loads only learner `UserID`, age and gender, course metadata and transaction identifiers needed for history and ranking.

## Ownership and redistribution

The repository is intentionally kept license-less. No permission beyond viewing or private use should be inferred unless the owner explicitly adds a license. The data directory should not be redistributed outside the project until its source and licensing are verified.
