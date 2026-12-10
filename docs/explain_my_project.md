# Explain My Project

Owner answers will be recorded here after each phase check-in. No owner words have been invented or assumed.

## Phase 1

The owner removed `UserName` and `Email` because they contain personal information and are not needed for student analysis. Because the project will be publicly accessible, the owner considers user privacy important. Teacher data was also removed because it is not relevant to student segmentation and course recommendations in this project.

The owner noted that 1,620 students, or 54%, enrolled in only one course. This is not enough information to understand their learning preferences properly. The project will evaluate recommendations mainly on students with multiple enrolments and will show popular recommendations for single-enrolment students with a low-confidence indicator.

The owner wants the paper to focus on the lack of detectable student preference patterns in the available data. Weak recommendation performance is a result of this limitation. The final analysis will repeat shuffle tests more times and compare recommendations against a popularity baseline to make the findings more reliable.

## Phase 2

The Phase 2 audit was rerun from canonical CSV files. It verified 3,000 users, 60 courses, 10,000 transactions and 60 teachers; 1,620 users have exactly one enrolment, 1,380 have at least two, and no users have 5-8 enrolments. It found no missing values, duplicate rows, orphan IDs or unparseable dates. The processed user export contains `UserID`, `Age` and `Gender` only.
