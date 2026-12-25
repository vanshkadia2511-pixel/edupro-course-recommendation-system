# Two-Part Video Submission Guidance

These are recording outlines only. Record both videos yourself with your own face and natural voice. Do not use avatars, synthetic narration, voice cloning or AI-altered speech.

## Recording checklist

- Record in a quiet place with the face clearly visible and the webcam at eye level.
- Use good front lighting and an unobstructed microphone.
- Keep the project open in a browser or mobile screen beside the recording setup.
- For on-screen sections, use screen capture only as a supplement to the selfie recording.
- Do not show private information, credentials or personal identifiers.
- State real experiences only; do not invent learning outcomes or challenges.
- Export separate, publicly accessible video files.
- Open each video in a logged-out private/incognito browser and confirm it plays.

## Part A: Project explanation and deployed-app demo

Suggested length: 3-5 minutes.

1. **Introduction**
   - Introduce yourself and say that this is the EduPro Student Course Recommendation System.
2. **Problem**
   - Explain that the project studies 10,000 course transactions from 3,000 learners.
   - Explain that 1,620 users have one enrolment, so sparse-history honesty matters.
3. **Open the deployed app**
   - Select learner `U00001` and show age and gender.
   - Explain that names and emails are not shown.
   - Show the no-cluster or low-confidence state.
4. **Recommendations**
   - Change the recommendation limit.
   - Explain that seen courses are excluded.
   - Explain the popularity fallback and category-history method.
5. **Learning history**
   - Open the tab and explain one visible course history.
6. **Model evidence**
   - Report 766 learners in the chronological holdout.
   - State the cutoff-10 result: personalized `21.671%`, popularity `20.366%`, uniform-random (expected) `19.529%`, and rating `17.493%`.
   - State that the paired difference is `+1.305 percentage points`, with p-value `0.529` and 4/4 negative temporal splits.
   - State the weak cluster silhouette result of `0.109` on 24 non-redundant core features (vs `0.189` when redundant activity counts are included).
7. **How it was built**
   - Briefly explain the CSV audit, PII-free features, K-means clustering and chronological evaluation.
8. **Honest limit**
   - Explain that the gain over popularity is modest and the clusters are descriptive.
9. **Close**
   - Summarize the GitHub repository and the privacy-safe recommendation idea.

## Part B: Unified Mentor internship experience

**Status: Recording outline cannot be completed honestly until real experiences are provided.**

The student did not provide real internship experiences, so no learning, challenge or skill claim should be invented.

When real information is available, cover these prompts:

1. Why you chose the Unified Mentor internship.
2. One real task or responsibility you completed.
3. One genuine challenge and how you handled it.
4. One technical skill you improved.
5. One non-technical skill you improved.
6. How this project changed your understanding of data or analytics.
7. What you would improve in a future internship task.

Do not state that you completed experiences or gained skills unless they happened.

## Public-link verification

- Part A link (`demonstration.mp4`): https://drive.google.com/file/d/1UqY7R7NssJFinjP1OpUnZcTi5VEAbfgl/view?usp=drive_link *(public access verified logged-out `2026-12-25`; player was still buffering at 7s during automated check)*
- Part B link (`Feedback.mp4`): https://drive.google.com/file/d/1pWQXUzlPkfSkHhwy-g4Vd5TRAII5JSQl/view?usp=drive_link *(public access and preview play button verified logged-out `2026-12-25`)*
- Open each link in a private/incognito browser while logged out.
- Confirm both videos play fully and are not restricted to the owner's account.
