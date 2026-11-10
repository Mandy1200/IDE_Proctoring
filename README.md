# 🎓 P&M (Proctoring & Monitoring) — Plain English Guide

Welcome to **P&M**! This guide explains what this project is, how it works, and why it was built—using everyday language with zero technical jargon.

---

## 💡 What is P&M?

**P&M** (Proctoring & Monitoring) is an intelligent, fair helper for online exams and coding tests. 

Think of it like a **digital assistant for a teacher or recruiter**:
- It keeps an eye on the exam via webcam and computer activity.
- It understands normal human habits (like looking away to think or scratch your chin).
- It takes notes when something unusual happens and prepares a clear summary for a **real human teacher or interviewer** to review.

> **Crucial Rule:** P&M **never** accuses anyone of cheating and **never** automatically fails a student. It only flags interesting moments so a real person can make a fair final decision.

---

## 🎯 Why is it Different From Other Proctoring Software?

Traditional proctoring software often causes stress because:
- If you look down at a piece of scratch paper, an alarm goes off.
- If your camera is tilted or your desk is high, it thinks you're hiding.
- A computer algorithm decides your grade or kicks you out.

**P&M takes a much smarter, fairer approach:**
1. **Personalized to You:** Before starting, it spends 30 seconds learning how *you* sit and where *your* screen is.
2. **Understands "Thinking":** It knows that glancing up or looking down to write notes is completely normal.
3. **Looks at Patterns, Not Single Moments:** Looking away once is fine. Looking away, looking back, and instantly answering 5 times in a row is what gets noted.
4. **Transparent & Clear:** It records simple, plain-English reasons (e.g., *"Candidate looked away and submitted an answer within 2 seconds, 3 times in a row"*), not mysterious "suspicion scores".

---

## 🔍 What Does P&M Actually Watch?

| What it checks | Why it checks it | What it looks for |
| :--- | :--- | :--- |
| 👤 **Face & Head Position** | Confirms you are sitting at the computer | If you leave your desk, turn completely away, or if another person walks into the camera frame. |
| 👀 **Eye Gaze** | Checks if you are looking at your screen | Whether you are looking at the test, looking up, or looking down. |
| 🆔 **Identity Verification** | Ensures the right person is taking the test | Compares the face on camera with a quick photo taken at registration to prevent someone else taking the test for you. |
| ⌨️ **Keyboard & Mouse** | Measures regular activity | Whether you are actively typing, moving the mouse, or inactive for long stretches. |
| 📝 **Code & Text Editor** | Checks honest coding | Distinguishes between natural typing vs. pasting massive blocks of pre-written code from elsewhere. |
| 🔒 **Security Watermark** | Prevents test leaks | Places a subtle candidate ID / session ID on the camera feed so exam questions cannot be quietly photographed and leaked. |

---

## 🚀 How a Test Session Works (Step-by-Step)

```
Step 1: Calibration ➔ Step 2: Identity ➔ Step 3: Exam Starts ➔ Step 4: Human Review
(30-sec desk check)    (Quick photo)    (Normal test taking)   (Only if needed)
```

### 1. The 30-Second Setup (Calibration)
Everyone's room and laptop are different. The system asks the student to look at 5 dots on their screen (top-left, top-right, bottom-left, bottom-right, center). This sets a custom "normal zone" tailored specifically to the candidate.

### 2. Identity Check (Enrollment)
The student briefly looks center, left, right, up, and down. This creates a secure profile to ensure the same person stays in the seat throughout the exam.

### 3. The Exam Begins (Live Monitoring)
As the candidate works:
- **Normal state:** Candidate is reading questions, typing code, and solving problems.
- **Thinking state:** Candidate stares at the ceiling or looks at their notebook for 20 seconds. *No warning is triggered.*
- **Unusual pattern:** If a specific suspicious pattern repeats (e.g. repeated look-away followed immediately by typing answers), it gets bookmarked.

### 4. Post-Exam Human Review (If Needed)
At the end of the exam:
- If everything was smooth, the test is submitted normally.
- If repeated flags occurred, the teacher receives an easy-to-read timeline showing *when* and *why* moments were flagged, so they can quickly review the recording and decide fairly.

---

## 📂 Project Tour (What are all these folders?)

If you open the project files, here is what each piece does in plain terms:

- **`proctor/perception/`** — **The Senses:** The camera tools, eye tracking, face detection, keyboard/mouse monitors, and face recognition.
- **`proctor/behavior/`** — **The Brain:** The engine that connects the dots over time. It separates "normal thinking" from "suspicious repetition."
- **`proctor/core/`** — **The Rulebook & Models:** Definitions of events (e.g. "Mouse Click", "Looking Away", "Paste Detected").
- **`proctor/evaluation/`** — **The Quality Checks:** Tools used by creators to test how accurate the eye and face tracking are.
- **`calibration_data/`** — **Saved Profiles:** Stores the temporary calibration setups and enrolled photos.
- **`tests/`** — **Safety Tests:** Automated checks ensuring the computer code doesn't have bugs.

---

## 💻 How to Try It Out

If you have Python installed on your computer, here are the main commands to run:

1. **Test the Camera & Face Tracker:**
   ```bash
   python -m proctor.main
   ```
   *(Opens your webcam and shows live face and eye tracking with an on-screen overlay. Press `q` to quit).*

2. **Run Calibration (Quick 5-Point Setup):**
   ```bash
   python -m proctor.calibrate
   ```
   *(Prompts you to look at target dots on your screen to save your baseline).*

3. **Take a Test Face Photo (Identity Registration):**
   ```bash
   python -m proctor.enroll_identity
   ```
   *(Captures your face profile across 5 angles).*

4. **Launch the Full Live Test Session App:**
   ```bash
   python -m proctor.live_session
   ```
   *(Opens the prototype testing window with live camera feed, a simulated code editor, and real-time behavioral status).*

---

## ❓ Frequently Asked Questions (FAQ)

#### Q1: Will I get flagged if I look away to think?
**No.** Staring into space or looking down at scratch paper while thinking is completely normal. The system automatically categorizes this as `THINKING` and does not raise an alert.

#### Q2: What if two people appear on screen?
If a second person enters the frame, the system takes note of multiple faces so a reviewer can verify if someone was assisting the candidate.

#### Q3: Does the system use AI to fail people?
**Never.** The system has strict design guidelines: it is an *observation assistant*, not a judge. Only authorized human educators or hiring managers can review the timeline and make decisions.

#### Q4: Why does it monitor the keyboard and mouse?
It checks whether code is being typed naturally or if complete solutions are suddenly pasted into the editor within a fraction of a second.

---

*Summary created for non-technical team members, students, and educators.*

