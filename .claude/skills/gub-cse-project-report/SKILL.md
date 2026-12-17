---
name: gub-cse-project-report
description: Creates standardized Green University of Bangladesh (Department of CSE) project reports in LaTeX (.tex), compiled PDF, and Overleaf-ready .zip format, following the exact 12pt Computer Modern report layout, boxed CEP table, algorithm2e pseudocode, syntax-highlighted listings code blocks, and chapter structure. Use when the user asks to write or prepare a CSE lab or course project report (AI, ML, Algorithms, Software Engineering, Capstone) for Green University of Bangladesh, wants a LaTeX/Overleaf academic project report with a GUB cover page, or uploads source code, documentation or evaluation screenshots to turn into a complete project report.
---

# GUB CSE Project Report

Creates standardized Green University of Bangladesh (Department of CSE) project reports in LaTeX (`.tex`), compiled PDF, and Overleaf-ready `.zip` format, following the exact 12pt Computer Modern `report` layout, boxed CEP table, `algorithm2e` pseudocode, syntax-highlighted `listings` code blocks, and chapter structure.

## When to Use

- The user asks to write or prepare a CSE lab project report or course project report (such as AI, ML, Algorithms, Software Engineering, or Capstone projects) for Green University of Bangladesh.
- The user wants a LaTeX (`.tex`) or Overleaf-ready academic project report with a GUB cover page, boxed CEP table, formal algorithms, implementation code listings, performance evaluation screenshots, and references.
- The user uploads source code, project documentation, or evaluation screenshots to turn into a complete project report.

## Step 1: Request Required Resources and Missing Details First

Never guess project details or invent code, algorithms, or evaluation results. Before writing any LaTeX code, inspect the user's message and any already-attached files, then ask concisely for anything missing across three groups:

1. **Required Project Resources (Attachments):**
   - **Project Source Code:** Source code files (Python, C, C++, Java, JavaScript, etc.) or a zipped codebase so all modules, workflows, libraries, algorithms, and code listings in Chapter 2 are grounded in the actual implementation.
   - **Project Documentation (Optional):** Project proposal, brief, or README if available.
   - **System Architecture / Directory Screenshot (Optional):** An IDE file-tree or system architecture image for Figure 2.1 in Section 2.2.1.
   - **Chapter 3 Performance Evaluation Images:** Screenshots of the running application, UI screens, terminal outputs, test results, or evaluation plots/charts for Section 3.3 Figures.
   - **University Logo:** Green University of Bangladesh logo image (or offer to extract it from an attached PDF). If the user has more files than the chat attachment limit, invite them to send them across two or more messages before generating the report.
2. **Front Page Details** (skip any already confirmed):
   - Semester and Year (e.g., `Summer, Year: 2026`)
   - Project Report Title
   - Course Title, Course Code, and Section (e.g., `Artificial Intelligence Lab`, `CSE 316`, `241_D1`)
   - Student Details (exact Names and IDs; flag any mismatch between the prompt and attached documents)
   - Submission Date
   - Course Teacher Name or Supervisor Name
3. **Scope and Preferences:**
   - Any page limit constraint (for example, keeping the final PDF under 29 pages).
   - Whether to include any extra sections (such as a student Contribution Table).

Wait for the user's confirmation and remaining attachments before generating the report.

## Step 2: Follow the Exact GUB Report Format

Use `\documentclass[12pt,a4paper]{report}` with standard Computer Modern fonts (do not load alternative font packages like `charter`, `mathptmx`, or `helvet`). Use `geometry` (`margin=0.9in` to `1in`), `graphicx`, `booktabs`, `tabularx`, `array`, `amsmath`, `amssymb`, `float`, `caption`, `subcaption`, `xcolor`, `listings`, `algorithm2e`, and `hyperref`.

### Cover Page Structure

Include these elements centered in order on a `titlepage`:

- Cropped Green University of Bangladesh logo at the top (trim excess white padding before embedding so proportions stay sharp).
- Italic lines: `Green University of Bangladesh`, `Department of Computer Science and Engineering (CSE)`, and `Semester: (<Season>, Year: <YYYY>), B.Sc. in CSE (Day)`.
- Bold `\LARGE` Project Title framed above and below by `\rule{\linewidth}{0.6pt}`.
- Italic course lines: `Course Title`, `Course Code`, and `Section`.
- Underlined `Students Details` heading above a fully bordered 2-column table (`Name | ID`).
- Italic `Submission Date` and `Course Teacher Name` (or `Supervisor`) lines.
- Bottom bordered `Project Status` box containing `Marks:`, `Signature:`, `Comments:`, and `Date:`.

### Required Chapters and Sections

Start Arabic page numbering at 1 on `\tableofcontents`, followed by `\clearpage`, then write four chapters plus References:

1. **Chapter 1: Introduction**
   - 1.1 Overview
   - 1.2 Motivation
   - 1.3 Problem Definition
   - 1.4 Complex Engineering Problem (CEP) Attributes: Always format Table 1.1 as a fully bordered grid box (`\begin{tabular}{|>{\centering\arraybackslash}p{6.2cm}|p{9.0cm}|}` with `\hline` around every row) mapping P1 through P7 to the project.
   - 1.5 Design Goals/Objectives
   - 1.6 Application
2. **Chapter 2: Design/Development/Implementation** — follow the exact structure of the sample lab project report:
   - 2.1 Introduction: Brief overview of the system's technical design and implementation approach.
   - 2.2 Project Details:
     - 2.2.1 System Architecture: Explain the interacting layers and embed the project explorer/architecture image as Figure 2.1 if provided.
     - 2.2.2+: Data representation and core subsystem design subsections (e.g., data preprocessing, model/engine construction, core modules).
   - 2.3 Algorithm: Formalize the core algorithmic logic using `algorithm2e` with exact `ruled,vlined,linesnumbered` formatting:

     ```latex
     \usepackage[ruled,vlined,linesnumbered]{algorithm2e}
     ```

     Write each algorithm inside `\begin{algorithm}[H]` using:
     - `\caption{Algorithm Title}`
     - `\KwIn{Input variables and descriptions}`
     - `\KwOut{Output variables and descriptions}`
     - `\SetAlgoLined` (or `vlined` vertical L-shaped block connectors)
     - `\tcp*{Step 1: Section Name}` for centered `/* Step N: ... */` phase comments
     - `\tcp{inline explanation}` for `// ...` end-of-line comments
     - `\If{condition}{...}` / `\Else{...}`, `\ForEach{item}{...}`, `\While{condition}{...}`, and `\Return{...}`
     - Math notation (`\leftarrow`, `\emptyset`, `\in`, `\cup`, `\setminus`, `\ge`) inside `$...$` so it renders cleanly with bold keywords, italic conditions, vertical block lines, and bold line numbers.
   - 2.4 Implementation:
     - 2.4.1 The Workflow: Numbered end-to-end execution steps (`1. Initialization: ...`, `2. ...`) referencing the actual filenames.
     - 2.4.2 Tools and Libraries: Bullet list of the programming language(s) and key libraries actually used in the source code.
     - 2.4.3 Implementation Details: How the main entry point/orchestrator connects the modules.
     - 2.4.4+: Dedicated subsections per core source file (`\subsection{\texttt{filename.ext}: Module Purpose}`) with a short explanation and a code snippet formatted using the exact `listings` color theme and bottom caption (`Listing 2.1: ...`):

       ```latex
       \definecolor{codegreen}{rgb}{0,0.6,0}
       \definecolor{codegray}{rgb}{0.5,0.5,0.5}
       \definecolor{codepurple}{rgb}{0.58,0,0.82}
       \definecolor{backcolour}{rgb}{0.95,0.95,0.92}
       \lstdefinestyle{mystyle}{
           backgroundcolor=\color{backcolour},
           commentstyle=\color{codegreen},
           keywordstyle=\color{magenta},
           numberstyle=\tiny\color{codegray},
           stringstyle=\color{codepurple},
           basicstyle=\ttfamily\footnotesize,
           breakatwhitespace=false,
           breaklines=true,
           captionpos=b,
           keepspaces=true,
           numbers=left,
           numbersep=5pt,
           showspaces=false,
           showstringspaces=false,
           showtabs=false,
           tabsize=2
       }
       \lstset{style=mystyle}
       ```

       Set `language=Python` (or `C`, `C++`, `Java`, etc.) and `caption={...}` on each `\begin{lstlisting}` block.
   - 2.5 Algorithm Discussion: Bullet list summarizing each core algorithm or technique used in the project and its role.
3. **Chapter 3: Performance Evaluation**
   - 3.1 Simulation Environment (OS, language version, runtime/server, libraries, hardware)
   - 3.2 Testing Strategy (functional/end-to-end test scenarios, input validation, edge cases, fallback behavior)
   - 3.3 Figures: Embed all performance evaluation screenshots and plots (Figure 3.1, Figure 3.2, ...) with concise captions and descriptions right below each figure. Group multiple screenshots cleanly using `subfigure` with `width=\textwidth` and `keepaspectratio` so nothing overflows the margins.
   - 3.4 Complex Engineering Problem Discussion, including 3.4.1 Overall Discussion
4. **Chapter 4: Conclusion**
   - 4.1 Discussion
   - 4.2 Limitations
   - 4.3 Scope of Future Work
5. **References**
   - Clean `thebibliography` entries citing the language, libraries, datasets, and foundational textbooks/papers.

## Step 3: Prevent Layout Defects and Deliver

- **Overleaf vs. local sandbox compilation for `algorithm2e`:** Always keep `\usepackage[ruled,vlined,linesnumbered]{algorithm2e}` in the Overleaf `.tex` source. If a local sandbox TeX distribution lacks `algorithm2e.sty`, use a clean ruled pseudocode fallback only for local preview compilation while preserving the exact `algorithm2e` source in the Overleaf `.zip`.
- **Prevent margin overflow in subfigures and tables:** Always specify `width=\textwidth` alongside `height=...` and `keepaspectratio` inside `subfigure` blocks, and ensure `listings` has `breaklines=true`.
- **Compile cleanly:** Run `pdflatex` 3 passes so Table of Contents page numbers, Listing captions, and cross-references settle with zero `??` warnings.
- **Verify before delivery:** Check total page count against any user limit, and visually inspect the cover page, boxed CEP table, Chapter 2 algorithms and code listings, and Chapter 3 figures.
- **Deliver both formats:** Deliver the compiled `.pdf` and an Overleaf-ready `.zip` (containing `main.tex` and the `figures/` folder).

## Gotchas

- Never fabricate project code, algorithms, or performance results when the user has not attached the source materials yet; ask for the missing resources first.
- Never assume student names or IDs when a prompt and an attached document disagree; always verify first.
- Write in clear, natural, human-sounding academic prose without stiff jargon or bloated filler.
- Keep Table 1.1 (CEP Attributes) fully boxed with vertical and horizontal lines (`|...|` and `\hline`) rather than open `booktabs` styling, as GUB faculty templates expect the boxed CEP grid.
