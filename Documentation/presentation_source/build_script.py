"""Builds Presentation_Script.pdf from script_filled.json (written by build_slides.py).

Usage: python3 build_script.py (needs pdflatex)
"""
import json
import os
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
d = json.load(open(os.path.join(HERE, "script_filled.json")))


# Escapes LaTeX special characters
def esc(t):
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("#", "\\#"), ("_", "\\_"), ("^", "\\^{}"), ("~", "\\~{}"), ('"', "''")):
        t = t.replace(a, b)
    return t


# Formats seconds as m:ss
def mmss(sec):
    return "%d:%02d" % (sec // 60, sec % 60)


# Works out each slide's start time and word count, and the totals per speaker
rows, start, per = [], 0, {}
for s in d["slides"]:
    words = len(s["script"].split())
    rows.append((s, start, words))
    p = per.setdefault(s["speaker"], {"sec": 0, "words": 0, "slides": []})
    p["sec"] += s["seconds"]; p["words"] += words; p["slides"].append(s["number"])
    start += s["seconds"]
total = start

# Front matter: how to use the script, time per member, slide-by-slide plan and recording tips
L = [r"\documentclass[11pt]{article}", r"\usepackage[a4paper, margin=2.2cm]{geometry}", r"\usepackage[T1]{fontenc}", r"\usepackage{mathptmx}",
     r"\usepackage{longtable}", r"\setlength{\parskip}{0.5em}", r"\setlength{\parindent}{0pt}", r"\begin{document}",
     r"\begin{center}{\LARGE \textbf{Presentation Script}}\\[0.3cm]{\large Database Storage for Machine Learning: Reproducing Bullion and NeurStore, and Extending Them to Versioned Embeddings}\\[0.3cm]",
     r"Group 33 -- COMPSCI 4411/9538 -- " + esc(", ".join(d["speakers"])) + r"\end{center}",
     r"\section*{How to use this script}",
     "The presentation has %d slides and is planned for %s minutes, which is the limit set for the recording. " % (len(d["slides"]), mmss(total)) +
     "All four members speak, each for one continuous block, so there are only three hand-overs. "
     "The text for each slide is written to be spoken at a steady, conversational pace of about 150 words per minute. "
     "The same text is in the speaker notes of the slides. Every number in the script is a measured result from our experiments or is named as a value from one of the papers.",
     r"\subsection*{Speaking time per member}", r"\begin{tabular}{|l|c|c|c|}", r"\hline",
     r"\textbf{Speaker} & \textbf{Slides} & \textbf{Time} & \textbf{Words} \\ \hline"]
for name in d["speakers"]:
    p = per[name]
    L.append("%s & %d--%d & %s & %d \\\\ \\hline" % (esc(name), p["slides"][0], p["slides"][-1], mmss(p["sec"]), p["words"]))
L += ["\\textbf{Total} & 1--%d & \\textbf{%s} & %d \\\\ \\hline" % (len(d["slides"]), mmss(total), sum(p["words"] for p in per.values())),
      r"\end{tabular}", r"\subsection*{Slide-by-slide plan}", r"\begin{longtable}{|c|p{7.3cm}|p{3.3cm}|c|c|}", r"\hline",
      r"\textbf{Slide} & \textbf{Title} & \textbf{Speaker} & \textbf{Length} & \textbf{Starts at} \\ \hline"]
for s, st, words in rows:
    L.append("%d & %s & %s & %s & %s \\\\ \\hline" % (s["number"], esc(s["title"]), esc(s["speaker"]), mmss(s["seconds"]), mmss(st)))
L += [r"\end{longtable}", r"\subsection*{Tips for the recording}", r"\begin{itemize}",
      r"\item Rehearse once with a timer. The plan leaves no spare time, so if a block runs long, shorten the examples and keep the numbers.",
      r"\item Say the hand-over sentences as written; they tell the audience who speaks next.",
      r"\item Hand-overs: the outgoing speaker clicks to the next section's divider while saying the hand-over sentence; the new speaker says the short greeting on the divider, holds for about half a second, then clicks to the first content slide and keeps talking. The Introduction and Conclusion dividers are not narrated: hold for half a second to a second and click on.",
      r"\item When a chart appears, say what the axes show before reading values from it.",
      r"\item Keep the three labels (published, reproduced, ours) in your wording, because the slides use them.",
      r"\end{itemize}", r"\newpage", r"\section*{Full script}"]
# Full script, one subsection per speaker
last = None
for s, st, words in rows:
    if s["speaker"] != last:
        L.append("\\subsection*{%s (slides %d--%d, %s)}" % (esc(s["speaker"]), per[s["speaker"]]["slides"][0], per[s["speaker"]]["slides"][-1], mmss(per[s["speaker"]]["sec"])))
        last = s["speaker"]
    L.append("\\textbf{Slide %d: %s}\\\\\n\\emph{Starts at %s. Length %s. About %d words.}" % (s["number"], esc(s["title"]), mmss(st), mmss(s["seconds"]), words))
    L.append(esc(s["script"]) if s["script"] else "\\emph{Not narrated.}")
    L.append("\\emph{Speaking note:} " + esc(s["cue"]) + "\n\n\\medskip")
L.append(r"\end{document}")

# Compiles twice in a temporary folder, then copies the PDF to the project root and keeps the .tex here
build = os.path.join(HERE, "_script_build")
os.makedirs(build, exist_ok=True)
open(os.path.join(build, "Presentation_Script.tex"), "w").write("\n\n".join(L))
for _ in range(2):
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "Presentation_Script.tex"], cwd=build, stdout=subprocess.DEVNULL, check=True)
shutil.copy(os.path.join(build, "Presentation_Script.pdf"), os.path.join(ROOT, "Presentation_Script.pdf"))
shutil.copy(os.path.join(build, "Presentation_Script.tex"), os.path.join(HERE, "Presentation_Script.tex"))
shutil.rmtree(build)
print("wrote Presentation_Script.pdf")
