# Presentation sources

The slides and script are generated, so the slide numbers, speaker notes and `Presentation_Script.pdf` always match the measured results. Layouts, colours, fonts and background come from the Slidesgo template "Elegant and Clean Case Report", whose credit is on the References slide.

- `slides_content.js` - per slide: speaker, planned seconds, title, spoken script and speaking note; `{key}` placeholders are filled from the results
- `slides_data.json` - measured values the slides use, exported from `Experimental_Results/processed/`
- `build_slides.py` - builds `Presentation_Slides.pptx` on the template with native PowerPoint charts, the diagrams `Experimental_Results/figures/fig_diagram_*.png` (from `Source_Code/plots/make_diagrams.py`, the same diagrams as in the report) and the template's icons; also writes `script_filled.json`
- `build_script.py` - typesets `script_filled.json` into `Presentation_Script.pdf`; `Presentation_Script.tex` is its LaTeX output
- `template/` - the template with its sample slides removed (layouts, theme, background and embedded fonts only)
- `icons/template_icons.xml` - ten line icons copied as editable shapes from the template's icon slides

Colours: the template's navy is the identity colour for titles, frames and dividers. Results get one colour per kind (slate for published, steel blue, or navy next to teal, for reproduced, teal for ours), and the PUBLISHED, REPRODUCED and OURS tags use the same colours. Coral and ochre mark the key comparisons and limitations. Chart palettes were checked for colour-blind separation (the coral and teal lines also differ in dash and marker), every bar has a value label, and text keeps at least 4.5:1 contrast.

Rebuilding after a text or results change:

```bash
pip install python-pptx  # once
python3 build_slides.py  # writes ../../Presentation_Slides.pptx and script_filled.json
python3 build_script.py  # writes ../../Presentation_Script.pdf, needs pdflatex
```

The template's fonts (DM Serif Text for headings, Arimo for text) are embedded in the .pptx. `Presentation_Slides.pdf` was exported with LibreOffice (`soffice --headless --convert-to pdf Presentation_Slides.pptx`), which cannot use the embedded heading font and substitutes Lora; exporting from PowerPoint keeps the template's font.

Hand edits in PowerPoint do not reach `Presentation_Script.pdf`; change `slides_content.js` and rebuild both instead.
