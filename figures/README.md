# ReactIP Figure Assets

This folder contains the first editable Figure 1 workflow draft for ReactIP.

- `reactip_figure1_workflow.svg` is the editable vector master. Text and shapes
  are native SVG objects grouped into layers.
- `reactip_figure1_workflow.png` is a high-resolution preview for quick review.
- `reactip_figure1_workflow.py` regenerates both files.

Regenerate after edits:

```bash
python figures/reactip_figure1_workflow.py
```

For journal submission, open the SVG in Inkscape, Illustrator, or Affinity
Designer and export a vector PDF/EPS from the SVG master. The local environment
used to create this draft did not have an SVG-to-PDF command-line exporter
installed, so no PDF is committed here.
