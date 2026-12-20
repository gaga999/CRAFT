# RPL final project poster

Build from this directory with TeX Live or MacTeX providing XeLaTeX, latexmk, geometry, fix-cm, fontspec, graphicx and xcolor. Arial must be installed locally. The system copy on macOS works with this template.

~~~sh
latexmk -xelatex -interaction=nonstopmode -halt-on-error -synctex=1 poster.tex
pdfinfo poster.pdf
~~~

Expect one portrait page, 841 × 1189 mm (2383.94 × 3370.39 PDF points). The optional pdfinfo check uses Poppler. Review the PDF at full size and check poster.log for overfull boxes before printing at 100%. Run latexmk -xelatex -c poster.tex to remove intermediate files.

In VS Code open this folder with LaTeX Workshop. Select poster.tex, run **LaTeX Workshop: Build with recipe** and choose latexmk (XeLaTeX), then **View LaTeX PDF file**. Section files point to the root document for builds.

## Editing

- Edit the title, authors, affiliation, colors, type sizes, spacing and column layout in poster.tex. The title, section headings and body use 72, 54 and 36 PDF points respectively. The optional height on the first row reserves space for Introduction and Takeaway.
- Divide the five files in sections/ among collaborators. Replace all bracketed prompts and figure slots. The rows grow with their contents. Reduce figure heights or shorten text if the PDF grows to a second page.
- Store tightly cropped vector PDFs with embedded fonts in figures/. Replace a whole \slot line with the following, keeping the caption below. Use \architectureheight for the full-width diagram and \comparisonheight for either comparison.

~~~tex
\noindent\makebox[\linewidth][c]{%
  \includegraphics[width=\linewidth,height=\architectureheight,keepaspectratio]{figures/architecture.pdf}%
}\par\vspace{9mm}
~~~

- Collect verified entries in references.bib. The template does not print a bibliography yet.

## Shared branch

Once the owner publishes poster, teammates can use a clean clone without an extra worktree. From the repository root:

~~~sh
git fetch origin
git switch --track origin/poster
cd poster
~~~

If the local branch exists, use git switch poster instead. Pull with git pull --ff-only before editing. Coordinate changes to poster.tex, build locally, and commit only your section and its figures. Push to the shared poster branch after coordinating with the team. If histories diverge, reconcile with teammates before pushing. The generated poster.pdf is ignored.
