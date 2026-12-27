# RPL final project poster

Build from this directory with MacTeX or TeX Live, XeLaTeX, latexmk and Arial. The tables use booktabs and array. The charts use pgfplots 1.18 and pgfplotstable.

Run the first command on a fresh checkout and after editing a table or chart. Run the second command to build the poster.

~~~sh
latexmk -cd -xelatex -interaction=nonstopmode -halt-on-error tables/*.tex figures/*.tex
latexmk -xelatex -interaction=nonstopmode -halt-on-error -synctex=1 poster.tex
~~~

Expect one portrait page, 841 × 1189 mm (2383.94 × 3370.39 PDF points). The optional pdfinfo check uses Poppler. Review the PDF at full size and check poster.log for overfull boxes before printing at 100%. Run latexmk -xelatex -c poster.tex to remove intermediate files.

In VS Code open this folder with LaTeX Workshop. Select poster.tex, run **LaTeX Workshop: Build with recipe** and choose latexmk (XeLaTeX), then **View LaTeX PDF file**. Section files point to the root document for builds.

## Editing

- Edit the header and page layout in poster.tex and the section text in sections/.
- Edit the four standalone XeLaTeX sources in tables/ and figures/. Each includes its data. The -cd option places each PDF beside its source.
- Keep figures/Architecture.png under version control. Track poster.pdf with its sources. Panel PDFs are generated locally.

## Shared branch

Once the owner publishes poster, teammates can use a clean clone without an extra worktree. From the repository root:

~~~sh
git fetch origin
git switch --track origin/poster
cd poster
~~~

If the local branch exists, use git switch poster instead. Pull with git pull --ff-only before editing. Coordinate changes to poster.tex, build locally, and commit only your section and its figures. Push to the shared poster branch after coordinating with the team. If histories diverge, reconcile with teammates before pushing. Include the rebuilt poster.pdf in the commit.
