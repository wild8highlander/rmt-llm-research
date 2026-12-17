// MathJax configuration
// Render LaTeX math expressions in MkDocs Material
// See: https://squidfunk.github.io/mkdocs-material/reference/mathjax/

window.MathJax = {
  tex: {
    // The pages use both \(...\) and $...$ for inline equations, and both
    // \[...\] and $$...$$ for display equations, so all four delimiters
    // have to be declared here.
    inlineMath: [["\\(", "\\)"], ["$", "$"]],
    displayMath: [["\\[", "\\]"], ["$$", "$$"]],
    processEscapes: true,
    processEnvironments: true,
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex",
  },
};

// MathJax loads asynchronously from the CDN: the typesetter may not exist
// yet, and after an instant navigation the page content is replaced. Both
// cases are handled by re-typesetting once the library is there.
function typesetMath() {
  const mj = window.MathJax;
  if (!mj || typeof mj.typesetPromise !== "function") return;
  try {
    // After an instant navigation the document is new, so the cached output
    // of the previous page has to be dropped before re-typesetting.
    if (mj.startup && mj.startup.output) mj.startup.output.clearCache();
    if (typeof mj.typesetClear === "function") mj.typesetClear();
    if (typeof mj.texReset === "function") mj.texReset();
    mj.typesetPromise();
  } catch (err) {
    console.error("MathJax: typesetting failed", err);
  }
}

window.addEventListener("load", typesetMath);
document$.subscribe(() => {
  window.setTimeout(typesetMath, 0);
});
