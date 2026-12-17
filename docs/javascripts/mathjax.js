// MathJax configuration and loader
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
function typesetMath(attempt = 0) {
  const mj = window.MathJax;
  if (!mj || typeof mj.typesetPromise !== "function") {
    // The library is still on its way: try again for a few seconds.
    if (attempt < 24) window.setTimeout(() => typesetMath(attempt + 1), 250);
    return;
  }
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

// Mirrors of the MathJax bundle. Some networks cannot reach jsdelivr, and a
// page of formulas without a typesetter is a page of raw source, so the next
// mirror is tried before the site gives up.
const MATHJAX_MIRRORS = [
  "https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js",
  "https://cdnjs.cloudflare.com/ajax/libs/mathjax/3/es5/tex-mml-chtml.js",
  "https://unpkg.com/mathjax@3/es5/tex-mml-chtml.js",
];

function loadMathJax(index = 0) {
  if (index >= MATHJAX_MIRRORS.length) {
    console.warn("MathJax: no mirror reachable, the formulas stay as source");
    return;
  }
  const script = document.createElement("script");
  script.src = MATHJAX_MIRRORS[index];
  script.async = true;
  script.onerror = () => loadMathJax(index + 1);
  script.onload = () => window.setTimeout(typesetMath, 0);
  document.head.appendChild(script);
}

loadMathJax();

window.addEventListener("load", typesetMath);
document$.subscribe(() => {
  window.setTimeout(typesetMath, 0);
});
