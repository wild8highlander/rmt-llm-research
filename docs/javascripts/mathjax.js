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

// MathJax loads asynchronously: the typesetter may not exist yet, and after
// an instant navigation the page content is replaced. Both cases are handled
// by re-typesetting once the library is there.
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

// The site ships with MathJax: the bundle and its web fonts live in the
// repository, so the formulas of a mathematics site never depend on a
// third-party host. The mirrors are the fallback for a local checkout that
// was built without the vendored files.
const SITE_ROOT = (() => {
  const self = document.currentScript && document.currentScript.src;
  if (!self) return "";
  try {
    return new URL("../", self).href;
  } catch (err) {
    return "";
  }
})();

const SOURCES = SITE_ROOT
  ? [{
      url: SITE_ROOT + "javascripts/vendor/mathjax/tex-mml-chtml.js",
      local: true,
      fontURL: SITE_ROOT + "javascripts/vendor/mathjax/output/chtml/fonts/woff-v2/",
    }]
  : [];

SOURCES.push(
  {
    url: "https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js",
    local: false,
  },
  {
    url: "https://cdnjs.cloudflare.com/ajax/libs/mathjax/3/es5/tex-mml-chtml.js",
    local: false,
  },
  {
    url: "https://unpkg.com/mathjax@3/es5/tex-mml-chtml.js",
    local: false,
  },
);

function loadMathJax(index = 0) {
  if (index >= SOURCES.length) {
    console.warn("MathJax: no source reachable, the formulas stay as source");
    return;
  }
  const source = SOURCES[index];
  if (source.local && source.fontURL) {
    window.MathJax.chtml = { fontURL: source.fontURL };
  } else {
    delete window.MathJax.chtml;
  }
  const script = document.createElement("script");
  script.src = source.url;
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
