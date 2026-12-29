window.MathJax = {
  tex: { inlineMath: [["\\(", "\\)"], ["$", "$"]], displayMath: [["\\[", "\\]"], ["$$", "$$"]], processEscapes: true, processEnvironments: true },
  options: { ignoreHtmlClass: ".*|", processHtmlClass: "arithmatex" }
};

document$.subscribe(() => {
  // Notebook text is not marked by arithmatex.
  document.querySelectorAll(".jp-RenderedMarkdown :is(p, li, td, th)").forEach((e) => e.classList.add("arithmatex"));
  if (!MathJax.startup.output) return;   // not loaded yet: it typesets the page itself
  MathJax.startup.output.clearCache();
  MathJax.typesetClear();
  MathJax.texReset();
  MathJax.typesetPromise();
});
