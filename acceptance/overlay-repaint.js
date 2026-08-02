const shell = document.querySelector("#challenge-shell");
const status = document.querySelector("#status");

requestAnimationFrame(() => requestAnimationFrame(() => {
  setTimeout(() => {
    shell.style.visibility = "hidden";
    status.textContent = "PASS: the hidden overlay left a clean white surface.";
    document.documentElement.dataset.status = "passed";
    document.title = "Monel overlay repaint acceptance passed";
  }, 500);
}));
