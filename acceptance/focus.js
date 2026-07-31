const canvas = document.querySelector("#path-focus");
const control = document.querySelector("#path-control");
const context = canvas.getContext("2d");
const path = new Path2D();

path.moveTo(120, 24);
path.lineTo(210, 132);
path.lineTo(30, 132);
path.closePath();

function render() {
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = "#7fb5ff";
  context.fill(path);
  context.drawFocusIfNeeded(path, control);
}

control.addEventListener("focus", render);
control.addEventListener("blur", render);
render();
