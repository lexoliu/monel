const tile = new Image();

tile.addEventListener("load", () => {
  const fillCanvas = document.querySelector("#fill-pattern");
  const fillContext = fillCanvas.getContext("2d");
  fillContext.scale(2, 2);

  const repeated = fillContext.createPattern(tile, "repeat");
  repeated.setTransform(new DOMMatrix().translate(12, 8).rotate(8).scale(1.25));
  fillContext.fillStyle = repeated;
  fillContext.beginPath();
  fillContext.roundRect(18, 18, 264, 92, 18);
  fillContext.fill();

  const horizontal = fillContext.createPattern(tile, "repeat-x");
  horizontal.setTransform(new DOMMatrix().translate(18, 142));
  fillContext.fillStyle = horizontal;
  fillContext.fillRect(18, 122, 264, 80);

  const strokeCanvas = document.querySelector("#stroke-pattern");
  const strokeContext = strokeCanvas.getContext("2d");
  strokeContext.scale(2, 2);

  const stroke = strokeContext.createPattern(tile, "repeat");
  stroke.setTransform(new DOMMatrix().translate(5, 9).scale(0.8));
  strokeContext.strokeStyle = stroke;
  strokeContext.lineWidth = 18;
  strokeContext.beginPath();
  strokeContext.roundRect(28, 28, 244, 164, 26);
  strokeContext.stroke();

  const single = strokeContext.createPattern(tile, "no-repeat");
  single.setTransform(new DOMMatrix().translate(134, 98).scale(1.5));
  strokeContext.fillStyle = single;
  strokeContext.fillRect(92, 62, 116, 116);
});

tile.src = "/tile.svg";
