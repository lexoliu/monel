const fragment = document.createDocumentFragment();

for (let orientation = 1; orientation <= 8; orientation += 1) {
  const figure = document.createElement("figure");
  const image = new Image();
  const canvas = document.createElement("canvas");
  const caption = document.createElement("figcaption");

  image.alt = `EXIF orientation ${orientation}`;
  image.src = `/orientation/${orientation}.jpg`;
  canvas.width = 300;
  canvas.height = 200;
  canvas.setAttribute("aria-label", `Canvas EXIF orientation ${orientation}`);
  caption.textContent = `Orientation ${orientation}`;

  image.addEventListener("load", () => {
    const context = canvas.getContext("2d");
    context.scale(2, 2);
    context.drawImage(image, 0, 0, 150, 100);
  });

  figure.append(image, canvas, caption);
  fragment.append(figure);
}

document.body.append(fragment);
