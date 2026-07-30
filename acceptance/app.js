const status = document.querySelector("#status");
const encoder = new TextEncoder();
const expected = "stream-body";

async function runStreamingFetch() {
  const chunks = ["stream-", "body"];
  const body = new ReadableStream({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(chunk));
      }
      controller.close();
    },
  });
  const response = await fetch("/echo", {
    method: "POST",
    body,
    duplex: "half",
  });
  const echoed = await response.text();
  if (echoed !== expected) {
    throw new Error(`Streaming Fetch mismatch: ${echoed}`);
  }
}

async function runStreamingRedirect() {
  const body = new ReadableStream({
    start(controller) {
      controller.enqueue(encoder.encode(expected));
      controller.close();
    },
  });
  const response = await fetch("/redirect-303", {
    method: "POST",
    body,
    duplex: "half",
  });
  const redirected = await response.text();
  if (response.url !== `${location.origin}/redirect-target`) {
    throw new Error(`Streaming Fetch redirected to ${response.url}`);
  }
  if (redirected !== "redirected") {
    throw new Error(`Streaming Fetch redirect mismatch: ${redirected}`);
  }
}

try {
  await runStreamingFetch();
  await runStreamingRedirect();
  document.documentElement.dataset.status = "pass";
  document.title = "Monel Acceptance PASS";
  status.textContent =
    "PASS: streaming Fetch preserved every byte and completed a 303 redirect.";
} catch (error) {
  document.documentElement.dataset.status = "fail";
  document.title = "Monel Acceptance FAIL";
  status.textContent = `FAIL: ${error.message}`;
  throw error;
}
