const userAgent = document.querySelector("#user-agent");

userAgent.textContent = navigator.userAgent;
document.title = `Monel appearance ${matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"}`;
